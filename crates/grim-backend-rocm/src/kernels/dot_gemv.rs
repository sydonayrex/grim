//! SPEED-DOT: vector dot-product GEMV kernels for M=1..4 decode on RDNA3/4.
//!
//! Uses __builtin_amdgcn_sudot4 (V_DOT4_I32_IU8, signed x signed) to execute
//! fast vec_dot_q8_0_q8_1 mat-vec multiplication with Q8_1 activation quantization.

/// Full JIT source for Q8_0 x Q8_1 dot-product GEMV kernels.
pub const KERNEL_SOURCE: &str = r#"
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)

__device__ __forceinline__ int grim_sdot4(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1035__) || defined(__gfx1036__)
    // RDNA2: dot1-insts only. V_DOT4_I32_I8 (signed x signed, i32 acc).
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)
    // RDNA3/4: V_DOT4_I32_IU8 with both inputs signed (signA=true, signB=true).
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return (int)((char)(a & 0xff)) * ((int)(char)(b & 0xff))
         + (int)((char)((a >> 8) & 0xff)) * ((int)(char)((b >> 8) & 0xff))
         + (int)((char)((a >> 16) & 0xff)) * ((int)(char)((b >> 16) & 0xff))
         + (int)((char)((a >> 24) & 0xff)) * ((int)(char)((b >> 24) & 0xff))
         + c;
#endif
}

// Wave32 sum, xor butterfly over lanes 16, 8, 4, 2, 1.
__device__ __forceinline__ float grim_wave_sum_shfl(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

// The same butterfly without the LDS crossbar: on gfx12 __shfl_xor lowers to
// ds_bpermute, while permlanex16 (the xor-16 step, swaps the 16-lane halves)
// and DPP row_xmask adds execute in the VALU. The lane pairing is identical at
// every step, so the result must be BITWISE equal to grim_wave_sum_shfl - that
// equality is the parity gate, not an assumption. Wave32 only (row_xor works
// within 16-lane rows); other targets keep the shfl tree.
#define GRIM_DPP_XOR(v, MASK) \
    (v += __uint_as_float((unsigned int)__builtin_amdgcn_update_dpp( \
         0, (int)__float_as_uint(v), (MASK), 0xf, 0xf, true)))
__device__ __forceinline__ float grim_wave_sum_dpp(float v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int vi = (int)__float_as_uint(v);
    v += __uint_as_float((unsigned int)__builtin_amdgcn_permlanex16(
        vi, vi, 0x76543210u, 0xFEDCBA98u, false, false));
    GRIM_DPP_XOR(v, 0x168);  // xor 8
    GRIM_DPP_XOR(v, 0x164);  // xor 4
    GRIM_DPP_XOR(v, 0x162);  // xor 2
    GRIM_DPP_XOR(v, 0x161);  // xor 1
    return v;
#else
    return grim_wave_sum_shfl(v);
#endif
}

#define GRIM_Q8_1_BLOCK_SIZE 32
#define GRIM_Q8_1_BYTES      36
#define GRIM_Q8_0_BLOCK_SIZE 32
#define GRIM_Q8_0_BYTES      34

// Upstream GGUF Q2_0 (dtype tag 42): ggml_half d + qs[16], 64 weights per
// 18-byte block, codebook {-1, 0, +1, +2} (llama.cpp ggml-common.h:187).
#define GRIM_Q2_0_BLOCK_SIZE 64
#define GRIM_Q2_0_BYTES      18

// Q2_0 x Q8_0 GEMV, ported from llama.cpp `ggml_vec_dot_q2_0_q8_0_generic`
// (ggml/src/ggml-cpu/quants.c:177).
//
// The block pairing is the load-bearing constraint, and it is not symmetric:
// ONE Q2_0 block of 64 weights maps to TWO Q8_0 blocks of 32, so each Q2_0
// block issues two half-block dots against consecutive activation blocks. The
// same pairing shows up on the GPU side as `get_dm(uint ib) { return
// data_a[ib / 2].d; }` in the reference's `mul_mat_vecq_funcs.glsl`.
//
// Reference accumulation, transcribed verbatim:
//     sumi_block  = sum over the 32 codes of ((code - 1) * qy)
//     sumi       += d1_k * sumi_block          (d1 = the Q8_0 block's scale)
//     sumf       += d0 * sumi                 (d0 = the Q2_0 block's scale)
// The inner dot stays in integer: codes are in [-1, 2] and activations in
// [-127, 127], so a 64-wide block accumulates to at most 2*127*64 = 16256,
// comfortably inside int32. That is what keeps the weight packed -- no f32
// expansion of the 14.6 GB expert banks.
extern "C" __global__ void grim_dot4_q2_0_q80_gemv(
    const unsigned char* __restrict__ A_q80,
    const unsigned char* __restrict__ B_q20,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_x_blocks = K / GRIM_Q2_0_BLOCK_SIZE;   // 64-weight weight blocks
    const int n_y_blocks = K / GRIM_Q8_0_BLOCK_SIZE;   // 32-weight activation blocks

    const unsigned char* a_row =
        A_q80 + (long long)row * n_y_blocks * GRIM_Q8_0_BYTES;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const unsigned char* b_col[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q20 + (long long)(col_base + j) * n_x_blocks * GRIM_Q2_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_x_blocks; blk += 32) {
        // The two Q8_0 activation blocks that pair with this Q2_0 block.
        const unsigned char* a_blk0 = a_row + (long long)(blk * 2)     * GRIM_Q8_0_BYTES;
        const unsigned char* a_blk1 = a_row + (long long)(blk * 2 + 1) * GRIM_Q8_0_BYTES;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b_col[j] + blk * GRIM_Q2_0_BYTES;
            float d0 = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const unsigned char* qs = b_blk + 2;   // 16 bytes = 64 two-bit codes

            float sumi = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                const unsigned char* a_blk = half == 0 ? a_blk0 : a_blk1;
                float d1 = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                const signed char* qy = (const signed char*)(a_blk + 2);

                int sumi_block = 0;
                const unsigned char* qs_h = qs + half * 8;   // 8 bytes = 32 codes
                for (int b = 0; b < 8; ++b) {
                    const unsigned char byte = qs_h[b];
                    // Unpack four 2-bit codes and map {0,1,2,3} -> {-1,0,+1,+2}.
                    sumi_block += ((int)((byte >> 0) & 3) - 1) * (int)qy[b*4 + 0];
                    sumi_block += ((int)((byte >> 2) & 3) - 1) * (int)qy[b*4 + 1];
                    sumi_block += ((int)((byte >> 4) & 3) - 1) * (int)qy[b*4 + 2];
                    sumi_block += ((int)((byte >> 6) & 3) - 1) * (int)qy[b*4 + 3];
                }
                sumi += d1 * (float)sumi_block;
            }
            facc[j] += d0 * sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// Prism PQ2_0 (GGUF tag 142, Ternary-2): 34-byte blocks of [f16 delta][32
// packed 2-bit codes], 128 weights per block, codebook {-1, 0, +1, +2} —
// the SAME (q - 1) * d law as the Q2_0 arm above, at double block size.
// Task 10.5: geometry clone of grim_dot4_q2_0_q80_gemv (no new design).
// ONE PQ2_0 block of 128 weights maps to FOUR Q8_0 blocks of 32; a 128-wide
// block accumulates to at most 2*127*128 = 32512, still inside int32.
#define GRIM_PQ2_0_BLOCK_SIZE 128
#define GRIM_PQ2_0_BYTES      34

extern "C" __global__ void grim_dot4_pq2_0_q80_gemv(
    const unsigned char* __restrict__ A_q80,
    const unsigned char* __restrict__ B_pq2_0,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_x_blocks = K / GRIM_PQ2_0_BLOCK_SIZE;  // 128-weight weight blocks
    const int n_y_blocks = K / GRIM_Q8_0_BLOCK_SIZE;   // 32-weight activation blocks

    const unsigned char* a_row =
        A_q80 + (long long)row * n_y_blocks * GRIM_Q8_0_BYTES;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const unsigned char* b_col[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_pq2_0 + (long long)(col_base + j) * n_x_blocks * GRIM_PQ2_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_x_blocks; blk += 32) {
        // The FOUR Q8_0 activation blocks that pair with this PQ2_0 block.
        const unsigned char* a_blk0 = a_row + (long long)(blk * 4)       * GRIM_Q8_0_BYTES;
        const unsigned char* a_blk1 = a_row + (long long)(blk * 4 + 1)   * GRIM_Q8_0_BYTES;
        const unsigned char* a_blk2 = a_row + (long long)(blk * 4 + 2)   * GRIM_Q8_0_BYTES;
        const unsigned char* a_blk3 = a_row + (long long)(blk * 4 + 3)   * GRIM_Q8_0_BYTES;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b_col[j] + blk * GRIM_PQ2_0_BYTES;
            float d0 = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const unsigned char* qs = b_blk + 2;   // 32 bytes = 128 two-bit codes

            float sumi = 0.0f;
            #pragma unroll
            for (int half = 0; half < 4; half++) {
                const unsigned char* a_blk = half == 0 ? a_blk0
                                           : half == 1 ? a_blk1
                                           : half == 2 ? a_blk2 : a_blk3;
                float d1 = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                const signed char* qy = (const signed char*)(a_blk + 2);

                int sumi_block = 0;
                const unsigned char* qs_h = qs + half * 8;   // 8 bytes = 32 codes
                for (int b = 0; b < 8; ++b) {
                    const unsigned char byte = qs_h[b];
                    // Same unpack as Q2_0: four 2-bit codes -> {-1,0,+1,+2}.
                    sumi_block += ((int)((byte >> 0) & 3) - 1) * (int)qy[b*4 + 0];
                    sumi_block += ((int)((byte >> 2) & 3) - 1) * (int)qy[b*4 + 1];
                    sumi_block += ((int)((byte >> 4) & 3) - 1) * (int)qy[b*4 + 2];
                    sumi_block += ((int)((byte >> 6) & 3) - 1) * (int)qy[b*4 + 3];
                }
                sumi += d1 * (float)sumi_block;
            }
            facc[j] += d0 * sumi;
        }
    }

    // Bit-match llama.cpp's PQ2_0 dequant matmul accumulation
    // (`ggml_gemv_pq2_0_4x8_q8_0_generic`): the reference keeps a SINGLE
    // f32 accumulator and adds `(sumi * d1) * d0` per activation block in
    // strictly sequential block order, iterating ALL K blocks on lane 0.
    // grim's previous warp-shuffle reduction reassociated that sum in
    // per-lane strided order, drifting ~1e-3 rel per GEMV — enough to flip
    // near-tie logits after dozens of layers x decode steps.
    if (lane == 0) {
        const unsigned char* a_row1 =
            A_q80 + (long long)row * n_y_blocks * GRIM_Q8_0_BYTES;
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            const unsigned char* b_ptr = b_col[j];
            float sumf = 0.0f;
            for (int l = 0; l < n_x_blocks; l++) {
                const unsigned char* b_blk = b_ptr + l * GRIM_PQ2_0_BYTES;
                float d0 = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const unsigned char* qs = b_blk + 2;
                // Match reference order: sumf += d0 * d1_k * sumi_k per
                // activation block (ggml_gemv_pq2_0_4x8_q8_0_generic verbatim).
                // Do NOT accumulate sumi then multiply by d0 once — that
                // changes f32 rounding.
                for (int k = 0; k < 4; k++) {
                    const unsigned char* a_blk =
                        a_row1 + (long long)(l * 4 + k) * GRIM_Q8_0_BYTES;
                    float d1 = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    const signed char* qy = (const signed char*)(a_blk + 2);
                    const unsigned char* qs_h = qs + k * 8;
                    int sumi_block = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const unsigned char byte = qs_h[b];
                        sumi_block += ((int)((byte >> 0) & 3) - 1) * (int)qy[b*4 + 0];
                        sumi_block += ((int)((byte >> 2) & 3) - 1) * (int)qy[b*4 + 1];
                        sumi_block += ((int)((byte >> 4) & 3) - 1) * (int)qy[b*4 + 2];
                        sumi_block += ((int)((byte >> 6) & 3) - 1) * (int)qy[b*4 + 3];
                    }
                    sumf += d0 * (d1 * (float)sumi_block);
                }
            }
            C[(long long)row * N + col_base + j] = sumf;
        }
    }
}

// Parity twin of grim_dot4_pq2_0_q80_gemv that reads the activation as RAW
// F32 instead of pre-quantized q8_0 codes. The q8_0 act quantize is the last
// per-GEMV numeric error on the Prism PQ2_0 path (~1e-3 relative), which
// compounds across 64 layers x decode steps until near-tie logits reorder
// (Gate D t18 flip). Env-gated (GRIM_PQ2_F32ACT=1): parity mode, slower than
// the quantized path (4x activation bytes) by design.
//
// Accumulation order matches ggml_gemv_pq2_0_4x8_q8_0_generic verbatim:
// lane 0 iterates ALL K blocks sequentially, computing d0 * Σ(code * a) per
// 128-element block and adding to a single f32 accumulator. The previous
// warp-shuffle reduction (__shfl_xor) reassociated the sum across lanes,
// drifting ~1e-3 rel per GEMV — enough to flip near-tie logits after dozens of
// layers x decode steps. Sequential accumulation on lane 0 eliminates that
// reassociation error.
extern "C" __global__ void grim_dot4_pq2_0_f32act_gemv(
    const float* __restrict__ A_f32,
    const unsigned char* __restrict__ B_pq2_0,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_x_blocks = K / GRIM_PQ2_0_BLOCK_SIZE;

    const float* a_row = A_f32 + (long long)row * K;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const unsigned char* b_col[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_pq2_0 + (long long)(col_base + j) * n_x_blocks * GRIM_PQ2_0_BYTES
                 : nullptr;
    }

    // Bit-match the reference's sequential accumulation: one f32 accumulator
    // per output column, updated in strict block order on lane 0. Each weight
    // block l contributes d0 * sumi where sumi = sum over 4 activation blocks
    // Match reference order: sumf += d0 * sumi_block per activation block
    // (ggml_gemv_pq2_0_4x8_q8_0_generic verbatim). d1=1.0 for raw f32
    // activations. Do NOT accumulate then multiply by d0 once — that changes
    // f32 rounding.
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            const unsigned char* b_ptr = b_col[j];
            float sumf = 0.0f;
            for (int l = 0; l < n_x_blocks; l++) {
                const unsigned char* b_blk = b_ptr + l * GRIM_PQ2_0_BYTES;
                float d0 = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const unsigned char* qs = b_blk + 2;   // 32 bytes = 128 two-bit codes
                const float* a_blk = a_row + (long long)l * GRIM_PQ2_0_BLOCK_SIZE;
                for (int half = 0; half < 4; half++) {
                    const unsigned char* qs_h = qs + half * 8;
                    const float* a_h = a_blk + half * 32;
                    float sumi_block = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const unsigned char byte = qs_h[b];
                        sumi_block += ((int)((byte >> 0) & 3) - 1) * a_h[b*4 + 0];
                        sumi_block += ((int)((byte >> 2) & 3) - 1) * a_h[b*4 + 1];
                        sumi_block += ((int)((byte >> 4) & 3) - 1) * a_h[b*4 + 2];
                        sumi_block += ((int)((byte >> 6) & 3) - 1) * a_h[b*4 + 3];
                    }
                    sumf += d0 * sumi_block;
                }
            }
            C[(long long)row * N + col_base + j] = sumf;
        }
    }
}

// PLAN-kernel-launch-reduction Phase B: QKV GEMV — one launch covers the three
// projections (each col-base 4-group lies wholly inside one section, since the
// launcher requires Nq % 4 == 0 and Nkv % 4 == 0). Same math as
// grim_dot4_q80_q81_gemv, with the section picked per 4-col group.
extern "C" __global__ void grim_dot4_qkv_q80_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ Wq,
    const unsigned char* __restrict__ Wk,
    const unsigned char* __restrict__ Wv,
    float* __restrict__ Q,
    float* __restrict__ Ko,
    float* __restrict__ V,
    int M, int Nq, int Nkv, int KD)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    const int n_total  = Nq + 2 * Nkv;
    if (row >= M || col_base >= n_total) return;

    const int n_q_blocks = KD / GRIM_Q8_0_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* B;
    float* C;
    int N;
    int local_base;
    if (col_base < Nq) {
        B = Wq; C = Q; N = Nq; local_base = col_base;
    } else if (col_base < Nq + Nkv) {
        B = Wk; C = Ko; N = Nkv; local_base = col_base - Nq;
    } else {
        B = Wv; C = V; N = Nkv; local_base = col_base - Nq - Nkv;
    }

    const unsigned char* b_col[4];
    const int active_cols = (local_base + 4 <= N) ? 4 : (N - local_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B + (long long)(local_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop + 
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const unsigned char* a_blk = a_row + blk * GRIM_Q8_1_BYTES;
            float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            const signed char* a_codes = (const signed char*)(a_blk + 4);
            #pragma unroll
            for (int j = 0; j < active_cols; j++) {
                const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
                float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const signed char* b_codes = (const signed char*)(b_blk + 2);
                int iacc = 0;
                #pragma unroll
                for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e += 4) {
                    int a4; __builtin_memcpy(&a4, a_codes + e, 4);
                    int b4; __builtin_memcpy(&b4, b_codes + e, 4);
                    iacc = grim_sdot4(a4, b4, iacc);
                }
                facc[j] += d_a * (d_b * (float)iacc);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + local_base + j] = facc[j];
        }
    }
}

// Phase D.2: Fused activation quantize + QKV GEMV.
// Reads f32 activation input directly, quantizes per-block in registers,
// computes Q, K, V dot4 projections in one launch without separate quantize kernel.
extern "C" __global__ void grim_dot4_qkv_q80_f32act_gemv(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ Wq,
    const unsigned char* __restrict__ Wk,
    const unsigned char* __restrict__ Wv,
    float* __restrict__ Q,
    float* __restrict__ Ko,
    float* __restrict__ V,
    int M, int Nq, int Nkv, int KD)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    const int n_total  = Nq + 2 * Nkv;
    if (row >= M || col_base >= n_total) return;

    const int n_q_blocks = KD / GRIM_Q8_0_BLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * KD;

    const unsigned char* B;
    float* C;
    int N;
    int local_base;
    if (col_base < Nq) {
        B = Wq; C = Q; N = Nq; local_base = col_base;
    } else if (col_base < Nq + Nkv) {
        B = Wk; C = Ko; N = Nkv; local_base = col_base - Nq;
    } else {
        B = Wv; C = V; N = Nkv; local_base = col_base - Nq - Nkv;
    }

    const unsigned char* b_col[4];
    const int active_cols = (local_base + 4 <= N) ? 4 : (N - local_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B + (long long)(local_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            }

            const float d     = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            _Float16 hd = (_Float16)d;
            float d_a = (float)hd;

            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0) |
                            ((int)((unsigned char)q1) << 8) |
                            ((int)((unsigned char)q2) << 16) |
                            ((int)((unsigned char)q3) << 24);
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
                float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const signed char* b_codes = (const signed char*)(b_blk + 2);
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                    iacc = grim_sdot4(a4_reg[p], b4, iacc);
                }
                facc[j] += d_a * (d_b * (float)iacc);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + local_base + j] = facc[j];
        }
    }
}

// PLAN 4 (DukeNukem): norm-fused QKV — rms_norm prologue + per-block
// activation quantize + QKV dot4 GEMV in one launch. The prologue replays
// grim_rms_norm's exact traversal (col = lane; col < KD; col += 32) and
// formula (sqrtf(ss/KD + eps), out = x*w/rms) so results are bit-identical
// to separate norm + f32act launches; the redundant per-block sumsq reads
// one L2-resident 4KB row and is dwarfed by the eliminated launch.
extern "C" __global__ void grim_dot4_qkv_q80_norm_f32act_gemv(
    const float* __restrict__ res,
    const float* __restrict__ gamma,
    float eps,
    const unsigned char* __restrict__ Wq,
    const unsigned char* __restrict__ Wk,
    const unsigned char* __restrict__ Wv,
    float* __restrict__ Q,
    float* __restrict__ Ko,
    float* __restrict__ V,
    int M, int Nq, int Nkv, int KD)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    const int n_total  = Nq + 2 * Nkv;
    if (row >= M || col_base >= n_total) return;

    const int n_q_blocks = KD / GRIM_Q8_0_BLOCK_SIZE;
    const float* r_row = res + (long long)row * KD;

    const unsigned char* B;
    float* C;
    int N;
    int local_base;
    if (col_base < Nq) {
        B = Wq; C = Q; N = Nq; local_base = col_base;
    } else if (col_base < Nq + Nkv) {
        B = Wk; C = Ko; N = Nkv; local_base = col_base - Nq;
    } else {
        B = Wv; C = V; N = Nkv; local_base = col_base - Nq - Nkv;
    }

    const unsigned char* b_col[4];
    const int active_cols = (local_base + 4 <= N) ? 4 : (N - local_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B + (long long)(local_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    // Prologue: row sumsq with sequential accumulation on lane 0 (matching CPU
    // reference order). Replaces __shfl_xor tree reduction.
    float ss = 0.0f;
    if (lane == 0) {
        for (int col = 0; col < KD; col++) {
            float v = r_row[col];
            ss += v * v;
        }
    }
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    ss = __shfl_sync(shfl_mask, ss, 0);
    float rms = sqrtf(ss / (float)KD + eps);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            // Norm on the fly (grim_rms_norm-identical: x*w/rms), then quantize
            // exactly like the f32act body (fp max is order-exact, fp16 scale
            // round-trip, roundf codes).
            float nrm[GRIM_Q8_0_BLOCK_SIZE];
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                nrm[e] = r_row[(long long)blk * GRIM_Q8_0_BLOCK_SIZE + e]
                       * gamma[(long long)blk * GRIM_Q8_0_BLOCK_SIZE + e] / rms;
            }

            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(nrm[e]));
            }

            const float d     = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            _Float16 hd = (_Float16)d;
            float d_a = (float)hd;

            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(nrm[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(nrm[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(nrm[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(nrm[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0) |
                            ((int)((unsigned char)q1) << 8) |
                            ((int)((unsigned char)q2) << 16) |
                            ((int)((unsigned char)q3) << 24);
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
                float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const signed char* b_codes = (const signed char*)(b_blk + 2);
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                    iacc = grim_sdot4(a4_reg[p], b4, iacc);
                }
                facc[j] += d_a * (d_b * (float)iacc);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + local_base + j] = facc[j];
        }
    }
}
// ONE launch replaces (gate GEMV, up GEMV, silu_mul). Each 4-col group does
// two independent dot4 passes (gate blob row, up blob row) over the same
// quantized activation, then writes silu(g) * u. No cross-col reduction.
extern "C" __global__ void grim_dot4_gate_up_silu_q80_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ Wg,
    const unsigned char* __restrict__ Wu,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* g_col[4];
    const unsigned char* u_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        g_col[j] = (j < active_cols)
                 ? Wg + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
        u_col[j] = (j < active_cols)
                 ? Wu + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const unsigned char* a_blk = a_row + blk * GRIM_Q8_1_BYTES;
            float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            const signed char* a_codes = (const signed char*)(a_blk + 4);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                int iacc_g = 0;
                int iacc_u = 0;
                {
                    const unsigned char* b_blk = g_col[j] + blk * GRIM_Q8_0_BYTES;
                    float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                    const signed char* b_codes = (const signed char*)(b_blk + 2);
                    #pragma unroll
                    for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e += 4) {
                        int a4; __builtin_memcpy(&a4, a_codes + e, 4);
                        int b4; __builtin_memcpy(&b4, b_codes + e, 4);
                        iacc_g = grim_sdot4(a4, b4, iacc_g);
                    }
                    gacc[j] += (float)iacc_g * d_a * d_b;
                }
                {
                    const unsigned char* b_blk = u_col[j] + blk * GRIM_Q8_0_BYTES;
                    float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                    const signed char* b_codes = (const signed char*)(b_blk + 2);
                    #pragma unroll
                    for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e += 4) {
                        int a4; __builtin_memcpy(&a4, a_codes + e, 4);
                        int b4; __builtin_memcpy(&b4, b_codes + e, 4);
                        iacc_u = grim_sdot4(a4, b4, iacc_u);
                    }
                    uacc[j] += (float)iacc_u * d_a * d_b;
                }
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            float g = gacc[j];
            float u = uacc[j];
            C[(long long)row * N + col_base + j] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Phase D.2: Fused activation quantize + gate/up GEMV + SiLU epilogue.
// Takes f32 activation input directly, quantizes per-block in registers,
// computes gate & up dot4 projections and writes silu(g)*u directly to C.
extern "C" __global__ void grim_dot4_gate_up_silu_q80_f32act_gemv(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ Wg,
    const unsigned char* __restrict__ Wu,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;

    const unsigned char* g_col[4];
    const unsigned char* u_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        g_col[j] = (j < active_cols)
                 ? Wg + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
        u_col[j] = (j < active_cols)
                 ? Wu + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            }

            const float d     = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            _Float16 hd = (_Float16)d;
            float d_a = (float)hd;

            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0) |
                            ((int)((unsigned char)q1) << 8) |
                            ((int)((unsigned char)q2) << 16) |
                            ((int)((unsigned char)q3) << 24);
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                int iacc_g = 0;
                int iacc_u = 0;
                {
                    const unsigned char* b_blk = g_col[j] + blk * GRIM_Q8_0_BYTES;
                    float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                    const signed char* b_codes = (const signed char*)(b_blk + 2);
                    #pragma unroll
                    for (int p = 0; p < 8; p++) {
                        int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                        iacc_g = grim_sdot4(a4_reg[p], b4, iacc_g);
                    }
                    gacc[j] += (float)iacc_g * d_a * d_b;
                }
                {
                    const unsigned char* b_blk = u_col[j] + blk * GRIM_Q8_0_BYTES;
                    float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                    const signed char* b_codes = (const signed char*)(b_blk + 2);
                    #pragma unroll
                    for (int p = 0; p < 8; p++) {
                        int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                        iacc_u = grim_sdot4(a4_reg[p], b4, iacc_u);
                    }
                    uacc[j] += (float)iacc_u * d_a * d_b;
                }
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            float g = gacc[j];
            float u = uacc[j];
            C[(long long)row * N + col_base + j] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Graph fusion: residual add + RMSNorm + Q8_0 Gate/Up GEMV + SiLU.
// This keeps the residual stream in the graph workspace while avoiding the
// separate add_rms_norm and norm-to-f32act passes used by the split path.
extern "C" __global__ void grim_dot4_add_rms_norm_gate_up_silu_q80_gemv(
    const float* __restrict__ base,
    const float* __restrict__ attn,
    const float* __restrict__ gamma,
    float eps,
    const unsigned char* __restrict__ Wg,
    const unsigned char* __restrict__ Wu,
    float* __restrict__ residual_out,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* base_row = base + (long long)row * K;
    const float* attn_row = attn + (long long)row * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    // Sequential sum of squares on lane 0 (matching CPU reference order),
    // then broadcast rms to all lanes. Replaces __shfl_xor tree reduction.
    float ss = 0.0f;
    if (lane == 0) {
        for (int col = 0; col < K; col++) {
            float v = base_row[col] + attn_row[col];
            ss += v * v;
        }
    }
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    ss = __shfl_sync(shfl_mask, ss, 0);
    const float rms = sqrtf(ss / (float)K + eps);
    if (col_base == 0) {
        for (int col = lane; col < K; col += 32) {
            residual_out[(long long)row * K + col] = base_row[col] + attn_row[col];
        }
    }

    const unsigned char* g_col[4];
    const unsigned char* u_col[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        g_col[j] = (j < active_cols)
            ? Wg + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
            : nullptr;
        u_col[j] = (j < active_cols)
            ? Wu + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
            : nullptr;
    }

    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const int base_offset = blk * GRIM_Q8_0_BLOCK_SIZE;
            float nrm[GRIM_Q8_0_BLOCK_SIZE];
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                nrm[e] = (base_row[base_offset + e] + attn_row[base_offset + e])
                    * gamma[base_offset + e] / rms;
                amax = fmaxf(amax, __builtin_fabsf(nrm[e]));
            }
            float d = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            d = fmaxf(d, 1e-12f);
            const float d_a = (float)(_Float16)d;
            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(nrm[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(nrm[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(nrm[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(nrm[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0)
                    | ((int)((unsigned char)q1) << 8)
                    | ((int)((unsigned char)q2) << 16)
                    | ((int)((unsigned char)q3) << 24);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const unsigned char* g_blk = g_col[j] + blk * GRIM_Q8_0_BYTES;
                const unsigned char* u_blk = u_col[j] + blk * GRIM_Q8_0_BYTES;
                const float d_g = fp16_to_float_device(((const unsigned short*)g_blk)[0]);
                const float d_u = fp16_to_float_device(((const unsigned short*)u_blk)[0]);
                const signed char* g_codes = (const signed char*)(g_blk + 2);
                const signed char* u_codes = (const signed char*)(u_blk + 2);
                int iacc_g = 0;
                int iacc_u = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    int g4;
                    int u4;
                    __builtin_memcpy(&g4, g_codes + p * 4, 4);
                    __builtin_memcpy(&u4, u_codes + p * 4, 4);
                    iacc_g = grim_sdot4(a4_reg[p], g4, iacc_g);
                    iacc_u = grim_sdot4(a4_reg[p], u4, iacc_u);
                }
                gacc[j] += (float)iacc_g * d_a * d_g;
                uacc[j] += (float)iacc_u * d_a * d_u;
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            float g = gacc[j];
            float u = uacc[j];
            C[(long long)row * N + col_base + j] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// One-wave 16-output tile experiment: quantize the activation once per tile,
// then reuse it across 16 output columns instead of repeating quantization for
// every four-column group.
extern "C" __global__ void grim_dot4_q80_f32act_add_gemv_tile16(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    const float* __restrict__ residual,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int tile_base = blockIdx.x * 16;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= M || tile_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const int ncols = (tile_base + 16 <= N) ? 16 : (N - tile_base);
    const float* a_row = act_f32 + (long long)row * K;
    float facc[16] = {0.0f};

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            }
            const float d = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            const float d_a = (float)(_Float16)d;
            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0)
                    | ((int)((unsigned char)q1) << 8)
                    | ((int)((unsigned char)q2) << 16)
                    | ((int)((unsigned char)q3) << 24);
            }
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                if (j >= ncols) break;
                const unsigned char* b_blk = B_q80
                    + (long long)(tile_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                    + blk * GRIM_Q8_0_BYTES;
                const float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const signed char* b_codes = (const signed char*)(b_blk + 2);
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    int b4;
                    __builtin_memcpy(&b4, b_codes + p * 4, 4);
                    iacc = grim_sdot4(a4_reg[p], b4, iacc);
                }
                facc[j] += d_a * (d_b * (float)iacc);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < ncols; j++) {
            const long long out_idx = (long long)row * N + tile_base + j;
            const float res = (residual != nullptr) ? residual[out_idx] : 0.0f;
            C[out_idx] = res + facc[j];
        }
    }
}

// One-wave 8-output activation-reuse experiment: quantize each activation
// block once for eight output columns. This is deliberately opt-in because
// the extra accumulators reduce the number of independent output groups.
extern "C" __global__ void grim_dot4_q80_f32act_add_gemv_tile8(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    const float* __restrict__ residual,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int tile_base = blockIdx.x * 8;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= M || tile_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const int ncols = (tile_base + 8 <= N) ? 8 : (N - tile_base);
    const float* a_row = act_f32 + (long long)row * K;
    float facc[8] = {0.0f};

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            }
            const float d = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            const float d_a = (float)(_Float16)d;
            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0)
                    | ((int)((unsigned char)q1) << 8)
                    | ((int)((unsigned char)q2) << 16)
                    | ((int)((unsigned char)q3) << 24);
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= ncols) break;
                const unsigned char* b_blk = B_q80
                    + (long long)(tile_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                    + blk * GRIM_Q8_0_BYTES;
                const float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const signed char* b_codes = (const signed char*)(b_blk + 2);
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    int b4;
                    __builtin_memcpy(&b4, b_codes + p * 4, 4);
                    iacc = grim_sdot4(a4_reg[p], b4, iacc);
                }
                facc[j] += d_a * (d_b * (float)iacc);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < ncols; j++) {
            const long long out_idx = (long long)row * N + tile_base + j;
            const float res = (residual != nullptr) ? residual[out_idx] : 0.0f;
            C[out_idx] = res + facc[j];
        }
    }
}

// Phase D.2: Fused activation quantize + GEMV + optional residual add epilogue.
// Takes f32 activation input directly, quantizes per-block in registers,
// computes dot4 GEMV projection, and writes (residual ? residual[...] : 0.0f) + facc[j] directly to C.
// When residual == nullptr, acts as standard fused GEMV.
// Supports C == residual for safe in-place addition.
extern "C" __global__ void grim_dot4_q80_f32act_add_gemv(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    const float* __restrict__ residual,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q80 + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            }

            const float d     = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            _Float16 hd = (_Float16)d;
            float d_a = (float)hd;

            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0) |
                            ((int)((unsigned char)q1) << 8) |
                            ((int)((unsigned char)q2) << 16) |
                            ((int)((unsigned char)q3) << 24);
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
                float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const signed char* b_codes = (const signed char*)(b_blk + 2);
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                    iacc = grim_sdot4(a4_reg[p], b4, iacc);
                }
                facc[j] += d_a * (d_b * (float)iacc);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            long long out_idx = (long long)row * N + col_base + j;
            float res = (residual != nullptr) ? residual[out_idx] : 0.0f;
            C[out_idx] = res + facc[j];
        }
    }
}

__launch_bounds__(32)
extern "C" __global__ void grim_quantize_q8_1(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int K,
    int n_rows)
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

    float val = (tid < GRIM_Q8_1_BLOCK_SIZE) ? row_src[tid] : 0.0f;

    // Sequential max on lane 0 (matching CPU reference order), then broadcast.
    // Replaces __shfl_xor tree reduction which reassociates f32 comparisons
    // across lanes.
    float amax = __builtin_fabsf(val);
    if (tid == 0) {
        for (int i = 1; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            const float v = __builtin_fabsf(row_src[i]);
            if (v > amax) amax = v;
        }
    }
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    amax = __shfl_sync(shfl_mask, amax, 0);

    const float d = (amax > 1e-9f) ? (amax / 127.0f) : 0.0f;
    float q_flt = (d > 0.0f) ? __builtin_roundf(val / d) : 0.0f;
    if (q_flt > 127.0f) q_flt = 127.0f;
    if (q_flt < -127.0f) q_flt = -127.0f;
    signed char qi = (signed char)q_flt;

    // Sequential sum on lane 0, then broadcast. Replaces __shfl_xor tree
    // reduction which reassociates f32 adds across lanes.
    // Lane 0 accumulates all 32 codes itself, so it must start from 0. Seeding
    // it with its own `qi` counted code 0 twice and skewed every block sum.
    float fsum = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            float qi_f = (d > 0.0f) ? __builtin_roundf(row_src[i] / d) : 0.0f;
            if (qi_f > 127.0f) qi_f = 127.0f;
            if (qi_f < -127.0f) qi_f = -127.0f;
            fsum += qi_f;
        }
    }
    fsum = __shfl_sync(shfl_mask, fsum, 0);

    if (tid == 0) {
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

    if (tid < GRIM_Q8_1_BLOCK_SIZE) {
        ((signed char*)(row_dst + 4))[tid] = qi;
    }
}

// Q8_1 quantizer with an optional f16 mirror, for callers that need the q8_1
// payload AND the same activation as f16 (a later GEMM's A operand) from one
// pass over the tensor.
//
// The body is duplicated VERBATIM from grim_quantize_q8_1 on purpose: that
// kernel is on the Gate D path and this source is append-only, so the existing
// entry stays byte-identical. The q8_1 stores here are the same code in the
// same order; the mirror store is the only addition, and it reuses `val`,
// which is already in a register. `dst_f16 == nullptr` is a no-op and must
// stay byte-identical to the 4-argument entry
// (tests/quantize_q8_1_f16_mirror.rs asserts codes, scale and sum bitwise).
__launch_bounds__(32)
extern "C" __global__ void grim_quantize_q8_1_f16(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int K,
    int n_rows,
    _Float16* __restrict__ dst_f16)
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

    float val = (tid < GRIM_Q8_1_BLOCK_SIZE) ? row_src[tid] : 0.0f;

    // Sequential max on lane 0 (matching CPU reference order), then broadcast.
    float amax = __builtin_fabsf(val);
    if (tid == 0) {
        for (int i = 1; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            const float v = __builtin_fabsf(row_src[i]);
            if (v > amax) amax = v;
        }
    }
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    amax = __shfl_sync(shfl_mask, amax, 0);

    const float d = (amax > 1e-9f) ? (amax / 127.0f) : 0.0f;
    float q_flt = (d > 0.0f) ? __builtin_roundf(val / d) : 0.0f;
    if (q_flt > 127.0f) q_flt = 127.0f;
    if (q_flt < -127.0f) q_flt = -127.0f;
    signed char qi = (signed char)q_flt;

    // Sequential sum on lane 0, then broadcast. Lane 0 accumulates all 32
    // codes itself, so it starts from 0.
    float fsum = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            float qi_f = (d > 0.0f) ? __builtin_roundf(row_src[i] / d) : 0.0f;
            if (qi_f > 127.0f) qi_f = 127.0f;
            if (qi_f < -127.0f) qi_f = -127.0f;
            fsum += qi_f;
        }
    }
    fsum = __shfl_sync(shfl_mask, fsum, 0);

    if (tid == 0) {
        // Overflow guard: clamp scale and sum to the finite half range.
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

    if (tid < GRIM_Q8_1_BLOCK_SIZE) {
        ((signed char*)(row_dst + 4))[tid] = qi;
        // Optional f16 mirror: one store from the register the q8_1 code above
        // was derived from, instead of a second full read+write pass.
        if (dst_f16 != nullptr) {
            dst_f16[(long long)row * K + blk * GRIM_Q8_1_BLOCK_SIZE + tid] = (_Float16)val;
        }
    }
}

// SPEED-FP32-GEMV: custom FP32 matrix-vector multiply for the output projection
// (lm_head). rocBLAS is pathologically slow at M=1 GEMV (1.45 ms for N=65536,
// K=1024) because it dispatches a full GEMM kernel with workspace allocation and
// teardown per call. This kernel matches the proven dot4 pattern (1 wave per
// block, 4 columns per block) for reliable JIT on RDNA4.
extern "C" __global__ void grim_fp32_gemv(
    const float* __restrict__ act,   // [M, K]
    const float* __restrict__ weight, // [N, K]
    float* __restrict__ out,         // [M, N]
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const float* a_row = act + (long long)row * K;
    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
            ? (const unsigned char*)(weight + (long long)(col_base + j) * K)
            : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = lane; blk < K; blk += 32) {
        float a = a_row[blk];
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            float b = ((const float*)b_col[j])[blk];
            facc[j] += a * b;
        }
    }

    // Shuffle reduction within the wave.
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            out[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

// Step 2.2 (#1 + #2): FP32 GEMV v2 with 4-column load batching + 4x K-step
// unrolling (16 weight loads in flight per wave step before the FMA loop).
// Preserves the exact per-lane accumulation order of `grim_fp32_gemv` (bit-identical).
extern "C" __global__ void __launch_bounds__(32) grim_fp32_gemv_v2(
    const float* __restrict__ act,    // [M, K]
    const float* __restrict__ weight, // [N, K]
    float* __restrict__ out,          // [M, N]
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const float* a_row = act + (long long)row * K;
    const float* b0 = weight + (long long)col_base * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    // v5-style predicated single loop: the fast loop + scalar tail collapse
    // into one 4-wide step. Same 16-floats-in-flight batching and the same
    // per-lane ascending K order; out-of-range loads read 0.0, and
    // `facc + 0.0f` is an exact identity (facc starts +0.0 and never turns
    // -0.0), so the output stays bit-identical to `grim_fp32_gemv`.
    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = lane; blk < K; blk += 128) {
        const int b1 = blk + 32;
        const int b2 = blk + 64;
        const int b3 = blk + 96;
        const float a_v[4] = {
            a_row[blk],
            (b1 < K) ? a_row[b1] : 0.0f,
            (b2 < K) ? a_row[b2] : 0.0f,
            (b3 < K) ? a_row[b3] : 0.0f,
        };

        float b_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const float* bj = b0 + (long long)j * K;
                b_v[j][0] = bj[blk];
                b_v[j][1] = (b1 < K) ? bj[b1] : 0.0f;
                b_v[j][2] = (b2 < K) ? bj[b2] : 0.0f;
                b_v[j][3] = (b3 < K) ? bj[b3] : 0.0f;
            } else {
                b_v[j][0] = 0.0f;
                b_v[j][1] = 0.0f;
                b_v[j][2] = 0.0f;
                b_v[j][3] = 0.0f;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            facc[j] += a_v[0] * b_v[j][0];
            facc[j] += a_v[1] * b_v[j][1];
            facc[j] += a_v[2] * b_v[j][2];
            facc[j] += a_v[3] * b_v[j][3];
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            out[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) grim_fp32_gemv_row_per_cta(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int n = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M || n >= N) return;

    const float* a_row = A + (long long)m * K;
    const float* b_row = B + (long long)n * K;
    float sum = 0.0f;
    for (int k = tid; k < K; k += 256) {
        sum += a_row[k] * b_row[k];
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor(sum, off);
    }
    __shared__ float s_warp[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor(v, off);
        }
        if (lane == 0) {
            C[(long long)m * N + n] = v;
        }
    }
}

// ──────────────────────────────────────────────────────────────────── grim_fp32_mm_tile
// 2D CTA-tiled MM / GEMV variant based on Charon/Scythe architectural lessons:
// 1. CTA parallelism (256 threads = 8 waves on RDNA4)
// 2. 128-bit vectorized float4 loads across K
// 3. Tile size: M_tile = 1, N_tile = 64 columns per CTA.
// 4. Each wave of 32 threads computes 8 output columns cooperatively over K.
extern "C" __global__ void __launch_bounds__(256) grim_fp32_mm_tile(
    const float* __restrict__ act,    // [M, K]
    const float* __restrict__ weight, // [N, K]
    float* __restrict__ out,          // [M, N]
    int M, int N, int K)
{
    const int cta_col_base = blockIdx.x * 64;
    const int row          = blockIdx.y;
    if (row >= M || cta_col_base >= N) return;

    const int wave_id = threadIdx.x / 32; // 0..7
    const int lane    = threadIdx.x % 32; // 0..31

    const int wave_col_base = cta_col_base + wave_id * 8;
    if (wave_col_base >= N) return;

    const int active_cols = (wave_col_base + 8 <= N) ? 8 : (N - wave_col_base);
    const float* a_row = act + (long long)row * K;
    const float4* a_vec = reinterpret_cast<const float4*>(a_row);
    const int K_vec = K / 4;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const float4* w_vec[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols) {
            w_vec[j] = reinterpret_cast<const float4*>(weight + (long long)(wave_col_base + j) * K);
        } else {
            w_vec[j] = nullptr;
        }
    }

    // Each lane in the wave strides across K_vec by 32
    for (int k_idx = lane; k_idx < K_vec; k_idx += 32) {
        float4 a4 = a_vec[k_idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= active_cols) break;
            float4 w4 = w_vec[j][k_idx];
            acc[j] += a4.x * w4.x + a4.y * w4.y + a4.z * w4.z + a4.w * w4.w;
        }
    }

    // Intra-wave shuffle reduction
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[j] += __shfl_xor(acc[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; ++j) {
            out[(long long)row * N + wave_col_base + j] = acc[j];
        }
    }
}

// ──────────────────────────────────────────────────────────────────── grim_fp32_mm_splitk_lds
// Step 1: Split-K Parallelism + Cooperative LDS Activation Caching.
// Grid: (N.div_ceil(64), M, split_k)
// Each block computes partial dot-product over slice of K, storing activations in LDS,
// and uses atomicAdd into out.
extern "C" __global__ void __launch_bounds__(256) grim_fp32_mm_splitk_lds(
    const float* __restrict__ act,    // [M, K]
    const float* __restrict__ weight, // [N, K]
    float* __restrict__ out,          // [M, N]
    int M, int N, int K, int split_k)
{
    const int cta_col_base = blockIdx.x * 64;
    const int row          = blockIdx.y;
    const int k_slice      = blockIdx.z;

    if (row >= M || cta_col_base >= N || k_slice >= split_k) return;

    const int wave_id = threadIdx.x / 32; // 0..7
    const int lane    = threadIdx.x % 32; // 0..31

    const int wave_col_base = cta_col_base + wave_id * 8;
    const int active_cols = (wave_col_base < N)
        ? ((wave_col_base + 8 <= N) ? 8 : (N - wave_col_base))
        : 0;

    const int K_vec = K / 4;
    const int k_per_slice = (K_vec + split_k - 1) / split_k;
    const int k_start = k_slice * k_per_slice;
    const int k_end = (k_start + k_per_slice < K_vec) ? (k_start + k_per_slice) : K_vec;

    const float* a_row = act + (long long)row * K;
    const float4* a_vec = reinterpret_cast<const float4*>(a_row);

    const float4* w_vec[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols) {
            w_vec[j] = reinterpret_cast<const float4*>(weight + (long long)(wave_col_base + j) * K);
        } else {
            w_vec[j] = nullptr;
        }
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Process chunk in tiles of 256 float4s (1024 floats) via cooperative LDS staging
    __shared__ float4 s_a[256];

    for (int chunk_base = k_start; chunk_base < k_end; chunk_base += 256) {
        // Cooperative load of activation slice into LDS by all 256 threads
        int load_idx = chunk_base + threadIdx.x;
        s_a[threadIdx.x] = (load_idx < k_end) ? a_vec[load_idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        __syncthreads();

        const int chunk_limit = (k_end - chunk_base < 256) ? (k_end - chunk_base) : 256;

        if (active_cols > 0) {
            for (int k_off = lane; k_off < chunk_limit; k_off += 32) {
                float4 a4 = s_a[k_off];
                int glob_k = chunk_base + k_off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= active_cols) break;
                    float4 w4 = w_vec[j][glob_k];
                    acc[j] += a4.x * w4.x + a4.y * w4.y + a4.z * w4.z + a4.w * w4.w;
                }
            }
        }
        __syncthreads();
    }

    if (active_cols > 0) {
        // Intra-wave shuffle reduction
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[j] += __shfl_xor(acc[j], off);
            }
        }

        if (lane == 0) {
            if (split_k == 1) {
                #pragma unroll
                for (int j = 0; j < active_cols; ++j) {
                    out[(long long)row * N + wave_col_base + j] = acc[j];
                }
            } else {
                #pragma unroll
                for (int j = 0; j < active_cols; ++j) {
                    atomicAdd(out + ((long long)row * N + wave_col_base + j), acc[j]);
                }
            }
        }
    }
}

// ──────────────────────────────────────────────────────────────────── grim_fp32_gate_up_silu_mm_tile
// Step 2: Fused Gate-Up GEMV + SwiGLU in-register epilogue.
// In a standard SwiGLU layer:
//   gate = act * W_gate
//   up   = act * W_up
//   out  = silu(gate) * up
// This kernel streams W_gate and W_up concurrently in a single launch, caches `act` in LDS,
// computes both gate and up projections in registers, and writes `silu(g) * u` directly to out.
// Grid: (N.div_ceil(64), M, 1), Block: 256
extern "C" __global__ void __launch_bounds__(256) grim_fp32_gate_up_silu_mm_tile(
    const float* __restrict__ act,     // [M, K]
    const float* __restrict__ gate_w,  // [N, K]
    const float* __restrict__ up_w,    // [N, K]
    float* __restrict__ out,           // [M, N]
    int M, int N, int K)
{
    const int cta_col_base = blockIdx.x * 64;
    const int row          = blockIdx.y;

    if (row >= M || cta_col_base >= N) return;

    const int wave_id = threadIdx.x / 32; // 0..7
    const int lane    = threadIdx.x % 32; // 0..31

    const int wave_col_base = cta_col_base + wave_id * 8;
    const int active_cols = (wave_col_base < N)
        ? ((wave_col_base + 8 <= N) ? 8 : (N - wave_col_base))
        : 0;

    const int K_vec = K / 4;
    const float* a_row = act + (long long)row * K;
    const float4* a_vec = reinterpret_cast<const float4*>(a_row);

    const float4* gw_vec[8];
    const float4* uw_vec[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols) {
            gw_vec[j] = reinterpret_cast<const float4*>(gate_w + (long long)(wave_col_base + j) * K);
            uw_vec[j] = reinterpret_cast<const float4*>(up_w   + (long long)(wave_col_base + j) * K);
        } else {
            gw_vec[j] = nullptr;
            uw_vec[j] = nullptr;
        }
    }

    float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ float4 s_a[256];

    for (int chunk_base = 0; chunk_base < K_vec; chunk_base += 256) {
        int load_idx = chunk_base + threadIdx.x;
        s_a[threadIdx.x] = (load_idx < K_vec) ? a_vec[load_idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        __syncthreads();

        const int chunk_limit = (K_vec - chunk_base < 256) ? (K_vec - chunk_base) : 256;

        if (active_cols > 0) {
            for (int k_off = lane; k_off < chunk_limit; k_off += 32) {
                float4 a4 = s_a[k_off];
                int glob_k = chunk_base + k_off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= active_cols) break;
                    float4 g4 = gw_vec[j][glob_k];
                    float4 u4 = uw_vec[j][glob_k];
                    g_acc[j] += a4.x * g4.x + a4.y * g4.y + a4.z * g4.z + a4.w * g4.w;
                    u_acc[j] += a4.x * u4.x + a4.y * u4.y + a4.z * u4.z + a4.w * u4.w;
                }
            }
        }
        __syncthreads();
    }

    if (active_cols > 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                g_acc[j] += __shfl_xor(g_acc[j], off);
                u_acc[j] += __shfl_xor(u_acc[j], off);
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < active_cols; ++j) {
                float g = g_acc[j];
                float u = u_acc[j];
                // In-register SiLU(g) * u
                float silu_g = g / (1.0f + expf(-g));
                out[(long long)row * N + wave_col_base + j] = silu_g * u;
            }
        }
    }
}

// PLAN 2 (Phase D launch reduction): Fused activation quantize + dot4 GEMV.
// Cooperatively quantizes 32-element blocks of act_f32 into LDS, then computes
// dot4 against Q8_0 weights with zero separate quantize launch.
// The Q8_0 x f32-activation dot4 GEMV BODY — the SECOND of the format's two
// launcher variants (the first is the prequantized-q8_1 one above).
//
// Same discipline as that body: the wave's arm calls THIS function, so the
// ring's answer is bit-identical to the launcher's. The models' plain Q8_0
// paths are the f32-activation ones, so this is the body a Q8_0 dot4 node
// would actually name.
//
// One call is one 32-lane GROUP's share of the work: the group owns the
// output row `row` and the four output columns starting at `col_base`, and
// its 32 lanes split the K-blocks. The 32-lane granularity is load-bearing
// (the reduction is a 32-lane shuffle tree).
__device__ __forceinline__ void grim_dot4_q80_f32act_gemv_body(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K,
    int row, int col_base, int lane)
{
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q80 + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

        // 1. Quantize lane's 32-element block into local registers
        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
        }

        const float d     = amax / 127.0f;
        const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
        _Float16 hd = (_Float16)d;
        float d_a = (float)hd;

        // Pack 32 signed chars into 8 int32s in registers
        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
            signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
            signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
            signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
            float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const signed char* b_codes = (const signed char*)(b_blk + 2);

            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                int b4;
                __builtin_memcpy(&b4, b_codes + p * 4, 4);
                iacc = grim_sdot4(a4_reg[p], b4, iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    // Lane 0 accumulates all Q8_0 blocks sequentially (matching CPU reference
    // order), then writes output. Replaces the per-lane strided loop +
    // __shfl_xor reduction which reassociates f32 adds across lanes.
    if (lane == 0) {
        for (int blk = 0; blk < n_q_blocks; blk++) {
            const float* blk_src = act_f32 + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            }

            const float d     = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (1.0f / d) : 0.0f;
            _Float16 hd = (_Float16)d;
            float d_a = (float)hd;

            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0) |
                            ((int)((unsigned char)q1) << 8) |
                            ((int)((unsigned char)q2) << 16) |
                            ((int)((unsigned char)q3) << 24);
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
                float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                const signed char* b_codes = (const signed char*)(b_blk + 2);
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                    iacc = grim_sdot4(a4_reg[p], b4, iacc);
                }
                facc[j] += d_a * (d_b * (float)iacc);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void grim_dot4_q80_f32act_gemv(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_q80_f32act_gemv_body(
        act_f32, B_q80, C, M, N, K, blockIdx.y, blockIdx.x * 4, threadIdx.x);
}

typedef int __attribute__((aligned(2))) grim_i32_a2;
// res0-T2 SPARSITY LEVER: activation-dead k-group skip variant of
// grim_dot4_q80_f32act_gemv_v2 (the PRODUCTION dense kernel). A 32-wide
// activation block whose max|a| < tau * row-max contributes negligibly to
// every output column; the skip variant drops its ENTIRE weight stream, so
// the skipped block fraction IS the skipped weight-byte fraction (probe
// 189e047d + sec-15 addendum 2: 65.7% of the 9B's real decode rows at
// tau=0.10). Self-contained: an order-free bitwise-max row-max prepass.
//
// NUMERICS CONTRACT: this is a MIRROR OF V2 — same per-block quantization,
// same 32-lane shuffle-tree reduction (offsets 16..1), NOT the v1 lane-0
// recompute. v1 and v2 were believed bit-identical; they are NOT (measured:
// 1024/1024 outputs differ, max|delta| 11.3 at m=1 n=1024 k=1024), and the
// first skip variant mirrored v1 — production tau>0 runs diverged from the
// v2 baseline even at tau=0.005 with ~zero groups skipped, garbling
// generation. At tau=0 this kernel is bit-identical to v2; that identity is
// the parity gate (tests/v2_skip_check.rs). Accuracy at tau>0 is NOT
// byte-identity territory: oracle closeness + PPL gate it.
extern "C" __global__ void grim_dot4_q80_f32act_gemv_skip(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K,
    float tau)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;
    const long long col_stride = (long long)n_q_blocks * GRIM_Q8_0_BYTES;
    const unsigned char* b0 = B_q80 + (long long)col_base * col_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    // Prepass: per-lane max over its strided blocks, then bitwise max across
    // the wave. Max is exact under any association.
    float row_max = 0.0f;
    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            row_max = fmaxf(row_max, __builtin_fabsf(blk_src[e]));
        }
    }
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(shfl_mask, row_max, off));
    }
    const float thresh = tau * row_max;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
        }
        if (amax < thresh) continue;   // dead block: skip its weight bytes

        const float d     = amax / 127.0f;
        const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
        _Float16 hd = (_Float16)d;
        const float d_a = (float)hd;

        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
            signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
            signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
            signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        unsigned short db_v[4];
        int b_v[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q8_0_BYTES;
                db_v[j] = ((const unsigned short*)b_blk)[0];
                const grim_i32_a2* bw = (const grim_i32_a2*)(b_blk + 2);
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = bw[p];
                }
            } else {
                db_v[j] = 0u;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = 0;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            float d_b = fp16_to_float_device(db_v[j]);
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                iacc = grim_sdot4(a4_reg[p], b_v[j][p], iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    // SAME 32-lane shuffle-tree reduction as v2 (offsets 16..1).
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_q80_f32act_gemv_v2(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;
    const long long col_stride = (long long)n_q_blocks * GRIM_Q8_0_BYTES;
    const unsigned char* b0 = B_q80 + (long long)col_base * col_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
        }

        const float d     = amax / 127.0f;
        const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
        _Float16 hd = (_Float16)d;
        const float d_a = (float)hd;

        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
            signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
            signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
            signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        unsigned short db_v[4];
        int b_v[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q8_0_BYTES;
                db_v[j] = ((const unsigned short*)b_blk)[0];
                const grim_i32_a2* bw = (const grim_i32_a2*)(b_blk + 2);
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = bw[p];
                }
            } else {
                db_v[j] = 0u;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = 0;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d_b = fp16_to_float_device(db_v[j]);
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                iacc = grim_sdot4(a4_reg[p], b_v[j][p], iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

// MTP M-row arm (GRIM_MTP_MROW_GEMV): shared-read Q8_0 x f32-activation GEMV.
//
// One wave per 4 output columns serves ALL M rows: each weight block is loaded
// and dequantized ONCE, then dotted against every row's activation block. The
// per-row arithmetic is the exact expression tree of
// `grim_dot4_q80_f32act_gemv_v2` at the same lane mapping - same activation
// quantization (amax over 32 elements, d = amax/127 stored through _Float16),
// same ascending sudot4 chain over the 8 packed quads, same
// `facc += d_a * (d_b * iacc)` accumulation over the lane-strided block order,
// same xor-butterfly cross-lane reduction - so every row is BITWISE equal to a
// one-row launch of the M=1 kernel. The saving is weight traffic (one read for
// M rows instead of M), not a changed reduction order.
#define GRIM_MROW_GEMV_MAX 4
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q80_f32act_gemv_mrow(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int lane     = threadIdx.x;
    if (col_base >= N) return;

    const int rows = (M < GRIM_MROW_GEMV_MAX) ? M : GRIM_MROW_GEMV_MAX;
    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const long long col_stride = (long long)n_q_blocks * GRIM_Q8_0_BYTES;
    const unsigned char* b0 = B_q80 + (long long)col_base * col_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    float facc[GRIM_MROW_GEMV_MAX][4];
    #pragma unroll
    for (int r = 0; r < GRIM_MROW_GEMV_MAX; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        // Weight block: read once, reused by every row below.
        unsigned short db_v[4];
        int b_v[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q8_0_BYTES;
                db_v[j] = ((const unsigned short*)b_blk)[0];
                const grim_i32_a2* bw = (const grim_i32_a2*)(b_blk + 2);
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = bw[p];
                }
            } else {
                db_v[j] = 0u;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = 0;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < GRIM_MROW_GEMV_MAX; r++) {
            if (r >= rows) break;
            const float* blk_src =
                act_f32 + (long long)r * K + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            }

            const float d     = amax / 127.0f;
            const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
            _Float16 hd = (_Float16)d;
            const float d_a = (float)hd;

            int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
                a4_reg[p] = (int)((unsigned char)q0) |
                            ((int)((unsigned char)q1) << 8) |
                            ((int)((unsigned char)q2) << 16) |
                            ((int)((unsigned char)q3) << 24);
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const float d_b = fp16_to_float_device(db_v[j]);
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    iacc = grim_sdot4(a4_reg[p], b_v[j][p], iacc);
                }
                facc[r][j] += d_a * (d_b * (float)iacc);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < GRIM_MROW_GEMV_MAX; r++) {
        if (r >= rows) break;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                facc[r][j] += __shfl_xor(facc[r][j], off);
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < active_cols; j++) {
                C[(long long)r * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_q80_f32act_gemv_v2_4w(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave_id) * 4;
    const int row      = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;
    const long long col_stride = (long long)n_q_blocks * GRIM_Q8_0_BYTES;
    const unsigned char* b0 = B_q80 + (long long)col_base * col_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const float* blk_src = a_row + (long long)blk * GRIM_Q8_0_BLOCK_SIZE;

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
        }

        const float d     = amax / 127.0f;
        const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
        _Float16 hd = (_Float16)d;
        const float d_a = (float)hd;

        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_d);
            signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_d);
            signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_d);
            signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_d);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        unsigned short db_v[4];
        int b_v[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q8_0_BYTES;
                db_v[j] = ((const unsigned short*)b_blk)[0];
                const grim_i32_a2* bw = (const grim_i32_a2*)(b_blk + 2);
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = bw[p];
                }
            } else {
                db_v[j] = 0u;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = 0;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d_b = fp16_to_float_device(db_v[j]);
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                iacc = grim_sdot4(a4_reg[p], b_v[j][p], iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// PLAN 4 (DukeNukem) Task 3: generic norm-fused single-projection GEMV.
// rms_norm prologue (grim_rms_norm-identical traversal + formula) + per-block
// quantize + dot4 GEMV in one launch. Feeds shortconv in_proj, lm_head, and
// any Q8_0 dot4 projection whose input is rms-normed. Bit-identical to
// separate norm + f32act launches.
extern "C" __global__ void grim_dot4_q80_norm_f32act_gemv(
    const float* __restrict__ res,
    const float* __restrict__ gamma,
    float eps,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* r_row = res + (long long)row * K;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q80 + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    // Prologue: row sumsq with grim_rms_norm-identical traversal and formula.
    float ss = 0.0f;
    for (int col = lane; col < K; col += 32) {
        float v = r_row[col];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor(ss, off);
    float rms = sqrtf(ss / (float)K + eps);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        float nrm[GRIM_Q8_0_BLOCK_SIZE];
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            nrm[e] = r_row[(long long)blk * GRIM_Q8_0_BLOCK_SIZE + e]
                   * gamma[(long long)blk * GRIM_Q8_0_BLOCK_SIZE + e] / rms;
        }

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            amax = fmaxf(amax, __builtin_fabsf(nrm[e]));
        }

        const float d     = amax / 127.0f;
        const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
        _Float16 hd = (_Float16)d;
        float d_a = (float)hd;

        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(nrm[p * 4 + 0] * inv_d);
            signed char q1 = (signed char)__builtin_roundf(nrm[p * 4 + 1] * inv_d);
            signed char q2 = (signed char)__builtin_roundf(nrm[p * 4 + 2] * inv_d);
            signed char q3 = (signed char)__builtin_roundf(nrm[p * 4 + 3] * inv_d);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
            float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const signed char* b_codes = (const signed char*)(b_blk + 2);
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                iacc = grim_sdot4(a4_reg[p], b4, iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void grim_dot4_q80_norm_f32act_argmax_u64(
    const float* __restrict__ res,
    const float* __restrict__ gamma,
    float eps,
    const unsigned char* __restrict__ B_q80,
    unsigned long long* __restrict__ C_u64,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const float* r_row = res + (long long)row * K;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q80 + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    // Prologue: row sumsq with grim_rms_norm-identical traversal and formula.
    float ss = 0.0f;
    for (int col = lane; col < K; col += 32) {
        float v = r_row[col];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor(ss, off);
    float rms = sqrtf(ss / (float)K + eps);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        float nrm[GRIM_Q8_0_BLOCK_SIZE];
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            nrm[e] = r_row[(long long)blk * GRIM_Q8_0_BLOCK_SIZE + e]
                   * gamma[(long long)blk * GRIM_Q8_0_BLOCK_SIZE + e] / rms;
        }

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e++) {
            amax = fmaxf(amax, __builtin_fabsf(nrm[e]));
        }

        const float d     = amax / 127.0f;
        const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
        _Float16 hd = (_Float16)d;
        float d_a = (float)hd;

        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(nrm[p * 4 + 0] * inv_d);
            signed char q1 = (signed char)__builtin_roundf(nrm[p * 4 + 1] * inv_d);
            signed char q2 = (signed char)__builtin_roundf(nrm[p * 4 + 2] * inv_d);
            signed char q3 = (signed char)__builtin_roundf(nrm[p * 4 + 3] * inv_d);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
            float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const signed char* b_codes = (const signed char*)(b_blk + 2);
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                int b4; __builtin_memcpy(&b4, b_codes + p * 4, 4);
                iacc = grim_sdot4(a4_reg[p], b4, iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0 && active_cols > 0) {
        float best_v = facc[0];
        int best_i = col_base;
        for (int j = 1; j < active_cols; j++) {
            if (facc[j] >= best_v) {
                best_v = facc[j];
                best_i = col_base + j;
            }
        }
        unsigned int bits = __float_as_uint(best_v);
        unsigned int ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        unsigned long long packed = ((unsigned long long)ordered << 32) | (unsigned int)best_i;
        atomicMax(C_u64 + row, packed);
    }
}


// The Q8_0 x Q8_1 GEMV BODY, shared by the standalone kernel and the ring's
// `OP_Q8_0_DOT4` arm (plan PM-6 / condition 4).
//
// One call is one 32-lane GROUP's share of the work: the group owns the
// output row `row` and the four output columns starting at `col_base`, and
// its 32 lanes split the K-blocks between them. The final reduction is a
// 32-lane shuffle tree (offsets 16..1), so the group MUST be 32 lanes: on a
// wave64 card a 32-lane group is half a wave, and XOR with 16 never crosses
// that half, so the tree still reduces exactly those 32 lanes.
//
// The standalone kernel launches this with blockDim=32 (one group per block);
// the wave's arm calls it once per 32-lane group of its 128 threads. SAME
// source, SAME per-lane block loop, SAME reduction order — so the arm's
// result is BIT-IDENTICAL to the launcher's, which is what the gate asserts.
// Two copies of this arithmetic would drift (and a quantized GEMM's rounding
// is exactly the kind of thing that hides a drift until the logits move).
__device__ __forceinline__ void grim_dot4_q80_q81_gemv_body(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K,
    int row, int col_base, int lane)
{
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q80 + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const unsigned char* a_blk = a_row + blk * GRIM_Q8_1_BYTES;
        float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        const signed char* a_codes = (const signed char*)(a_blk + 4);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
            float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const signed char* b_codes = (const signed char*)(b_blk + 2);

            int iacc = 0;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e += 4) {
                int a4;
                __builtin_memcpy(&a4, a_codes + e, 4);
                int b4;
                __builtin_memcpy(&b4, b_codes + e, 4);
                iacc = grim_sdot4(a4, b4, iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


extern "C" __global__ void grim_dot4_q80_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_q80_q81_gemv_body(A_q81, B_q80, C, M, N, K,
                                blockIdx.y, blockIdx.x * 4, threadIdx.x);
}

// Step 2.2 (#1 + #2): Q8_0 × Q8_1 GEMV v2 with 4-column load batching (`d_b`
// + 2-byte-aligned 32-bit `b_codes` words loaded across all 4 columns before
// the `grim_sdot4` loop). 100% bit-identical to `grim_dot4_q80_q81_gemv`.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q80_q81_gemv_v2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q_blocks * GRIM_Q8_1_BYTES;
    const long long col_stride = (long long)n_q_blocks * GRIM_Q8_0_BYTES;
    const unsigned char* b0 = B_q80 + (long long)col_base * col_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4_reg[8];
        __builtin_memcpy(a4_reg, a_blk + 4, 32);

        unsigned short db_v[4];
        int b_v[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q8_0_BYTES;
                db_v[j] = ((const unsigned short*)b_blk)[0];
                const grim_i32_a2* bw = (const grim_i32_a2*)(b_blk + 2);
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = bw[p];
                }
            } else {
                db_v[j] = 0u;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = 0;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d_b = fp16_to_float_device(db_v[j]);
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                iacc = grim_sdot4(a4_reg[p], b_v[j][p], iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// Down-projection activation-reuse experiment: consume a prequantized Q8.1
// activation row and add the residual in the same Wave32 dot4 launch. This
// trades the default one-launch F32 quantize+dot4 path for two stable graph
// nodes, so it is opt-in and must be measured end-to-end.
extern "C" __global__ void grim_dot4_q80_q81_add_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q80,
    const float* __restrict__ residual,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q_blocks * GRIM_Q8_1_BYTES;
    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
            ? B_q80 + (long long)(col_base + j) * n_q_blocks * GRIM_Q8_0_BYTES
            : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const unsigned char* a_blk = a_row + blk * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        const signed char* a_codes = (const signed char*)(a_blk + 4);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b_col[j] + blk * GRIM_Q8_0_BYTES;
            const float d_b = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const signed char* b_codes = (const signed char*)(b_blk + 2);
            int iacc = 0;
            #pragma unroll
            for (int e = 0; e < GRIM_Q8_0_BLOCK_SIZE; e += 4) {
                int a4;
                int b4;
                __builtin_memcpy(&a4, a_codes + e, 4);
                __builtin_memcpy(&b4, b_codes + e, 4);
                iacc = grim_sdot4(a4, b4, iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc[j] += __shfl_xor(facc[j], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            const long long out_idx = (long long)row * N + col_base + j;
            const float res = (residual != nullptr) ? residual[out_idx] : 0.0f;
            C[out_idx] = res + facc[j];
        }
    }
}

__device__ __forceinline__ unsigned grim_pk_f16(float lo, float hi) {
    _Float16 a = (_Float16)lo;
    _Float16 b = (_Float16)hi;
    unsigned short ba, bb;
    __builtin_memcpy(&ba, &a, 2);
    __builtin_memcpy(&bb, &b, 2);
    return (unsigned)ba | ((unsigned)bb << 16);
}

__device__ __forceinline__ float grim_fdot2_f32_f16(unsigned a, unsigned b, float c) {
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2((__attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16)a,
                                  (__attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16)b,
                                  c, false);
#else
    float res = c;
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(res) : "v"(a), "v"(b));
    return res;
#endif
}

__device__ __forceinline__ float grim_fdot2_f32_bf16(unsigned a, unsigned b, float c) {
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_fdot2_f32_bf16)
    return __builtin_amdgcn_fdot2_f32_bf16(
        (__attribute__((__vector_size__(2 * sizeof(unsigned short)))) unsigned short)a,
        (__attribute__((__vector_size__(2 * sizeof(unsigned short)))) unsigned short)b,
        c, false);
#else
    // Software fallback for architectures without dot12-insts
    unsigned int a0_bits = ((unsigned int)(a & 0xFFFF)) << 16;
    unsigned int a1_bits = ((unsigned int)(a >> 16)) << 16;
    unsigned int b0_bits = ((unsigned int)(b & 0xFFFF)) << 16;
    unsigned int b1_bits = ((unsigned int)(b >> 16)) << 16;
    float a0, a1, b0, b1;
    __builtin_memcpy(&a0, &a0_bits, 4);
    __builtin_memcpy(&a1, &a1_bits, 4);
    __builtin_memcpy(&b0, &b0_bits, 4);
    __builtin_memcpy(&b1, &b1_bits, 4);
    return fmaf(a0, b0, fmaf(a1, b1, c));
#endif
}

__device__ __forceinline__ unsigned short grim_float_to_bf16_rn(float f) {
    unsigned int x;
    __builtin_memcpy(&x, &f, 4);
    unsigned int lsb = (x >> 16) & 1;
    unsigned int rounding = 0x7fff + lsb;
    x += rounding;
    return (unsigned short)(x >> 16);
}

__device__ __forceinline__ unsigned short grim_float_to_f16_rn(float f) {
    _Float16 h = (_Float16)f;
    unsigned short res;
    __builtin_memcpy(&res, &h, 2);
    return res;
}

// ─── Native FP16 × FP16 dot2 GEMV (V_DOT2_F32_F16) ─────────────────────────
// B is row-major/transposed natural weights [N, K] as FP16 (2 bytes/weight).
// A is activation [M, K] as FP16 (2 bytes/act).
// Accumulates natively in FP32 with 2 FP16 products per instruction via grim_fdot2_f32_f16, outputs FP16.
extern "C" __global__ void grim_dot2_f16_gemv(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    unsigned short* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_pairs = K / 2;
    const unsigned* a_row = (const unsigned*)(A + (long long)row * K);

    const unsigned* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? (const unsigned*)(B + (long long)(col_base + j) * K)
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = lane; p < n_pairs; p += 32) {
        unsigned a2 = a_row[p];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            unsigned b2 = b_col[j][p];
            facc[j] = grim_fdot2_f32_f16(a2, b2, facc[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = grim_float_to_f16_rn(facc[j]);
        }
    }
}

// ──────────────────────────────────────────────────────────────────── grim_f16_mm_tile
// 2D CTA-tiled MM / GEMV for FP16 using 256 threads (8 waves) + 128-bit vector loads (uint4 = 8 x f16)
// + hardware v_dot2_f32_f16 instructions.
extern "C" __global__ void __launch_bounds__(256) grim_f16_mm_tile(
    const unsigned short* __restrict__ act,    // [M, K]
    const unsigned short* __restrict__ weight, // [N, K]
    unsigned short* __restrict__ out,          // [M, N]
    int M, int N, int K)
{
    const int cta_col_base = blockIdx.x * 64;
    const int row          = blockIdx.y;
    if (row >= M || cta_col_base >= N) return;

    const int wave_id = threadIdx.x / 32; // 0..7
    const int lane    = threadIdx.x % 32; // 0..31

    const int wave_col_base = cta_col_base + wave_id * 8;
    if (wave_col_base >= N) return;

    const int active_cols = (wave_col_base + 8 <= N) ? 8 : (N - wave_col_base);
    const unsigned* a_row = (const unsigned*)(act + (long long)row * K);
    const uint4* a_vec = reinterpret_cast<const uint4*>(a_row);
    const int K_vec8 = K / 8; // each uint4 has 4 unsigned = 8 FP16s

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint4* w_vec[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols) {
            w_vec[j] = reinterpret_cast<const uint4*>(weight + (long long)(wave_col_base + j) * K);
        } else {
            w_vec[j] = nullptr;
        }
    }

    for (int k_idx = lane; k_idx < K_vec8; k_idx += 32) {
        uint4 a4 = a_vec[k_idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= active_cols) break;
            uint4 w4 = w_vec[j][k_idx];
            acc[j] = grim_fdot2_f32_f16(a4.x, w4.x, acc[j]);
            acc[j] = grim_fdot2_f32_f16(a4.y, w4.y, acc[j]);
            acc[j] = grim_fdot2_f32_f16(a4.z, w4.z, acc[j]);
            acc[j] = grim_fdot2_f32_f16(a4.w, w4.w, acc[j]);
        }
    }

    // Intra-wave shuffle reduction
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[j] += __shfl_xor(acc[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; ++j) {
            out[(long long)row * N + wave_col_base + j] = grim_float_to_f16_rn(acc[j]);
        }
    }
}

// ──────────────────────────────────────────────────────────────────── grim_f16_mm_tile_prefetch (Variant 3)
// Double-buffered / software-pipelined vector loads to overlap memory latency with compute.
extern "C" __global__ void __launch_bounds__(256) grim_f16_mm_tile_prefetch(
    const unsigned short* __restrict__ act,    // [M, K]
    const unsigned short* __restrict__ weight, // [N, K]
    unsigned short* __restrict__ out,          // [M, N]
    int M, int N, int K)
{
    const int cta_col_base = blockIdx.x * 64;
    const int row          = blockIdx.y;
    if (row >= M || cta_col_base >= N) return;

    const int wave_id = threadIdx.x / 32; // 0..7
    const int lane    = threadIdx.x % 32; // 0..31

    const int wave_col_base = cta_col_base + wave_id * 8;
    if (wave_col_base >= N) return;

    const int active_cols = (wave_col_base + 8 <= N) ? 8 : (N - wave_col_base);
    const unsigned* a_row = (const unsigned*)(act + (long long)row * K);
    const uint4* a_vec = reinterpret_cast<const uint4*>(a_row);
    const int K_vec8 = K / 8;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint4* w_vec[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols) {
            w_vec[j] = reinterpret_cast<const uint4*>(weight + (long long)(wave_col_base + j) * K);
        } else {
            w_vec[j] = nullptr;
        }
    }

    int k_idx = lane;
    uint4 cur_a4 = (k_idx < K_vec8) ? a_vec[k_idx] : make_uint4(0,0,0,0);
    uint4 cur_w4[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols && k_idx < K_vec8) {
            cur_w4[j] = w_vec[j][k_idx];
        }
    }

    while (k_idx < K_vec8) {
        int next_k = k_idx + 32;
        uint4 next_a4 = (next_k < K_vec8) ? a_vec[next_k] : make_uint4(0,0,0,0);
        uint4 next_w4[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < active_cols && next_k < K_vec8) {
                next_w4[j] = w_vec[j][next_k];
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= active_cols) break;
            acc[j] = grim_fdot2_f32_f16(cur_a4.x, cur_w4[j].x, acc[j]);
            acc[j] = grim_fdot2_f32_f16(cur_a4.y, cur_w4[j].y, acc[j]);
            acc[j] = grim_fdot2_f32_f16(cur_a4.z, cur_w4[j].z, acc[j]);
            acc[j] = grim_fdot2_f32_f16(cur_a4.w, cur_w4[j].w, acc[j]);
        }

        cur_a4 = next_a4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            cur_w4[j] = next_w4[j];
        }
        k_idx = next_k;
    }

    // Intra-wave shuffle reduction
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[j] += __shfl_xor(acc[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; ++j) {
            out[(long long)row * N + wave_col_base + j] = grim_float_to_f16_rn(acc[j]);
        }
    }
}

// ──────────────────────────────────────────────────────────────────── grim_f16_mm_tile_2row (Variant 1)
// Multi-row weight reuse for M=2 (or even batch pairs).
// Each CTA processes 2 rows simultaneously, streaming weights ONCE from HBM and computing acc0 and acc1.
extern "C" __global__ void __launch_bounds__(256) grim_f16_mm_tile_2row(
    const unsigned short* __restrict__ act,    // [M, K]
    const unsigned short* __restrict__ weight, // [N, K]
    unsigned short* __restrict__ out,          // [M, N]
    int M, int N, int K)
{
    const int cta_col_base = blockIdx.x * 64;
    const int row0         = blockIdx.y * 2;
    const int row1         = row0 + 1;
    if (row0 >= M || cta_col_base >= N) return;
    const bool has_row1 = (row1 < M);

    const int wave_id = threadIdx.x / 32; // 0..7
    const int lane    = threadIdx.x % 32; // 0..31

    const int wave_col_base = cta_col_base + wave_id * 8;
    if (wave_col_base >= N) return;

    const int active_cols = (wave_col_base + 8 <= N) ? 8 : (N - wave_col_base);
    const uint4* a0_vec = reinterpret_cast<const uint4*>((const unsigned*)(act + (long long)row0 * K));
    const uint4* a1_vec = has_row1 ? reinterpret_cast<const uint4*>((const unsigned*)(act + (long long)row1 * K)) : nullptr;
    const int K_vec8 = K / 8;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint4* w_vec[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols) {
            w_vec[j] = reinterpret_cast<const uint4*>(weight + (long long)(wave_col_base + j) * K);
        } else {
            w_vec[j] = nullptr;
        }
    }

    for (int k_idx = lane; k_idx < K_vec8; k_idx += 32) {
        uint4 a0_4 = a0_vec[k_idx];
        uint4 a1_4 = has_row1 ? a1_vec[k_idx] : make_uint4(0,0,0,0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= active_cols) break;
            uint4 w4 = w_vec[j][k_idx];
            acc0[j] = grim_fdot2_f32_f16(a0_4.x, w4.x, acc0[j]);
            acc0[j] = grim_fdot2_f32_f16(a0_4.y, w4.y, acc0[j]);
            acc0[j] = grim_fdot2_f32_f16(a0_4.z, w4.z, acc0[j]);
            acc0[j] = grim_fdot2_f32_f16(a0_4.w, w4.w, acc0[j]);

            if (has_row1) {
                acc1[j] = grim_fdot2_f32_f16(a1_4.x, w4.x, acc1[j]);
                acc1[j] = grim_fdot2_f32_f16(a1_4.y, w4.y, acc1[j]);
                acc1[j] = grim_fdot2_f32_f16(a1_4.z, w4.z, acc1[j]);
                acc1[j] = grim_fdot2_f32_f16(a1_4.w, w4.w, acc1[j]);
            }
        }
    }

    // Intra-wave shuffle reduction
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0[j] += __shfl_xor(acc0[j], off);
            if (has_row1) {
                acc1[j] += __shfl_xor(acc1[j], off);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; ++j) {
            out[(long long)row0 * N + wave_col_base + j] = grim_float_to_f16_rn(acc0[j]);
            if (has_row1) {
                out[(long long)row1 * N + wave_col_base + j] = grim_float_to_f16_rn(acc1[j]);
            }
        }
    }
}

// ──────────────────────────────────────────────────────────────────── grim_f16_mm_tile_2row_prefetch (Variant 1 + 3)
// Combined 2-row weight reuse + software-pipelined double buffering.
extern "C" __global__ void __launch_bounds__(256) grim_f16_mm_tile_2row_prefetch(
    const unsigned short* __restrict__ act,    // [M, K]
    const unsigned short* __restrict__ weight, // [N, K]
    unsigned short* __restrict__ out,          // [M, N]
    int M, int N, int K)
{
    const int cta_col_base = blockIdx.x * 64;
    const int row0         = blockIdx.y * 2;
    const int row1         = row0 + 1;
    if (row0 >= M || cta_col_base >= N) return;
    const bool has_row1 = (row1 < M);

    const int wave_id = threadIdx.x / 32; // 0..7
    const int lane    = threadIdx.x % 32; // 0..31

    const int wave_col_base = cta_col_base + wave_id * 8;
    if (wave_col_base >= N) return;

    const int active_cols = (wave_col_base + 8 <= N) ? 8 : (N - wave_col_base);
    const uint4* a0_vec = reinterpret_cast<const uint4*>((const unsigned*)(act + (long long)row0 * K));
    const uint4* a1_vec = has_row1 ? reinterpret_cast<const uint4*>((const unsigned*)(act + (long long)row1 * K)) : nullptr;
    const int K_vec8 = K / 8;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint4* w_vec[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols) {
            w_vec[j] = reinterpret_cast<const uint4*>(weight + (long long)(wave_col_base + j) * K);
        } else {
            w_vec[j] = nullptr;
        }
    }

    int k_idx = lane;
    uint4 cur_a0 = (k_idx < K_vec8) ? a0_vec[k_idx] : make_uint4(0,0,0,0);
    uint4 cur_a1 = (has_row1 && k_idx < K_vec8) ? a1_vec[k_idx] : make_uint4(0,0,0,0);
    uint4 cur_w4[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < active_cols && k_idx < K_vec8) {
            cur_w4[j] = w_vec[j][k_idx];
        }
    }

    while (k_idx < K_vec8) {
        int next_k = k_idx + 32;
        uint4 next_a0 = (next_k < K_vec8) ? a0_vec[next_k] : make_uint4(0,0,0,0);
        uint4 next_a1 = (has_row1 && next_k < K_vec8) ? a1_vec[next_k] : make_uint4(0,0,0,0);
        uint4 next_w4[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < active_cols && next_k < K_vec8) {
                next_w4[j] = w_vec[j][next_k];
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= active_cols) break;
            uint4 w4 = cur_w4[j];
            acc0[j] = grim_fdot2_f32_f16(cur_a0.x, w4.x, acc0[j]);
            acc0[j] = grim_fdot2_f32_f16(cur_a0.y, w4.y, acc0[j]);
            acc0[j] = grim_fdot2_f32_f16(cur_a0.z, w4.z, acc0[j]);
            acc0[j] = grim_fdot2_f32_f16(cur_a0.w, w4.w, acc0[j]);

            if (has_row1) {
                acc1[j] = grim_fdot2_f32_f16(cur_a1.x, w4.x, acc1[j]);
                acc1[j] = grim_fdot2_f32_f16(cur_a1.y, w4.y, acc1[j]);
                acc1[j] = grim_fdot2_f32_f16(cur_a1.z, w4.z, acc1[j]);
                acc1[j] = grim_fdot2_f32_f16(cur_a1.w, w4.w, acc1[j]);
            }
        }

        cur_a0 = next_a0;
        cur_a1 = next_a1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            cur_w4[j] = next_w4[j];
        }
        k_idx = next_k;
    }

    // Intra-wave shuffle reduction
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0[j] += __shfl_xor(acc0[j], off);
            if (has_row1) {
                acc1[j] += __shfl_xor(acc1[j], off);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; ++j) {
            out[(long long)row0 * N + wave_col_base + j] = grim_float_to_f16_rn(acc0[j]);
            if (has_row1) {
                out[(long long)row1 * N + wave_col_base + j] = grim_float_to_f16_rn(acc1[j]);
            }
        }
    }
}

// ─── Phase 4.5d: BF16 × BF16 dot2 GEMV (V_DOT2_F32_BF16, dot12-insts) ─────
// B is row-major/transposed natural weights [N, K] as BF16 (2 bytes/weight).
// A is activation [M, K] as BF16 (2 bytes/act).
// Accumulates natively in FP32 with 2 BF16 products per instruction, outputs BF16.
extern "C" __global__ void grim_dot2_bf16_gemv(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    unsigned short* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_pairs = K / 2;
    const unsigned* a_row = (const unsigned*)(A + (long long)row * K);

    const unsigned* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? (const unsigned*)(B + (long long)(col_base + j) * K)
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = lane; p < n_pairs; p += 32) {
        unsigned a2 = a_row[p];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            unsigned b2 = b_col[j][p];
            facc[j] = grim_fdot2_f32_bf16(a2, b2, facc[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = grim_float_to_bf16_rn(facc[j]);
        }
    }
}

// Step 2.2 (#1 + #2): BF16 × BF16 dot2 GEMV v2 with 4-column load batching +
// 4x K-step unrolling (16 weight dwords = 32 BF16 weights in flight per wave
// step before `grim_fdot2_f32_bf16`). Bit-identical to `grim_dot2_bf16_gemv`.
extern "C" __global__ void __launch_bounds__(32) grim_dot2_bf16_gemv_v2(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    unsigned short* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_pairs = K / 2;
    const unsigned* a_row = (const unsigned*)(A + (long long)row * K);
    const unsigned* b0 = (const unsigned*)(B + (long long)col_base * K);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    // v5-style predicated single loop (see grim_fp32_gemv_v2): the fast loop
    // + scalar tail collapse into one 4-wide step. Same 32-dword-in-flight
    // batching and per-lane ascending order; out-of-range loads read 0u, and
    // `fdot2(.., 0u, 0u, facc) = facc + 0.0f` is an exact identity, so the
    // output stays bit-identical to `grim_dot2_bf16_gemv`.
    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 128) {
        const int p1 = p + 32;
        const int p2 = p + 64;
        const int p3 = p + 96;
        const unsigned a_v[4] = {
            a_row[p],
            (p1 < n_pairs) ? a_row[p1] : 0u,
            (p2 < n_pairs) ? a_row[p2] : 0u,
            (p3 < n_pairs) ? a_row[p3] : 0u,
        };

        unsigned b_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned* bj = b0 + (long long)j * n_pairs;
                b_v[j][0] = bj[p];
                b_v[j][1] = (p1 < n_pairs) ? bj[p1] : 0u;
                b_v[j][2] = (p2 < n_pairs) ? bj[p2] : 0u;
                b_v[j][3] = (p3 < n_pairs) ? bj[p3] : 0u;
            } else {
                b_v[j][0] = 0u;
                b_v[j][1] = 0u;
                b_v[j][2] = 0u;
                b_v[j][3] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            facc[j] = grim_fdot2_f32_bf16(a_v[0], b_v[j][0], facc[j]);
            facc[j] = grim_fdot2_f32_bf16(a_v[1], b_v[j][1], facc[j]);
            facc[j] = grim_fdot2_f32_bf16(a_v[2], b_v[j][2], facc[j]);
            facc[j] = grim_fdot2_f32_bf16(a_v[3], b_v[j][3], facc[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = grim_float_to_bf16_rn(facc[j]);
        }
    }
}

extern "C" __global__ void grim_dot2_q80_gemv(
    const unsigned short* __restrict__ act_f16,
    const unsigned char*  __restrict__ B_q80,
    float* __restrict__ C,
    int N, int K)
{
    const int col  = blockIdx.x;
    const int lane = threadIdx.x;
    if (col >= N) return;
    const int blocks_per_row = K / 32;
    const int row_bytes = blocks_per_row * 34;
    const unsigned char* row_ptr = B_q80 + (long long)col * row_bytes;
    const unsigned* act2 = (const unsigned*)act_f16;
    float facc = 0.0f;
    for (int blk = lane; blk < blocks_per_row; blk += 32) {
        float d = fp16_to_float_device(((const unsigned short*)(row_ptr + blk * 34))[0]);
        const unsigned char* cp = row_ptr + blk * 34 + 2;
        float bacc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j += 4) {
            unsigned b4 = (unsigned)cp[j] | ((unsigned)cp[j+1] << 8)
                        | ((unsigned)cp[j+2] << 16) | ((unsigned)cp[j+3] << 24);
            float c0 = (float)(int)(signed char)(b4 & 0xFF);
            float c1 = (float)(int)(signed char)((b4 >>  8) & 0xFF);
            float c2 = (float)(int)(signed char)((b4 >> 16) & 0xFF);
            float c3 = (float)(int)(signed char)((b4 >> 24) & 0xFF);
            unsigned a01 = act2[(blk * 32 + j) >> 1];
            unsigned w01 = grim_pk_f16(c0, c1);
            bacc = grim_fdot2_f32_f16(a01, w01, bacc);
            unsigned a23 = act2[(blk * 32 + j + 2) >> 1];
            unsigned w23 = grim_pk_f16(c2, c3);
            bacc = grim_fdot2_f32_f16(a23, w23, bacc);
        }
        facc += bacc * d;
    }
    for (int off = 16; off > 0; off >>= 1)
        facc += __shfl_xor(facc, off);
    if (lane == 0)
        C[col] = facc;
}

#define GRIM_Q4K_SUPERBLOCK_SIZE 256
#define GRIM_Q4K_BYTES           144

// ─── Phase 4.5c: FP8 E4M3 × FP8 E4M3 dot4 GEMV (dot11-insts, RDNA4) ───────
// B is column-major E4M3 [N, K] (one byte per weight); A is f32 [M, K] and is
// quantized to E4M3 in registers (RNE) before packing. Four products per
// V_DOT4_F32_FP8_FP8 with f32 accumulation.

__device__ __forceinline__ float grim_fdot4_fp8(float c, int a, int b) {
// Builtin name is `dot4_*`, NOT `fdot4_*` — there is no `fdot4` builtin in any
// ROCm clang. The old spelling made __has_builtin false, so this helper silently
// ran the #else scalar branch on gfx1201 (which has the native instruction) and
// paid a powf() per E4M3 element for four products.
//
// ARGUMENT ORDER is (packed_a, packed_b, f32_addend) -> f32, i.e. the two packed
// FP8 operands come FIRST and the accumulator LAST. BuiltinsAMDGPU.def records
// this as "fUiUif", which reads like (f, u, u) but lists the RETURN type first:
// the real params are (u, i, u, i, f) = a, a_neg, b, b_neg, acc. Passing
// (c, a, b) compiles cleanly, emits a correct-looking
// `v_dot4_f32_fp8_fp8 v, 0, b, c` with `a` constant-folded to literal 0, and
// silently discards every A contribution — parity diverges by ~1e10. Verified
// numerically on gfx1201 before and after.
//
// Guarded by builtin_name_oracle_tests (names) and
// tests/jit_instruction_emit.rs (emission) plus dot_gemv_parity (numerics).
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_dot4_f32_fp8_fp8)
    return __builtin_amdgcn_dot4_f32_fp8_fp8((unsigned int)a, (unsigned int)b, c);
#else
    // Portable fallback for gfx10/gfx11, which lack dot11-insts. Unpack 4 E4M3
    // codes per operand and fma in f32. Correct but far slower than the
    // instruction it stands in for — do not "optimise" this into being the
    // gfx12 path.
    float acc = c;
    for (int e = 0; e < 4; ++e) {
        float av = fp8_e4m3_to_float_hip((unsigned char)((a >> (8 * e)) & 0xFF));
        float bv = fp8_e4m3_to_float_hip((unsigned char)((b >> (8 * e)) & 0xFF));
        acc = fmaf(av, bv, acc);
    }
    return acc;
#endif
}

// f32 -> E4M3 (RNE). Mirrored in Rust by the GPU parity test.
__device__ __forceinline__ unsigned char grim_f32_to_fp8_e4m3(float f) {
    if (__builtin_isnan(f)) return 0x7F;
    unsigned sign = __builtin_signbit(f) ? 0x80u : 0x00u;
    float a = __builtin_fabsf(f);
    // E4M3 has no infinities: exp=15,mant=7 (0x7F) is NaN and the largest
    // finite value is exp=15,mant=6 (0x7E) = 1.75*2^8 = 448. Saturate at 448.
    //
    // This guard used to be 480.0, which is off by exactly one mantissa step.
    // Any f32 in [448,480) has exponent field E=15, so its 3-bit mantissa q
    // runs 0..7 -- and q==7 lands on 0x7F, the NaN slot. f32 in [464.01,480)
    // therefore encoded to NaN, which then propagated through the f32 dot as
    // NaN rather than as a saturated value. 448 is the correct threshold: the
    // first f32 that would carry q past 6 is 464, well inside it.
    if (__builtin_isinf(a) || a >= 448.0f) return (unsigned char)(sign | 0x7E); // saturate to 448
    unsigned bits;
    __builtin_memcpy(&bits, &a, 4);
    unsigned m = bits & 0x7FFFFFu;
    int e = (int)((bits >> 23) & 0xFFu);
    if (e == 0) return (unsigned char)sign; // f32 subnormals are below E4M3 min
    int E = e - 120; // E4M3 exponent (bias 7), 1.m23 * 2^(e-127) = 1.m3 * 2^(E-7)
    if (E >= 1) {
        // Normal: round 23-bit fraction to 3 bits, RNE.
        unsigned q = m >> 20;
        unsigned r = m & 0xFFFFFu;
        if (r > 0x80000u || (r == 0x80000u && (q & 1u))) q++;
        if (q == 8u) { q = 0; E++; }
        if (E > 15) return (unsigned char)(sign | 0x7E); // overflow -> 448
        return (unsigned char)(sign | ((unsigned)E << 3) | q);
    }
    // Subnormal: value * 512 = 1.m23 * 2^(E+2); round to 3-bit integer code.
    int sh = 21 - E;
    unsigned mant = 0x800000u | m;
    unsigned q = mant >> sh;
    unsigned r = mant & ((1u << sh) - 1u);
    unsigned half = 1u << (sh - 1);
    if (r > half || (r == half && (q & 1u))) q++;
    if (q == 0) return (unsigned char)sign;
    return (unsigned char)(sign | q);
}

__device__ __forceinline__ int grim_pack4_fp8(
    const float* __restrict__ src) {
    unsigned b0 = grim_f32_to_fp8_e4m3(src[0]);
    unsigned b1 = grim_f32_to_fp8_e4m3(src[1]);
    unsigned b2 = grim_f32_to_fp8_e4m3(src[2]);
    unsigned b3 = grim_f32_to_fp8_e4m3(src[3]);
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}


extern "C" __global__ void grim_dot4_fp8_gemv(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_chunks = K / 32;
    const float* a_row = A + (long long)row * K;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_fp8 + (long long)(col_base + j) * K
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Each lane processes one 32-element chunk per stride (same tiling as the
    // Q8_0 dot4 GEMV): 8 fp8 dot4s per chunk.
    for (int chunk = lane; chunk < n_chunks; chunk += 32) {
        const float* a_chunk = a_row + (long long)chunk * 32;

        // WS-C1: pack the 32 activations ONCE per chunk. This used to sit inside
        // the `j` loop below, so the f32->E4M3 ladder ran 4x per group of four —
        // sixteen conversions per chunk to produce four identical words. The
        // words depend only on `chunk`, never on `j`. Costs 8 VGPRs.
        int a4_words[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            a4_words[e] = grim_pack4_fp8(a_chunk + e * 4);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_chunk = b_col[j] + (long long)chunk * 32;
            float acc = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int b4;
                __builtin_memcpy(&b4, b_chunk + e * 4, 4);
                acc = grim_fdot4_fp8(acc, a4_words[e], b4);
            }
            facc[j] += acc;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// Step 2.2 (#1 + #2): FP8 E4M3 × FP8 E4M3 dot4 GEMV v2:
//   (#1) 4-column load batching before `grim_fdot4_fp8`.
//   (#2) De-duplicated 16 B `uint4` loads across even/odd lanes (`half = lane & 1`
//        loads `b_chunk + half * 16` and exchanges with `lane ^ 1`), cutting B
//        vector loads per lane in half (32 B/col -> 16 B/col) while remaining
//        100% bit-identical to `grim_dot4_fp8_gemv`.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_fp8_gemv_v2(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_chunks = K / 32;
    const float* a_row = A + (long long)row * K;
    const unsigned char* b0 = B_fp8 + (long long)col_base * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int chunk = lane; chunk < n_chunks; chunk += 32) {
        // v8 B-first load ordering: issue all 4 columns' 32 B chunk loads as
        // two 128-bit `uint4` vectors BEFORE touching A and running software
        // `grim_pack4_fp8`, so B DRAM reads are in flight while VALU packs A.
        uint4 b0_v[4], b1_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const uint4* b4p = (const uint4*)(b0 + (long long)j * K + (long long)chunk * 32);
                b0_v[j] = b4p[0];
                b1_v[j] = b4p[1];
            } else {
                b0_v[j] = make_uint4(0u, 0u, 0u, 0u);
                b1_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const float* a_chunk = a_row + (long long)chunk * 32;
        int a4_words[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            a4_words[e] = grim_pack4_fp8(a_chunk + e * 4);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const int bw[8] = {
                (int)b0_v[j].x, (int)b0_v[j].y, (int)b0_v[j].z, (int)b0_v[j].w,
                (int)b1_v[j].x, (int)b1_v[j].y, (int)b1_v[j].z, (int)b1_v[j].w
            };
            float acc = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc = grim_fdot4_fp8(acc, a4_words[e], bw[e]);
            }
            facc[j] += acc;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// v9 multi-row hoisted-B Raven FP8 GEMV: one wave loads 4 B columns ONCE per
// 32-element chunk and dots them against R activation rows (`facc[R][4]`),
// amortizing B DRAM reads by R while remaining 100% bit-identical to `v2`.
template <int R>
__device__ __forceinline__ void grim_dot4_fp8_gemv_rows_impl(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * R;

    if (row_base >= M || col_base >= N) return;

    const int n_chunks = K / 32;
    const unsigned char* b0 = B_fp8 + (long long)col_base * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const int active_rows = (row_base + R <= M) ? R : (M - row_base);

    float facc[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            facc[r][j] = 0.0f;
        }
    }

    for (int chunk = lane; chunk < n_chunks; chunk += 32) {
        uint4 b0_v[4], b1_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const uint4* b4p = (const uint4*)(b0 + (long long)j * K + (long long)chunk * 32);
                b0_v[j] = b4p[0];
                b1_v[j] = b4p[1];
            } else {
                b0_v[j] = make_uint4(0u, 0u, 0u, 0u);
                b1_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        int bw[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            bw[j][0] = (int)b0_v[j].x;
            bw[j][1] = (int)b0_v[j].y;
            bw[j][2] = (int)b0_v[j].z;
            bw[j][3] = (int)b0_v[j].w;
            bw[j][4] = (int)b1_v[j].x;
            bw[j][5] = (int)b1_v[j].y;
            bw[j][6] = (int)b1_v[j].z;
            bw[j][7] = (int)b1_v[j].w;
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < active_rows) {
                const float* a_chunk = A + (long long)(row_base + r) * K + (long long)chunk * 32;
                int a4_words[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    a4_words[e] = grim_pack4_fp8(a_chunk + e * 4);
                }

                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc = grim_fdot4_fp8(acc, a4_words[e], bw[j][e]);
                    }
                    facc[r][j] += acc;
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < active_rows) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < active_cols; j++) {
                    C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_fp8_gemv_rows_r2(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_fp8_gemv_rows_impl<2>(A, B_fp8, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_fp8_gemv_rows_r8(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_fp8_gemv_rows_impl<8>(A, B_fp8, C, M, N, K);
}

// v10 Raven FP8 hardware-CVT + LDS cooperative-A kernels:
// Uses RDNA4 native `V_CVT_PK_FP8_F32` (`__builtin_amdgcn_cvt_pk_fp8_f32`) with
// `V_MED3_F32` saturation to `[-448.0f, 448.0f]` (replacing the 50-instruction
// software `grim_f32_to_fp8_e4m3` ladder with 2 hardware instructions per 4 floats),
// plus 4-wave CTA (`__launch_bounds__(128, 2)`) where Wave 0 quantizes each 32-element
// chunk of `A` ONCE into LDS and all 4 waves (16 output columns) reuse it via `v_dot4_f32_fp8_fp8`.
__device__ __forceinline__ int grim_pack4_fp8_hw(const float4 v) {
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
    float x0 = (__builtin_isnan(v.x)) ? v.x : __builtin_amdgcn_fmed3f(v.x, 448.0f, -448.0f);
    float x1 = (__builtin_isnan(v.y)) ? v.y : __builtin_amdgcn_fmed3f(v.y, 448.0f, -448.0f);
    float x2 = (__builtin_isnan(v.z)) ? v.z : __builtin_amdgcn_fmed3f(v.z, 448.0f, -448.0f);
    float x3 = (__builtin_isnan(v.w)) ? v.w : __builtin_amdgcn_fmed3f(v.w, 448.0f, -448.0f);
    int w = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0, false);
    w = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, w, true);
    return w;
#else
    float tmp[4] = { v.x, v.y, v.z, v.w };
    return grim_pack4_fp8(tmp);
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_fp8_gemv_v10(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row      = blockIdx.y;

    if (row >= M) return;

    const int n_chunks = K / 32;
    const float4* a_row4 = (const float4*)(A + (long long)row * K);
    const unsigned char* b0 = B_fp8 + (long long)col_base * K;
    const int active_cols = (col_base >= N) ? 0 : ((col_base + 4 <= N) ? 4 : (N - col_base));

    __shared__ uint4 s_a4[32][2];

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int chunk_base = 0; chunk_base < n_chunks; chunk_base += 32) {
        const int chunk = chunk_base + lane;
        uint4 b0_v[4], b1_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols && chunk < n_chunks) {
                const uint4* b4p = (const uint4*)(b0 + (long long)j * K + (long long)chunk * 32);
                b0_v[j] = b4p[0];
                b1_v[j] = b4p[1];
            } else {
                b0_v[j] = make_uint4(0u, 0u, 0u, 0u);
                b1_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // All 4 waves cooperatively quantize the 32-chunk tile of A (8 chunks per wave):
        const int c_coop = chunk_base + wave * 8 + (lane >> 2);
        const int sub4   = lane & 3; // 0..3 -> 2 float4s per sub-lane
        if (c_coop < n_chunks) {
            const float4* ap = a_row4 + (long long)c_coop * 8 + sub4 * 2;
            const int w0 = grim_pack4_fp8_hw(ap[0]);
            const int w1 = grim_pack4_fp8_hw(ap[1]);
            reinterpret_cast<int2*>(&s_a4[wave * 8 + (lane >> 2)][0])[sub4] = make_int2(w0, w1);
        }
        __syncthreads();

        if (chunk < n_chunks && active_cols > 0) {
            const uint4 av0 = s_a4[lane][0];
            const uint4 av1 = s_a4[lane][1];
            const int a4_words[8] = {
                (int)av0.x, (int)av0.y, (int)av0.z, (int)av0.w,
                (int)av1.x, (int)av1.y, (int)av1.z, (int)av1.w
            };

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const int bw[8] = {
                    (int)b0_v[j].x, (int)b0_v[j].y, (int)b0_v[j].z, (int)b0_v[j].w,
                    (int)b1_v[j].x, (int)b1_v[j].y, (int)b1_v[j].z, (int)b1_v[j].w
                };
                float acc = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc = grim_fdot4_fp8(acc, a4_words[e], bw[e]);
                }
                facc[j] += acc;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


template <int R>
__device__ __forceinline__ void grim_dot4_fp8_gemv_rows_v10_impl(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * R;

    if (row_base >= M) return;

    const int n_chunks = K / 32;
    const unsigned char* b0 = B_fp8 + (long long)col_base * K;
    const int active_cols = (col_base >= N) ? 0 : ((col_base + 4 <= N) ? 4 : (N - col_base));
    const int active_rows = (row_base + R <= M) ? R : (M - row_base);

    // Cooperative LDS tile for quantized A: R rows x 32 chunks x 32 bytes (2x uint4)
    __shared__ uint4 s_a4[R][32][2];

    float facc[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            facc[r][j] = 0.0f;
        }
    }

    for (int chunk_base = 0; chunk_base < n_chunks; chunk_base += 32) {
        const int chunk = chunk_base + lane;
        uint4 b0_v[4], b1_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols && chunk < n_chunks) {
                const uint4* b4p = (const uint4*)(b0 + (long long)j * K + (long long)chunk * 32);
                b0_v[j] = b4p[0];
                b1_v[j] = b4p[1];
            } else {
                b0_v[j] = make_uint4(0u, 0u, 0u, 0u);
                b1_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // All 4 waves cooperatively quantize A[0..R][chunk_base..chunk_base+32] using hardware CVT:
        for (int r = wave; r < active_rows; r += 4) {
            if (chunk < n_chunks) {
                const float4* a_chunk4 = (const float4*)(A + (long long)(row_base + r) * K + (long long)chunk * 32);
                uint4 av0, av1;
                av0.x = (unsigned int)grim_pack4_fp8_hw(a_chunk4[0]);
                av0.y = (unsigned int)grim_pack4_fp8_hw(a_chunk4[1]);
                av0.z = (unsigned int)grim_pack4_fp8_hw(a_chunk4[2]);
                av0.w = (unsigned int)grim_pack4_fp8_hw(a_chunk4[3]);
                av1.x = (unsigned int)grim_pack4_fp8_hw(a_chunk4[4]);
                av1.y = (unsigned int)grim_pack4_fp8_hw(a_chunk4[5]);
                av1.z = (unsigned int)grim_pack4_fp8_hw(a_chunk4[6]);
                av1.w = (unsigned int)grim_pack4_fp8_hw(a_chunk4[7]);
                s_a4[r][lane][0] = av0;
                s_a4[r][lane][1] = av1;
            }
        }
        __syncthreads();

        if (chunk < n_chunks && active_cols > 0) {
            int bw[4][8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                bw[j][0] = (int)b0_v[j].x;
                bw[j][1] = (int)b0_v[j].y;
                bw[j][2] = (int)b0_v[j].z;
                bw[j][3] = (int)b0_v[j].w;
                bw[j][4] = (int)b1_v[j].x;
                bw[j][5] = (int)b1_v[j].y;
                bw[j][6] = (int)b1_v[j].z;
                bw[j][7] = (int)b1_v[j].w;
            }

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < active_rows) {
                    const uint4 av0 = s_a4[r][lane][0];
                    const uint4 av1 = s_a4[r][lane][1];
                    const int a4_words[8] = {
                        (int)av0.x, (int)av0.y, (int)av0.z, (int)av0.w,
                        (int)av1.x, (int)av1.y, (int)av1.z, (int)av1.w
                    };
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if (j >= active_cols) break;
                        float acc = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc = grim_fdot4_fp8(acc, a4_words[e], bw[j][e]);
                        }
                        facc[r][j] += acc;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < active_rows) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < active_cols; j++) {
                    C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_fp8_gemv_rows_r8_v10(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_fp8_gemv_rows_v10_impl<8>(A, B_fp8, C, M, N, K);
}

// ──────────────────────────────────────────────────────────────────── grim_dot4_fp8_gemv_rows_r2_v10
// 2-row weight reuse for dual-token decode (M=2)
extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_fp8_gemv_rows_r2_v10(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_fp8,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_fp8_gemv_rows_v10_impl<2>(A, B_fp8, C, M, N, K);
}

// ──────────────────────────────────────────────────────────────────── grim_dot4_fp8_gate_up_silu_v10
// Concurrent streaming of W_gate and W_up FP8 weights with in-register SwiGLU:
// out = silu(gate) * up
extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_fp8_gate_up_silu_v10(
    const float* __restrict__ A,
    const unsigned char* __restrict__ W_gate_fp8,
    const unsigned char* __restrict__ W_up_fp8,
    float* __restrict__ Out,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row      = blockIdx.y;

    if (row >= M) return;

    const int n_chunks = K / 32;
    const float4* a_row4 = (const float4*)(A + (long long)row * K);
    const unsigned char* g0 = W_gate_fp8 + (long long)col_base * K;
    const unsigned char* u0 = W_up_fp8 + (long long)col_base * K;
    const int active_cols = (col_base >= N) ? 0 : ((col_base + 4 <= N) ? 4 : (N - col_base));

    __shared__ uint4 s_a4[32][2];

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int chunk_base = 0; chunk_base < n_chunks; chunk_base += 32) {
        const int chunk = chunk_base + lane;
        uint4 g0_v[4], g1_v[4];
        uint4 u0_v[4], u1_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols && chunk < n_chunks) {
                const uint4* g4p = (const uint4*)(g0 + (long long)j * K + (long long)chunk * 32);
                g0_v[j] = g4p[0];
                g1_v[j] = g4p[1];

                const uint4* u4p = (const uint4*)(u0 + (long long)j * K + (long long)chunk * 32);
                u0_v[j] = u4p[0];
                u1_v[j] = u4p[1];
            } else {
                g0_v[j] = make_uint4(0u, 0u, 0u, 0u);
                g1_v[j] = make_uint4(0u, 0u, 0u, 0u);
                u0_v[j] = make_uint4(0u, 0u, 0u, 0u);
                u1_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Quantize A cooperatively
        const int c_coop = chunk_base + wave * 8 + (lane >> 2);
        const int sub4   = lane & 3;
        if (c_coop < n_chunks) {
            const float4* ap = a_row4 + (long long)c_coop * 8 + sub4 * 2;
            const int w0 = grim_pack4_fp8_hw(ap[0]);
            const int w1 = grim_pack4_fp8_hw(ap[1]);
            reinterpret_cast<int2*>(&s_a4[wave * 8 + (lane >> 2)][0])[sub4] = make_int2(w0, w1);
        }
        __syncthreads();

        if (chunk < n_chunks && active_cols > 0) {
            const uint4 av0 = s_a4[lane][0];
            const uint4 av1 = s_a4[lane][1];
            const int a4_words[8] = {
                (int)av0.x, (int)av0.y, (int)av0.z, (int)av0.w,
                (int)av1.x, (int)av1.y, (int)av1.z, (int)av1.w
            };

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const int gw[8] = {
                    (int)g0_v[j].x, (int)g0_v[j].y, (int)g0_v[j].z, (int)g0_v[j].w,
                    (int)g1_v[j].x, (int)g1_v[j].y, (int)g1_v[j].z, (int)g1_v[j].w
                };
                const int uw[8] = {
                    (int)u0_v[j].x, (int)u0_v[j].y, (int)u0_v[j].z, (int)u0_v[j].w,
                    (int)u1_v[j].x, (int)u1_v[j].y, (int)u1_v[j].z, (int)u1_v[j].w
                };
                float cur_g = 0.0f;
                float cur_u = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    cur_g = grim_fdot4_fp8(cur_g, a4_words[e], gw[e]);
                    cur_u = grim_fdot4_fp8(cur_u, a4_words[e], uw[e]);
                }
                g_acc[j] += cur_g;
                u_acc[j] += cur_u;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g_acc[j] += __shfl_xor(g_acc[j], off);
            u_acc[j] += __shfl_xor(u_acc[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            float g = g_acc[j];
            float u = u_acc[j];
            float silu_g = g / (1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f));
            Out[(long long)row * N + col_base + j] = silu_g * u;
        }
    }
}


// ─── Phase 4.5f: Q2_K dot4 GEMV (two-dot decomposition) ───────────────────
// llama.cpp Q2_K layout (matches grim_quant::dequant_q2k, ggml-quants.c:959):
// 84 bytes per 256 weights: 16 scale bytes (4-bit sc + 4-bit m per 16-elem
// sub-block), 64 code bytes INTERLEAVED — byte qs[j/4 + l] holds one 2-bit
// code for each of the four 32-weight runs (fields 0/2/4/6 = runs j=0..3),
// f16 d @80, f16 dmin @82. value = d*sc*q - dmin*m. Two-dot:
// dot = d*sc*Σ(a_i*q_i) - dmin*m*Σa_i. Activations are Q8_1.
// (Was a sequential 4-bytes-per-sub-block layout that exists in no released
// GGUF; fixed 2026-10-04 alongside the new quant_q2k encoder.)

__device__ __forceinline__ int grim_expand2_q2k(unsigned char b) {
    return (int)((b & 3u) | ((b >> 2 & 3u) << 8) | ((b >> 4 & 3u) << 16)
               | ((b >> 6 & 3u) << 24));
}

// Extract the 2-bit code at field `shift` from 4 consecutive INTERLEAVED
// code bytes into the packed 4-code form grim_sdot4 consumes.
__device__ __forceinline__ int grim_extract4_q2k_ilv(const unsigned char* p, int shift) {
    return (int)(((p[0] >> shift) & 3u) | (((p[1] >> shift) & 3u) << 8)
               | (((p[2] >> shift) & 3u) << 16) | (((p[3] >> shift) & 3u) << 24));
}

extern "C" __global__ void grim_dot4_q2k_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q2k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q2k + (long long)(col_base + j) * n_sb * 84
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = lane; sb < n_sb; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * 84;
            float d    = fp16_to_float_device(((const unsigned short*)b_sb)[40]); // byte 80
            float dmin = fp16_to_float_device(((const unsigned short*)b_sb)[41]); // byte 82

            // 16 sub-blocks of 16 elems = 8 q8_1 blocks' worth, pairwise.
            for (int half_pair = 0; half_pair < 8; half_pair++) {
                const unsigned char* a_blk = a_sb + half_pair * GRIM_Q8_1_BYTES;
                float d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);

                for (int half = 0; half < 2; half++) {
                    const int sub = half_pair * 2 + half;
                    const float sc = (float)(b_sb[sub] & 0x0F);
                    const float mi = (float)(b_sb[sub] >> 4);

                    // Interleaved codes: sub-block `sub` covers weights
                    // n = (sub/8)*128, run j = (sub%8)/2, half-plane
                    // sub%2; code for weight l=i lives at field 2*j of
                    // byte qs[(sub/8)*32 + i + (sub%2)*16].
                    const int nh = sub / 8;
                    const int run = (sub % 8) / 2;
                    const int hplane = sub % 2;
                    const unsigned char* qs_ilv = b_sb + 16 + nh * 32 + hplane * 16;
                    const int shift = 2 * run;
                    int pos = 0;
                    int a_sum = 0;
                    #pragma unroll
                    for (int i = 0; i < 16; i += 4) {
                        int a4;
                        __builtin_memcpy(&a4, a_codes + half * 16 + i, 4);
                        int q4 = grim_extract4_q2k_ilv(qs_ilv + i, shift);
                        pos = grim_sdot4(a4, q4, pos);
                        // The dmin correction needs the sum over THIS half's
                        // 16 codes: each sub-block covers half a q8_1 block,
                        // and the stored f16 sum spans all 32 codes. Using it
                        // double-counted (once per half) and mixed halves.
                        a_sum += a_codes[half * 16 + i];
                        a_sum += a_codes[half * 16 + i + 1];
                        a_sum += a_codes[half * 16 + i + 2];
                        a_sum += a_codes[half * 16 + i + 3];
                    }
                    // Both terms scale the raw codes by d_a: the q8_1 f16
                    // sum_a is in code units, so using it here (besides
                    // spanning 32 codes) left the dmin term unscaled.
                    facc[j] += d * sc * ((float)pos * d_a)
                             - dmin * mi * ((float)a_sum * d_a);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}




// ─── Q2_K dot4 GEMV: word-wide-mask code unpack (res8 P1) ────────────────
//
// The stock Q2_K kernel above fetched the four 2-bit codes of a 4-weight
// group with FOUR SEPARATE 1-BYTE LOADS (grim_extract4_q2k_ilv) and then
// re-assembled them into a 32-bit word with four shifts and three ORs. The
// Q2_K block stores one code per BYTE (84 B / 256 weights, qs[64] at
// offset 16), so the four codes of a group are four CONSECUTIVE bytes and
// one 32-bit load delivers all of them.
//
// The mask is exact: the codes are the 2-bit field at bit `shift` of each
// byte, shift = 2*run in {0,2,4,6}. After `w >> shift`, each byte's low
// 2 bits still come from its own byte (the bits shifted in from the NEXT
// byte land at bit 8-shift >= 2 and are masked off by 0x03030303), so
//
//     (w >> shift) & 0x03030303  ==  the stock per-byte extraction
//
// bit for bit, for every shift in {0,2,4,6}. This is the SAME mask the
// landed group hoist uses for the Q5_K `qh` field.
//
// ALIASING: the dword is 4-byte aligned by construction. The offset of a
// group from the tensor base is col*n_sb*84 + sb*84 + 16 + nh*32 +
// hplane*16 + i, every term a multiple of 4 (84 = 4*21, and i steps by 4),
// and the tensor base is a device allocation (256-byte aligned). The load is
// a __builtin_memcpy of 4 bytes, which is alignment-safe regardless.
//
// The grid mapping (4 output columns per workgroup, 32 lanes per block),
// the accumulation order and the arithmetic are IDENTICAL to the stock
// kernel, so the only difference is how the codes are read. Parity:
// tests/dot4_kquant_grouped_parity.rs (q2k row), byte-identity against the
// retained stock kernel AND against the llama.cpp-faithful dequant_q2k
// dotted with the same q8_1 codes.
extern "C" __global__ void grim_dot4_q2k_q81_gemv_fast(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q2k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q2k + (long long)(col_base + j) * n_sb * 84
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = lane; sb < n_sb; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * 84;
            float d    = fp16_to_float_device(((const unsigned short*)b_sb)[40]); // byte 80
            float dmin = fp16_to_float_device(((const unsigned short*)b_sb)[41]); // byte 82

            for (int half_pair = 0; half_pair < 8; half_pair++) {
                const unsigned char* a_blk = a_sb + half_pair * GRIM_Q8_1_BYTES;
                float d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);

                for (int half = 0; half < 2; half++) {
                    const int sub = half_pair * 2 + half;
                    const float sc = (float)(b_sb[sub] & 0x0F);
                    const float mi = (float)(b_sb[sub] >> 4);

                    const int nh = sub / 8;
                    const int run = (sub % 8) / 2;
                    const int hplane = sub % 2;
                    const unsigned char* qs_ilv = b_sb + 16 + nh * 32 + hplane * 16;
                const int shift = 2 * run;
                int pos = 0;
                int a_sum = 0;
                #pragma unroll
                for (int i = 0; i < 16; i += 4) {
                    int a4;
                    __builtin_memcpy(&a4, a_codes + half * 16 + i, 4);
                    // ONE 32-bit load for the four codes, then one whole-word
                    // mask, instead of four 1-byte loads and four
                    // select/shift/pack steps. Bit-identical by
                    // construction (see the note above the kernel).
                    unsigned int w4;
                    __builtin_memcpy(&w4, qs_ilv + i, 4);
                    int q4 = (int)((w4 >> shift) & 0x03030303u);
                    pos = grim_sdot4(a4, q4, pos);
                    a_sum += a_codes[half * 16 + i];
                    a_sum += a_codes[half * 16 + i + 1];
                    a_sum += a_codes[half * 16 + i + 2];
                    a_sum += a_codes[half * 16 + i + 3];
                }
                facc[j] += d * sc * ((float)pos * d_a)
                         - dmin * mi * ((float)a_sum * d_a);
            }
        }
    }
}

#pragma unroll
for (int j = 0; j < 4; j++) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        facc[j] += __shfl_xor(facc[j], off);
}

if (lane == 0) {
    #pragma unroll
    for (int j = 0; j < active_cols; j++) {
        C[(long long)row * N + col_base + j] = facc[j];
    }
}
}

// Step 2.1: Q2_K sub-block-per-lane GEMV (lane>>3 = super-block slot,
// lane&7 = 32-weight sub-block). 84 B super-block stride (4 B aligned),
// qs at +16. Each lane owns one 32-weight sub-block (two 16-weight halves
// `2*sub` and `2*sub + 1`). Tolerance-gated vs the stock kernel.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q2k_q81_gemv_sub(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q2k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int nh    = sub >> 2;
    const int run   = sub & 3;
    const int shift = 2 * run;
    const int sub16 = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 84;
    const unsigned char* b0 = B_q2k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);
        int asum0 = 0, asum1 = 0;
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            asum0 = grim_sdot4(a4[w], 0x01010101, asum0);
            asum1 = grim_sdot4(a4[w + 4], 0x01010101, asum1);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 84;
            const float d    = fp16_to_float_device(((const unsigned short*)b_sb)[40]);
            const float dmin = fp16_to_float_device(((const unsigned short*)b_sb)[41]);

            const unsigned char b_sc0 = b_sb[sub16];
            const unsigned char b_sc1 = b_sb[sub16 + 1];
            const float sc0 = (float)(b_sc0 & 0x0F);
            const float mi0 = (float)(b_sc0 >> 4);
            const float sc1 = (float)(b_sc1 & 0x0F);
            const float mi1 = (float)(b_sc1 >> 4);

            const unsigned* qsw = (const unsigned*)(b_sb + 16 + nh * 32);
            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const int q4 = (int)((qsw[w] >> shift) & 0x03030303u);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            facc[j] += d_a * (d * (sc0 * (float)pos0 + sc1 * (float)pos1)
                            - dmin * (mi0 * (float)asum0 + mi1 * (float)asum1));
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Step 2.2 (#1 + #2): Q2_K sub-block-per-lane GEMV v2:
//   (#1) 4-column load batching before the sudot4 loop.
//   (#2) De-duplicated 16 B qs loads across even/odd sub-lanes (`half = sub&1`
//        loads `qsw[4*half .. 4*half+3]` and exchanges with `lane ^ 1`),
//        plus 32-bit (d, dmin) and 16-bit scale pair loads.
typedef struct { unsigned x, y, z, w; } __attribute__((aligned(2))) grim_u128_a2;
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q2k_q81_gemv_sub_v2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q2k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int nh    = sub >> 2;
    const int run   = sub & 3;
    const int half  = sub & 1;
    const int shift = 2 * run;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 84;
    const unsigned char* b0 = B_q2k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int asum0 = 0, asum1 = 0;
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                asum0 = grim_sdot4(a4[w], 0x01010101, asum0);
                asum1 = grim_sdot4(a4[w + 4], 0x01010101, asum1);
            }
        }

        unsigned hdr_v[4];
        unsigned short sc_v[4];
        unsigned q_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 84;
                hdr_v[j] = ((const unsigned*)b_sb)[20];
                sc_v[j]  = ((const unsigned short*)b_sb)[sub];
                const unsigned* qsw = (const unsigned*)(b_sb + 16 + nh * 32 + half * 16);
                q_own_v[j][0] = qsw[0];
                q_own_v[j][1] = qsw[1];
                q_own_v[j][2] = qsw[2];
                q_own_v[j][3] = qsw[3];
            } else {
                hdr_v[j] = 0u;
                sc_v[j]  = 0u;
                q_own_v[j][0] = 0u;
                q_own_v[j][1] = 0u;
                q_own_v[j][2] = 0u;
                q_own_v[j][3] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d    = fp16_to_float_device((unsigned short)(hdr_v[j] & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(hdr_v[j] >> 16));
            const unsigned sc_pair = (unsigned)sc_v[j];
            const float sc0 = (float)(sc_pair & 0x0Fu);
            const float mi0 = (float)((sc_pair >> 4) & 0x0Fu);
            const float sc1 = (float)((sc_pair >> 8) & 0x0Fu);
            const float mi1 = (float)((sc_pair >> 12) & 0x0Fu);

            unsigned q_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                q_part[u] = (unsigned)__shfl_xor((int)q_own_v[j][u], 1);
            }
            const unsigned* q0 = half ? q_part : q_own_v[j];
            const unsigned* q1 = half ? q_own_v[j] : q_part;
            const unsigned qw[8] = {q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]};

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const int q4 = (int)((qw[w] >> shift) & 0x03030303u);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d_a * (d * (sc0 * (float)pos0 + sc1 * (float)pos1)
                                - dmin * (mi0 * (float)asum0 + mi1 * (float)asum1));
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// ─── Q2_K Performance Variants ──────────────────────────────────────────

// Q2_K Variation 3: 8-Column Wave Tile (`grim_dot4_q2k_q81_gemv_sub_v6_vec_col8`)
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q2k_q81_gemv_sub_v6_vec_col8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q2k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 8;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int nh    = sub >> 2;
    const int run   = sub & 3;
    const int half  = sub & 1;
    const int shift = 2 * run;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 8 <= N) ? 8 : (N - col_base);
    const long long col_stride = (long long)n_sb * 84;
    const unsigned char* b0 = B_q2k + (long long)col_base * col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int asum0 = 0, asum1 = 0;
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                asum0 = grim_sdot4(a4[w], 0x01010101, asum0);
                asum1 = grim_sdot4(a4[w + 4], 0x01010101, asum1);
            }
        }

        unsigned hdr_v[8];
        unsigned short sc_v[8];
        grim_u128_a2 q_own_v[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 84;
                hdr_v[j]   = *(const unsigned*)(b_sb + 80);
                sc_v[j]    = *(const unsigned short*)(b_sb + sub * 2);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 16 + nh * 32 + half * 16);
            } else {
                hdr_v[j]   = 0u;
                sc_v[j]    = 0u;
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= active_cols) break;
            const float d    = fp16_to_float_device((unsigned short)(hdr_v[j] & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(hdr_v[j] >> 16));
            const unsigned sc_pair = (unsigned)sc_v[j];
            const float sc0 = (float)(sc_pair & 0x0Fu);
            const float mi0 = (float)((sc_pair >> 4) & 0x0Fu);
            const float sc1 = (float)((sc_pair >> 8) & 0x0Fu);
            const float mi1 = (float)((sc_pair >> 12) & 0x0Fu);

            const grim_u128_a2 q_own = q_own_v[j];
            grim_u128_a2 q_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);

            const unsigned qw[8] = {
                half ? q_part.x : q_own.x, half ? q_part.y : q_own.y,
                half ? q_part.z : q_own.z, half ? q_part.w : q_own.w,
                half ? q_own.x : q_part.x, half ? q_own.y : q_part.y,
                half ? q_own.z : q_part.z, half ? q_own.w : q_part.w
            };

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const int q4 = (int)((qw[w] >> shift) & 0x03030303u);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d_a * (d * (sc0 * (float)pos0 + sc1 * (float)pos1)
                                - dmin * (mi0 * (float)asum0 + mi1 * (float)asum1));
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Q2_K Variation 4: Multi-Row Dual Weight Reuse (`grim_dot4_q2k_q81_gemv_rows_r2`) for M=2
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q2k_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q2k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int nh    = sub >> 2;
    const int run   = sub & 3;
    const int half  = sub & 1;
    const int shift = 2 * run;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 84;
    const unsigned char* b0 = B_q2k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f;
        float d_a1 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int asum0_0 = 0, asum1_0 = 0;
        int asum0_1 = 0, asum1_1 = 0;

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                asum0_0 = grim_sdot4(a4_0[w], 0x01010101, asum0_0);
                asum1_0 = grim_sdot4(a4_0[w + 4], 0x01010101, asum1_0);
            }

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    asum0_1 = grim_sdot4(a4_1[w], 0x01010101, asum0_1);
                    asum1_1 = grim_sdot4(a4_1[w + 4], 0x01010101, asum1_1);
                }
            }
        }

        unsigned hdr_v[4];
        unsigned short sc_v[4];
        grim_u128_a2 q_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 84;
                hdr_v[j]   = *(const unsigned*)(b_sb + 80);
                sc_v[j]    = *(const unsigned short*)(b_sb + sub * 2);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 16 + nh * 32 + half * 16);
            } else {
                hdr_v[j]   = 0u;
                sc_v[j]    = 0u;
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d    = fp16_to_float_device((unsigned short)(hdr_v[j] & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(hdr_v[j] >> 16));
            const unsigned sc_pair = (unsigned)sc_v[j];
            const float sc0 = (float)(sc_pair & 0x0Fu);
            const float mi0 = (float)((sc_pair >> 4) & 0x0Fu);
            const float sc1 = (float)((sc_pair >> 8) & 0x0Fu);
            const float mi1 = (float)((sc_pair >> 12) & 0x0Fu);

            const grim_u128_a2 q_own = q_own_v[j];
            grim_u128_a2 q_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);

            const unsigned qw[8] = {
                half ? q_part.x : q_own.x, half ? q_part.y : q_own.y,
                half ? q_part.z : q_own.z, half ? q_part.w : q_own.w,
                half ? q_own.x : q_part.x, half ? q_own.y : q_part.y,
                half ? q_own.z : q_part.z, half ? q_own.w : q_part.w
            };

            int pos0_0 = 0, pos1_0 = 0;
            int pos0_1 = 0, pos1_1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const int q4 = (int)((qw[w] >> shift) & 0x03030303u);
                if (w < 4) {
                    pos0_0 = grim_sdot4(a4_0[w], q4, pos0_0);
                    if (r1_valid) pos0_1 = grim_sdot4(a4_1[w], q4, pos0_1);
                } else {
                    pos1_0 = grim_sdot4(a4_0[w], q4, pos1_0);
                    if (r1_valid) pos1_1 = grim_sdot4(a4_1[w], q4, pos1_1);
                }
            }
            if (sb_valid) {
                facc0[j] += d_a0 * (d * (sc0 * (float)pos0_0 + sc1 * (float)pos1_0)
                                  - dmin * (mi0 * (float)asum0_0 + mi1 * (float)asum1_0));
                if (r1_valid) {
                    facc1[j] += d_a1 * (d * (sc0 * (float)pos0_1 + sc1 * (float)pos1_1)
                                      - dmin * (mi0 * (float)asum0_1 + mi1 * (float)asum1_1));
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}
// Grim Q3_K layout (matches grim_quant::dequant_q3k, llama.cpp spec):
// 110 bytes per 256: hmask[32] (sign bits), qs[64] (2-bit magnitudes),
// scales[12] (ggml 6-bit shuffle -> 16 i8, used as sc-32), f16 d @108.
// value_i = dl * (q_i - hm_i*4), dl = d*(sc-32). Two-dot:
//   dot = dl*Σ(a_i*q_i) - dl*4*Σ_{hm applies} a_i.
// Activations are Q8_1: a_i = code_i*d_a.

extern "C" __global__ void grim_dot4_q3k_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q3k + (long long)(col_base + j) * n_sb * 110
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ones4 = 0x01010101;

    for (int sb = lane; sb < n_sb; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * 110;
            const unsigned char* hmask = b_sb;
            const unsigned char* qs    = b_sb + 32;
            const unsigned char* scales = b_sb + 96;
            float d = fp16_to_float_device(((const unsigned short*)b_sb)[54]); // byte 108

            // ggml 12-byte scale shuffle -> 16 i8 (matches dequant_q3k exactly).
            int sc[16];
            {
                unsigned aux0 = (unsigned)scales[0] | ((unsigned)scales[1] << 8)
                              | ((unsigned)scales[2] << 16) | ((unsigned)scales[3] << 24);
                unsigned aux1 = (unsigned)scales[4] | ((unsigned)scales[5] << 8)
                              | ((unsigned)scales[6] << 16) | ((unsigned)scales[7] << 24);
                unsigned tmp  = (unsigned)scales[8] | ((unsigned)scales[9] << 8)
                              | ((unsigned)scales[10] << 16) | ((unsigned)scales[11] << 24);
                unsigned kmask1 = 0x03030303u;
                unsigned kmask2 = 0x0F0F0F0Fu;
                unsigned a0 = (aux0 & kmask2) | ((tmp & kmask1) << 4);
                unsigned a1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
                unsigned a2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                unsigned a3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                unsigned auxs[4] = { a0, a1, a2, a3 };
                for (int t = 0; t < 4; ++t)
                    for (int b2 = 0; b2 < 4; ++b2) {
                        unsigned v = (auxs[t] >> (8 * b2)) & 0xFF;
                        sc[t * 4 + b2] = (int)(v >= 128u ? (int)v - 256 : (int)v);
                    }
            }

            unsigned char m_bit = 1;
            int _is = 0;
            for (int half = 0; half < 2; half++) {
                int shift = 0;
                for (int j4 = 0; j4 < 4; j4++) {
                    // One 32-elem q8_1 activation block per (half, j4).
                    const unsigned char* a_blk = a_sb + (half * 4 + j4) * GRIM_Q8_1_BYTES;
                    float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    const signed char* codes = (const signed char*)(a_blk + 4);

                    for (int h2 = 0; h2 < 2; h2++) {
                        const float dl = d * (float)(sc[_is] - 32);
                        _is += 1;
                        int pos = 0;
                        int corr = 0;
                        #pragma unroll
                        for (int i = 0; i < 16; i += 4) {
                            int a4;
                            __builtin_memcpy(&a4, codes + h2 * 16 + i, 4);
                            int q4 = 0;
                            int mask4 = 0;
                            #pragma unroll
                            for (int e2 = 0; e2 < 4; ++e2) {
                                int l = h2 * 16 + i + e2;
                                int q_off = half * 32;
                                int code = (qs[q_off + l] >> shift) & 3;
                                q4 |= code << (8 * e2);
                                mask4 |= ((hmask[l] & m_bit) != 0) ? 0 : (0xFF << (8 * e2));
                            }
                            pos = grim_sdot4(a4, q4, pos);
                            corr = grim_sdot4(a4 & mask4, ones4, corr);
                        }
                        facc[j] += dl * d_a * ((float)pos - 4.0f * (float)corr);
                    }
                    shift += 2;
                    m_bit = (unsigned char)((m_bit << 1) & 0xFF);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// ─── Q3_K dot4 GEMV: word-wide-mask magnitude plane (res8 P5) ─────────────
// The stock Q3_K kernel above fetches each 2-bit magnitude code with its
// own 1-byte load. Q3_K's qs[] is ONE code per BYTE (hmask[32] | qs[64] at
// offset 32), so the four codes of a 4-weight group are four consecutive
// bytes: one 32-bit load plus `(w >> shift) & 0x03030303` delivers all
// four, bit-identically, for every shift in {0,2,4,6} — the same mask and
// the same argument as the Q2_K fast kernel. The SIGN plane (hmask) is one
// bit spread across bytes at byte-granular positions and cannot be masked
// word-wide; it keeps the per-byte loads. Grid mapping, accumulation order
// and arithmetic are identical to the stock kernel. Parity:
// tests/dot4_kquant_grouped_parity.rs (q3k row).
extern "C" __global__ void grim_dot4_q3k_q81_gemv_fast(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q3k + (long long)(col_base + j) * n_sb * 110
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ones4 = 0x01010101;

    for (int sb = lane; sb < n_sb; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * 110;
            const unsigned char* hmask = b_sb;
            const unsigned char* qs    = b_sb + 32;
            const unsigned char* scales = b_sb + 96;
            float d = fp16_to_float_device(((const unsigned short*)b_sb)[54]); // byte 108

            int sc[16];
            {
                unsigned aux0 = (unsigned)scales[0] | ((unsigned)scales[1] << 8)
                              | ((unsigned)scales[2] << 16) | ((unsigned)scales[3] << 24);
                unsigned aux1 = (unsigned)scales[4] | ((unsigned)scales[5] << 8)
                              | ((unsigned)scales[6] << 16) | ((unsigned)scales[7] << 24);
                unsigned tmp  = (unsigned)scales[8] | ((unsigned)scales[9] << 8)
                              | ((unsigned)scales[10] << 16) | ((unsigned)scales[11] << 24);
                unsigned kmask1 = 0x03030303u;
                unsigned kmask2 = 0x0F0F0F0Fu;
                unsigned a0 = (aux0 & kmask2) | ((tmp & kmask1) << 4);
                unsigned a1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
                unsigned a2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                unsigned a3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                unsigned auxs[4] = { a0, a1, a2, a3 };
                for (int t = 0; t < 4; ++t)
                    for (int b2 = 0; b2 < 4; ++b2) {
                        unsigned v = (auxs[t] >> (8 * b2)) & 0xFF;
                        sc[t * 4 + b2] = (int)(v >= 128u ? (int)v - 256 : (int)v);
                    }
            }

            unsigned char m_bit = 1;
            int _is = 0;
            for (int half = 0; half < 2; half++) {
                int shift = 0;
                for (int j4 = 0; j4 < 4; j4++) {
                    const unsigned char* a_blk = a_sb + (half * 4 + j4) * GRIM_Q8_1_BYTES;
                    float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    const signed char* codes = (const signed char*)(a_blk + 4);

                    for (int h2 = 0; h2 < 2; h2++) {
                        const float dl = d * (float)(sc[_is] - 32);
                        _is += 1;
                        int pos = 0;
                int corr = 0;
                #pragma unroll
                for (int i = 0; i < 16; i += 4) {
                    int a4;
                    __builtin_memcpy(&a4, codes + h2 * 16 + i, 4);
                    // ONE 32-bit load for the four 2-bit magnitudes,
                    // then one whole-word mask, instead of four
                    // 1-byte loads and four select/shift/steps.
                    // Bit-identical for every shift in {0,2,4,6}
                    // (see the note above the kernel).
                    unsigned int w4;
                    __builtin_memcpy(&w4, qs + half * 32 + h2 * 16 + i, 4);
                    int q4 = (int)((w4 >> shift) & 0x03030303u);
                    int mask4 = 0;
                    #pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) {
                        int l = h2 * 16 + i + e2;
                        mask4 |= ((hmask[l] & m_bit) != 0) ? 0 : (0xFF << (8 * e2));
                    }
                    pos = grim_sdot4(a4, q4, pos);
                    corr = grim_sdot4(a4 & mask4, ones4, corr);
                }
                facc[j] += dl * d_a * ((float)pos - 4.0f * (float)corr);
            }
            shift += 2;
            m_bit = (unsigned char)((m_bit << 1) & 0xFF);
        }
    }
}
}

#pragma unroll
for (int j = 0; j < 4; j++) {
#pragma unroll
for (int off = 16; off > 0; off >>= 1)
    facc[j] += __shfl_xor(facc[j], off);
}

if (lane == 0) {
#pragma unroll
for (int j = 0; j < active_cols; j++) {
    C[(long long)row * N + col_base + j] = facc[j];
}
}
}

// Step 2.1: Q3_K sub-block-per-lane GEMV (lane>>3 = super-block slot,
// lane&7 = 32-weight sub-block). 110 B super-block stride -> 2 B aligned
// `grim_u32_a2` loads. Both magnitude (qs) and sign bit 2 (hmask) are
// unpacked word-wide into `q4` in [0..7], then the -4 offset is folded in
// int32 via `pos - 4*asum`, cutting `sudot4` calls in half vs `_fast`.
typedef unsigned int __attribute__((aligned(2))) grim_u32_a2;
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q3k_q81_gemv_sub(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_q3k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
            const grim_u32_a2* hmw = (const grim_u32_a2*)b_sb;
            const grim_u32_a2* qsw = (const grim_u32_a2*)(b_sb + 32 + half * 32);
            const unsigned char* scales = b_sb + 96;
            const float d = fp16_to_float_device(((const unsigned short*)b_sb)[54]);

            const unsigned s0_lo = scales[is0 & 7];
            const unsigned s1_lo = scales[(is0 + 1) & 7];
            const unsigned s0_hi = (scales[8 + (is0 & 3)] >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (scales[8 + ((is0 + 1) & 3)] >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned qw = qsw[w];
                const unsigned hw = hmw[w];
                const unsigned mag = (qw >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Step 2.2 (#1 + #2): Q3_K sub-block-per-lane GEMV v2:
//   (#1) 4-column load batching before the sudot4 loop.
//   (#2) De-duplicated 16 B qs (`qsw + (sub&1)*4`) and 16 B hmask (`hmw + (sub&1)*4`)
//        loads exchanged between even/odd sub-lanes via `__shfl_xor(..., 1)`.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q3k_q81_gemv_sub_v2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_q3k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        unsigned short d_v[4];
        unsigned short sc_lo_v[4];
        unsigned short sc_hi_v[4];
        unsigned q_own_v[4][4];
        unsigned h_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                const grim_u32_a2* hmw = (const grim_u32_a2*)(b_sb + odd * 16);
                const grim_u32_a2* qsw = (const grim_u32_a2*)(b_sb + 32 + half * 32 + odd * 16);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    q_own_v[j][u] = qsw[u];
                    h_own_v[j][u] = hmw[u];
                }
            } else {
                d_v[j]     = 0u;
                sc_lo_v[j] = 0u;
                sc_hi_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    q_own_v[j][u] = 0u;
                    h_own_v[j][u] = 0u;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            unsigned q_part[4], h_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                q_part[u] = (unsigned)__shfl_xor((int)q_own_v[j][u], 1);
                h_part[u] = (unsigned)__shfl_xor((int)h_own_v[j][u], 1);
            }
            const unsigned* q0 = odd ? q_part : q_own_v[j];
            const unsigned* q1 = odd ? q_own_v[j] : q_part;
            const unsigned* h0 = odd ? h_part : h_own_v[j];
            const unsigned* h1 = odd ? h_own_v[j] : h_part;
            const unsigned qw[8] = {q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]};
            const unsigned hw[8] = {h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]};

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Q3_K Variation 1: Vectorized 128-bit loads (`grim_dot4_q3k_q81_gemv_sub_v4_vec`)
// Replaces 4x32-bit scalar loads for qs and hmask with 128-bit vector loads (`grim_u128_a2`),
// reducing load instruction count from 44 to 20 per wave step.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q3k_q81_gemv_sub_v4_vec(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_q3k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        unsigned short d_v[4];
        unsigned short sc_lo_v[4];
        unsigned short sc_hi_v[4];
        grim_u128_a2 q_own_v[4];
        grim_u128_a2 h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                h_own_v[j] = *(const grim_u128_a2*)(b_sb + odd * 16);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 32 + half * 32 + odd * 16);
            } else {
                d_v[j]     = 0u;
                sc_lo_v[j] = 0u;
                sc_hi_v[j] = 0u;
                h_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            const grim_u128_a2 q_own = q_own_v[j];
            const grim_u128_a2 h_own = h_own_v[j];
            grim_u128_a2 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const unsigned qw[8] = {
                odd ? q_part.x : q_own.x, odd ? q_part.y : q_own.y,
                odd ? q_part.z : q_own.z, odd ? q_part.w : q_own.w,
                odd ? q_own.x : q_part.x, odd ? q_own.y : q_part.y,
                odd ? q_own.z : q_part.z, odd ? q_own.w : q_part.w
            };
            const unsigned hw[8] = {
                odd ? h_part.x : h_own.x, odd ? h_part.y : h_own.y,
                odd ? h_part.z : h_own.z, odd ? h_part.w : h_own.w,
                odd ? h_own.x : h_part.x, odd ? h_own.y : h_part.y,
                odd ? h_own.z : h_part.z, odd ? h_own.w : h_part.w
            };

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Q3_K Variation 4: Vectorized Dual-Row Weight Reuse (`grim_dot4_q3k_q81_gemv_rows_r2_vec`) for M=2
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q3k_q81_gemv_rows_r2_vec(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_q3k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f;
        float d_a1 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        unsigned short d_v[4];
        unsigned short sc_lo_v[4];
        unsigned short sc_hi_v[4];
        grim_u128_a2 q_own_v[4];
        grim_u128_a2 h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                h_own_v[j] = *(const grim_u128_a2*)(b_sb + odd * 16);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 32 + half * 32 + odd * 16);
            } else {
                d_v[j]     = 0u;
                sc_lo_v[j] = 0u;
                sc_hi_v[j] = 0u;
                h_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            const grim_u128_a2 q_own = q_own_v[j];
            const grim_u128_a2 h_own = h_own_v[j];
            grim_u128_a2 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const unsigned qw[8] = {
                odd ? q_part.x : q_own.x, odd ? q_part.y : q_own.y,
                odd ? q_part.z : q_own.z, odd ? q_part.w : q_own.w,
                odd ? q_own.x : q_part.x, odd ? q_own.y : q_part.y,
                odd ? q_own.z : q_part.z, odd ? q_own.w : q_part.w
            };
            const unsigned hw[8] = {
                odd ? h_part.x : h_own.x, odd ? h_part.y : h_own.y,
                odd ? h_part.z : h_own.z, odd ? h_part.w : h_own.w,
                odd ? h_own.x : h_part.x, odd ? h_own.y : h_part.y,
                odd ? h_own.z : h_part.z, odd ? h_own.w : h_part.w
            };

            int pos0_0 = 0, pos1_0 = 0;
            int pos0_1 = 0, pos1_1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) {
                    pos0_0 = grim_sdot4(a4_0[w], q4, pos0_0);
                    if (r1_valid) pos0_1 = grim_sdot4(a4_1[w], q4, pos0_1);
                } else {
                    pos1_0 = grim_sdot4(a4_0[w], q4, pos1_0);
                    if (r1_valid) pos1_1 = grim_sdot4(a4_1[w], q4, pos1_1);
                }
            }
            if (sb_valid) {
                facc0[j] += d * d_a0 * ((float)sc0 * (float)pos0_0 + (float)sc1 * (float)pos1_0);
                if (r1_valid) {
                    facc1[j] += d * d_a1 * ((float)sc0 * (float)pos0_1 + (float)sc1 * (float)pos1_1);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}

// Q3_K Row-4: Vectorized 4-Row Weight Reuse (`grim_dot4_q3k_q81_gemv_rows_r4_vec`) for M=3..4
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q3k_q81_gemv_rows_r4_vec(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const bool r2_valid = (row_base + 2 < M);
    const bool r3_valid = (row_base + 3 < M);

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const unsigned char* a_row2 = A_q81 + (long long)(r2_valid ? (row_base + 2) : row_base) * a_row_stride;
    const unsigned char* a_row3 = A_q81 + (long long)(r3_valid ? (row_base + 3) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_q3k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f, d_a2 = 0.0f, d_a3 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (sb_valid) {
            const long long off = (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            const unsigned char* a_blk0 = a_row0 + off;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + off;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
            if (r2_valid) {
                const unsigned char* a_blk2 = a_row2 + off;
                d_a2 = fp16_to_float_device(((const unsigned short*)a_blk2)[0]);
                __builtin_memcpy(a4_2, a_blk2 + 4, 32);
            }
            if (r3_valid) {
                const unsigned char* a_blk3 = a_row3 + off;
                d_a3 = fp16_to_float_device(((const unsigned short*)a_blk3)[0]);
                __builtin_memcpy(a4_3, a_blk3 + 4, 32);
            }
        }

        unsigned short d_v[4];
        unsigned short sc_lo_v[4];
        unsigned short sc_hi_v[4];
        grim_u128_a2 q_own_v[4];
        grim_u128_a2 h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                h_own_v[j] = *(const grim_u128_a2*)(b_sb + odd * 16);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 32 + half * 32 + odd * 16);
            } else {
                d_v[j]     = 0u;
                sc_lo_v[j] = 0u;
                sc_hi_v[j] = 0u;
                h_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            const grim_u128_a2 q_own = q_own_v[j];
            const grim_u128_a2 h_own = h_own_v[j];
            grim_u128_a2 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const unsigned qw[8] = {
                odd ? q_part.x : q_own.x, odd ? q_part.y : q_own.y,
                odd ? q_part.z : q_own.z, odd ? q_part.w : q_own.w,
                odd ? q_own.x : q_part.x, odd ? q_own.y : q_part.y,
                odd ? q_own.z : q_part.z, odd ? q_own.w : q_part.w
            };
            const unsigned hw[8] = {
                odd ? h_part.x : h_own.x, odd ? h_part.y : h_own.y,
                odd ? h_part.z : h_own.z, odd ? h_part.w : h_own.w,
                odd ? h_own.x : h_part.x, odd ? h_own.y : h_part.y,
                odd ? h_own.z : h_part.z, odd ? h_own.w : h_part.w
            };

            int pos0_0 = 0, pos1_0 = 0;
            int pos0_1 = 0, pos1_1 = 0;
            int pos0_2 = 0, pos1_2 = 0;
            int pos0_3 = 0, pos1_3 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) {
                    pos0_0 = grim_sdot4(a4_0[w], q4, pos0_0);
                    if (r1_valid) pos0_1 = grim_sdot4(a4_1[w], q4, pos0_1);
                    if (r2_valid) pos0_2 = grim_sdot4(a4_2[w], q4, pos0_2);
                    if (r3_valid) pos0_3 = grim_sdot4(a4_3[w], q4, pos0_3);
                } else {
                    pos1_0 = grim_sdot4(a4_0[w], q4, pos1_0);
                    if (r1_valid) pos1_1 = grim_sdot4(a4_1[w], q4, pos1_1);
                    if (r2_valid) pos1_2 = grim_sdot4(a4_2[w], q4, pos1_2);
                    if (r3_valid) pos1_3 = grim_sdot4(a4_3[w], q4, pos1_3);
                }
            }
            if (sb_valid) {
                facc0[j] += d * d_a0 * ((float)sc0 * (float)pos0_0 + (float)sc1 * (float)pos1_0);
                if (r1_valid) facc1[j] += d * d_a1 * ((float)sc0 * (float)pos0_1 + (float)sc1 * (float)pos1_1);
                if (r2_valid) facc2[j] += d * d_a2 * ((float)sc0 * (float)pos0_2 + (float)sc1 * (float)pos1_2);
                if (r3_valid) facc3[j] += d * d_a3 * ((float)sc0 * (float)pos0_3 + (float)sc1 * (float)pos1_3);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
            if (r2_valid) facc2[j] += __shfl_xor(facc2[j], off);
            if (r3_valid) facc3[j] += __shfl_xor(facc3[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            if (r2_valid) C[(long long)(row_base + 2) * N + col_base + j] = facc2[j];
            if (r3_valid) C[(long long)(row_base + 3) * N + col_base + j] = facc3[j];
        }
    }
}

extern "C" __global__ void grim_dot4_q4k_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q4k_superblocks = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q4k + (long long)(col_base + j) * n_q4k_superblocks * GRIM_Q4K_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Each thread processes superblocks in strided fashion across the wave (lane, lane + 32, ...)
    for (int sb = lane; sb < n_q4k_superblocks; sb += 32) {
        // One Q4_K superblock corresponds to 8 Q8_1 activation blocks (256 elements)
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * GRIM_Q4K_BYTES;

            const unsigned short* h_ptr = (const unsigned short*)b_sb;
            float d    = fp16_to_float_device(h_ptr[0]);
            float dmin = fp16_to_float_device(h_ptr[1]);

            const unsigned char* scales = b_sb + 4;
            const unsigned char* qs     = b_sb + 16;

            // 8 sub-blocks of 32 elements
            // REGISTER PRESSURE (2026-10-22). The full unroll of
            // 4 columns x 8 sub-blocks x 8 e-iterations compiled this
            // kernel to 192 VGPRs with 180 B of SCRATCH SPILL per thread
            // (rocprofv3 kernel-symbol dump). The Q4_K `_fast` sibling
            // reaches 72 VGPRs and 0 B of scratch, and the Q8_0 sibling
            // 64 VGPRs and 0 B. The spill puts a local-memory round trip
            // in the inner loop of a kernel that is NOT bandwidth-bound
            // (m1_decode_regime_probe: Q5_K cold ~= warm at every
            // working set), so the spill is the thing to remove.
            //
            // BIT-IDENTICAL by construction: the only thing that changes is
            // how far the compiler unrolls. The int32 accumulation
            // (`pos_dot = grim_sdot4(...)`) is an exact integer chain
            // whose ORDER is unchanged, and the float accumulation
            // (`facc[j] += sub_res`) still runs once per `is` in the same
            // order. Bounding the unroll cannot change either value.
            #pragma unroll
            for (int is = 0; is < 8; ++is) {
                const unsigned char* a_blk = a_sb + is * GRIM_Q8_1_BYTES;
                float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);

                unsigned char sc, m;
                if (is < 4) {
                    sc = scales[is] & 63;
                    m  = scales[is + 4] & 63;
                } else {
                    sc = (scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4);
                    m  = (scales[is + 4] >> 4)  | ((scales[is] >> 6) << 4);
                }

                // Sub-block is: group = is / 2 (0..3), half = is % 2 (0: low nibble, 1: high nibble)
                int group = is / 2;
                int half  = is % 2;
                const unsigned char* qs_sub = qs + group * 32;

                int pos_dot = 0;
                #pragma unroll
                for (int e = 0; e < 32; e += 4) {
                    int a4;
                    __builtin_memcpy(&a4, a_codes + e, 4);

                    // M7.2c (the IQ group-hoisting recipe): the four codes of a
                    // 4-weight group are four nibbles of ONE dword, not four
                    // 1-byte loads. `qs` is 4-byte aligned at every e here
                    // (qs at +16, 144-byte super-block stride), so the four
                    // bytes are one load. The 0x0F0F0F0F mask keeps each byte
                    // independent, so the word result is identical to the
                    // per-byte arithmetic it replaces.
                    unsigned qw4;
                    __builtin_memcpy(&qw4, qs_sub + e, 4);
                    int q4 = (int)(half ? ((qw4 >> 4) & 0x0F0F0F0Fu)
                                        : (qw4 & 0x0F0F0F0Fu));

                    pos_dot = grim_sdot4(a4, q4, pos_dot);
                }

                // Two-dot decomposition: value_i = d * sc * q_i - dmin * m
                // dot = sum(a_i * value_i) = d * sc * sum(a_i * q_i) - dmin * m * sum(a_i)
                float sub_res = d * (float)sc * ((float)pos_dot * d_a) - dmin * (float)m * sum_a;
                facc[j] += sub_res;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// Step 2.1: Q4_K sub-block-per-lane GEMV. Maps 8 lanes to one 256-weight
// super-block (lane>>3 = super-block slot, lane&7 = 32-weight sub-block).
// Each lane loads 32 packed nibble bytes as two 16 B vectors (`uint4`) from
// `b_sb + 16 + (sub>>1)*32` (144 B stride, qs at +16 -> 16 B aligned).
// Tolerance-gated vs the stock kernel.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q4k_q81_gemv_sub(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int group = sub >> 1;
    const int half  = sub & 1;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q4K_BYTES;
    const unsigned char* b0 = B_q4k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        const float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q4K_BYTES;
            const unsigned short* h_ptr = (const unsigned short*)b_sb;
            const float d    = fp16_to_float_device(h_ptr[0]);
            const float dmin = fp16_to_float_device(h_ptr[1]);
            const unsigned char* scales = b_sb + 4;
            int sc, m;
            if (sub < 4) {
                sc = scales[sub] & 63;
                m  = scales[sub + 4] & 63;
            } else {
                sc = (scales[sub + 4] & 0x0F) | ((scales[sub - 4] >> 6) << 4);
                m  = (scales[sub + 4] >> 4)   | ((scales[sub] >> 6) << 4);
            }
            const uint4* qs4 = (const uint4*)(b_sb + 16 + group * 32);
            const uint4 q0 = qs4[0], q1 = qs4[1];
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                pos = grim_sdot4(a4[w], (int)nib, pos);
            }
            facc[j] += d * (float)sc * ((float)pos * d_a) - dmin * (float)m * sum_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Step 2.2 (#1 + #2): Q4_K sub-block-per-lane GEMV v2 with:
//   (#1) 4-column load batching (all 4 columns' headers and 128 B qs lines are
//        issued in flight before the sudot4 compute loop, hiding DRAM latency).
//   (#2) De-duplicated 16 B qs loads across even/odd sub-lanes (`sub*16`
//        instead of `(sub>>1)*32`), cutting qs L0 cache traffic in half
//        (100% unique 128 B line per 8-lane sub-group) + 4-byte aligned scale
//        word unpacking instead of 1-byte loads.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q4k_q81_gemv_sub_v2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int half = sub & 1;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q4K_BYTES;
    const unsigned char* b0 = B_q4k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f, sum_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        // (#1 + #2): Batch all 4 columns' 16 B header+scale loads and 16 B
        // unique qs loads (`b_sb + 16 + sub*16`) up front before compute.
        uint4 hdr_v[4];
        uint4 q_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q4K_BYTES;
                hdr_v[j]   = ((const uint4*)b_sb)[0];
                q_own_v[j] = *(const uint4*)(b_sb + 16 + sub * 16);
            } else {
                hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = hdr_v[j].x;
            const unsigned sc0 = hdr_v[j].y;
            const unsigned sc1 = hdr_v[j].z;
            const unsigned sc2 = hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            // Exchange the partner half's 16 B of qs via __shfl_xor(..., 1).
            const uint4 q_own = q_own_v[j];
            uint4 q_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                pos = grim_sdot4(a4[w], (int)nib, pos);
            }
            if (sb_valid) {
                facc[j] += d * (float)sc * ((float)pos * d_a) - dmin * (float)m * sum_a;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Q4_K sub-block-per-lane GEMV v3 with software pipelining (prefetch):
// Prefetches weight headers (d, dmin, sc) and 16 B qs lines for next 4 super-blocks (sb_base + 4)
// while calculating integer dot products for current 4 super-blocks.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q4k_q81_gemv_sub_v3_prefetch(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int half = sub & 1;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q4K_BYTES;
    const unsigned char* b0 = B_q4k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int sb_base = 0;

    // Prefetch first stage
    float cur_d_a = 0.0f, cur_sum_a = 0.0f;
    int cur_a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool cur_sb_valid = (sb_base + slot < n_sb);

    uint4 cur_hdr_v[4];
    uint4 cur_q_own_v[4];

    if (cur_sb_valid) {
        const int sb = sb_base + slot;
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        cur_d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        cur_sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
        __builtin_memcpy(cur_a4, a_blk + 4, 32);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q4K_BYTES;
                cur_hdr_v[j]   = ((const uint4*)b_sb)[0];
                cur_q_own_v[j] = *(const uint4*)(b_sb + 16 + sub * 16);
            } else {
                cur_hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                cur_q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    for (; sb_base + 4 < n_sb; sb_base += 4) {
        // Prefetch next stage (sb_base + 4)
        const int next_sb = sb_base + 4 + slot;
        const bool next_sb_valid = (next_sb < n_sb);
        float next_d_a = 0.0f, next_sum_a = 0.0f;
        int next_a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint4 next_hdr_v[4];
        uint4 next_q_own_v[4];

        if (next_sb_valid) {
            const unsigned char* next_a_blk = a_row + (next_sb * 8 + sub) * GRIM_Q8_1_BYTES;
            next_d_a   = fp16_to_float_device(((const unsigned short*)next_a_blk)[0]);
            next_sum_a = fp16_to_float_device(((const unsigned short*)next_a_blk)[1]);
            __builtin_memcpy(next_a4, next_a_blk + 4, 32);

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)next_sb * GRIM_Q4K_BYTES;
                    next_hdr_v[j]   = ((const uint4*)b_sb)[0];
                    next_q_own_v[j] = *(const uint4*)(b_sb + 16 + sub * 16);
                } else {
                    next_hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                    next_q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        // Compute on cur
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = cur_hdr_v[j].x;
            const unsigned sc0 = cur_hdr_v[j].y;
            const unsigned sc1 = cur_hdr_v[j].z;
            const unsigned sc2 = cur_hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = cur_q_own_v[j];
            uint4 q_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                pos = grim_sdot4(cur_a4[w], (int)nib, pos);
            }
            if (cur_sb_valid) {
                facc[j] += d * (float)sc * ((float)pos * cur_d_a) - dmin * (float)m * cur_sum_a;
            }
        }

        // Advance pipeline
        cur_d_a = next_d_a;
        cur_sum_a = next_sum_a;
        #pragma unroll
        for (int w = 0; w < 8; w++) cur_a4[w] = next_a4[w];
        cur_sb_valid = next_sb_valid;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            cur_hdr_v[j] = next_hdr_v[j];
            cur_q_own_v[j] = next_q_own_v[j];
        }
    }

    // Compute remaining buffered stage
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j >= active_cols) break;
        const unsigned h0  = cur_hdr_v[j].x;
        const unsigned sc0 = cur_hdr_v[j].y;
        const unsigned sc1 = cur_hdr_v[j].z;
        const unsigned sc2 = cur_hdr_v[j].w;
        const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
        const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

        int sc, m;
        if (sub < 4) {
            const int sh = 8 * sub;
            sc = (int)((sc0 >> sh) & 63u);
            m  = (int)((sc1 >> sh) & 63u);
        } else {
            const int sh = 8 * (sub - 4);
            const unsigned b_hi = (sc2 >> sh) & 0xFFu;
            const unsigned b_lo = (sc0 >> sh) & 0xFFu;
            const unsigned b_mi = (sc1 >> sh) & 0xFFu;
            sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
            m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
        }

        const uint4 q_own = cur_q_own_v[j];
        uint4 q_part;
        q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
        q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
        q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
        q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);

        const uint4 q0 = half ? q_part : q_own;
        const uint4 q1 = half ? q_own  : q_part;
        const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

        int pos = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
            pos = grim_sdot4(cur_a4[w], (int)nib, pos);
        }
        if (cur_sb_valid) {
            facc[j] += d * (float)sc * ((float)pos * cur_d_a) - dmin * (float)m * cur_sum_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Multi-Row Q4_K GEMV (R=2 row reuse):
// Processes 2 activation rows per wave block, loading B_q4k weights ONCE and reusing
// across both rows in registers to halve DRAM load traffic during M=2 decode.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q4k_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int half = sub & 1;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q4K_BYTES;
    const unsigned char* b0 = B_q4k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, sum_a0 = 0.0f;
        float d_a1 = 0.0f, sum_a1 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0   = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            sum_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[1]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1   = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                sum_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[1]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        uint4 hdr_v[4];
        uint4 q_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q4K_BYTES;
                hdr_v[j]   = ((const uint4*)b_sb)[0];
                q_own_v[j] = *(const uint4*)(b_sb + 16 + sub * 16);
            } else {
                hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = hdr_v[j].x;
            const unsigned sc0 = hdr_v[j].y;
            const unsigned sc1 = hdr_v[j].z;
            const unsigned sc2 = hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = q_own_v[j];
            uint4 q_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                pos0 = grim_sdot4(a4_0[w], (int)nib, pos0);
                if (r1_valid) pos1 = grim_sdot4(a4_1[w], (int)nib, pos1);
            }
            if (sb_valid) {
                facc0[j] += d_a0 * (d * (float)sc) * (float)pos0 - sum_a0 * (dmin * (float)m);
                if (r1_valid) {
                    facc1[j] += d_a1 * (d * (float)sc) * (float)pos1 - sum_a1 * (dmin * (float)m);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) {
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            }
        }
    }
}


extern "C" __global__ void __launch_bounds__(32) grim_dot4_q4k_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const bool r2_valid = (row_base + 2 < M);
    const bool r3_valid = (row_base + 3 < M);

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int half = sub & 1;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const unsigned char* a_row2 = A_q81 + (long long)(r2_valid ? (row_base + 2) : row_base) * a_row_stride;
    const unsigned char* a_row3 = A_q81 + (long long)(r3_valid ? (row_base + 3) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q4K_BYTES;
    const unsigned char* b0 = B_q4k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, sum_a0 = 0.0f;
        float d_a1 = 0.0f, sum_a1 = 0.0f;
        float d_a2 = 0.0f, sum_a2 = 0.0f;
        float d_a3 = 0.0f, sum_a3 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0   = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            sum_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[1]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1   = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                sum_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[1]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
            if (r2_valid) {
                const unsigned char* a_blk2 = a_row2 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a2   = fp16_to_float_device(((const unsigned short*)a_blk2)[0]);
                sum_a2 = fp16_to_float_device(((const unsigned short*)a_blk2)[1]);
                __builtin_memcpy(a4_2, a_blk2 + 4, 32);
            }
            if (r3_valid) {
                const unsigned char* a_blk3 = a_row3 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a3   = fp16_to_float_device(((const unsigned short*)a_blk3)[0]);
                sum_a3 = fp16_to_float_device(((const unsigned short*)a_blk3)[1]);
                __builtin_memcpy(a4_3, a_blk3 + 4, 32);
            }
        }

        uint4 hdr_v[4];
        uint4 q_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q4K_BYTES;
                hdr_v[j]   = ((const uint4*)b_sb)[0];
                q_own_v[j] = *(const uint4*)(b_sb + 16 + sub * 16);
            } else {
                hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = hdr_v[j].x;
            const unsigned sc0 = hdr_v[j].y;
            const unsigned sc1 = hdr_v[j].z;
            const unsigned sc2 = hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = q_own_v[j];
            uint4 q_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

            int pos0 = 0, pos1 = 0, pos2 = 0, pos3 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                pos0 = grim_sdot4(a4_0[w], (int)nib, pos0);
                if (r1_valid) pos1 = grim_sdot4(a4_1[w], (int)nib, pos1);
                if (r2_valid) pos2 = grim_sdot4(a4_2[w], (int)nib, pos2);
                if (r3_valid) pos3 = grim_sdot4(a4_3[w], (int)nib, pos3);
            }
            if (sb_valid) {
                facc0[j] += d_a0 * (d * (float)sc) * (float)pos0 - sum_a0 * (dmin * (float)m);
                if (r1_valid) facc1[j] += d_a1 * (d * (float)sc) * (float)pos1 - sum_a1 * (dmin * (float)m);
                if (r2_valid) facc2[j] += d_a2 * (d * (float)sc) * (float)pos2 - sum_a2 * (dmin * (float)m);
                if (r3_valid) facc3[j] += d_a3 * (d * (float)sc) * (float)pos3 - sum_a3 * (dmin * (float)m);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
            if (r2_valid) facc2[j] += __shfl_xor(facc2[j], off);
            if (r3_valid) facc3[j] += __shfl_xor(facc3[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            if (r2_valid) C[(long long)(row_base + 2) * N + col_base + j] = facc2[j];
            if (r3_valid) C[(long long)(row_base + 3) * N + col_base + j] = facc3[j];
        }
    }
}
// M7.2c: the RETAINED ORACLE for the grim_dot4_q4k_q81_gemv group hoist — the pre-change
// kernel body, verbatim, so the hoist can be gated on BYTE-IDENTICAL
// output instead of a hand oracle. Not on any dispatch path; only
// tests/dot4_kquant_grouped_parity.rs launches it.

// LDS-tiled MMQ (TILE_M=16, TILE_N=64, TILE_K=256) for Q4_K x Q8_1 short-prompt prefill.
// 128 threads (4 wave32s), 8 float accumulators per thread, ~17 KB LDS (3 WGs/CU on RDNA4).
// RDNA4 integer-WMMA Q4_K x Q8_1 MMQ kernel (16x64 tile, 4 wave32s, ZERO LDS).
// Uses __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12 directly on unpacked 4-bit
// Q4_K nibbles (u8 0..15) and Q8_1 int8 activations, accumulating 2x K=16 WMMAs per
// 32-weight sub-block and applying d*sc and dmin*m*s_a once per sub-block.
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef int grim_iu8_v2i __attribute__((ext_vector_type(2)));
typedef int grim_iu8_v8i __attribute__((ext_vector_type(8)));
#endif

extern "C" __global__ void __launch_bounds__(128) grim_mmq_q4k_q81_wmma_iu8_m16n64(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int wave     = threadIdx.x >> 5;   // 0..3
    const int lane     = threadIdx.x & 31;   // 0..31
    const int lane16   = lane & 15;          // 0..15 (row for A, col for B)
    const int k_half   = lane >> 4;          // 0 (k=0..7) or 1 (k=8..15)
    const int tile_m   = blockIdx.y * 16;
    const int tile_n   = blockIdx.x * 64 + wave * 16;
    if (tile_m >= M || tile_n >= N) return;

    const int row      = tile_m + lane16;
    const int col      = tile_n + lane16;
    const bool row_ok  = (row < M);
    const bool col_ok  = (col < N);

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long b_col_stride = (long long)n_sb * GRIM_Q4K_BYTES;
    const unsigned char* a_row_ptr = A_q81 + (long long)(row_ok ? row : tile_m) * a_row_stride;
    const unsigned char* b_col_ptr = B_q4k + (long long)(col_ok ? col : tile_n) * b_col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int row_half = k_half * 4;

    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char* b_sb = b_col_ptr + (long long)sb * GRIM_Q4K_BYTES;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qs_ptr = b_sb + 16;

        #pragma unroll
        for (int sb_idx = 0; sb_idx < 8; ++sb_idx) {
            const int ch = sb_idx >> 1;
            const int hi = sb_idx & 1;

            int sc_i, m_i;
            if (sb_idx < 4) {
                sc_i = sc_ptr[sb_idx] & 63;
                m_i  = sc_ptr[sb_idx + 4] & 63;
            } else {
                sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
                m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
            }
            const float d_sc   = d_b * (float)sc_i;
            const float dmin_m = dmin_b * (float)m_i;

            const unsigned char* a_blk = a_row_ptr + (long long)(sb * 8 + sb_idx) * GRIM_Q8_1_BYTES;
            const float d_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 0)) : 0.0f;
            const float s_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 2)) : 0.0f;

            const unsigned char* a_qs = a_blk + 4;
            const unsigned char* b_qs = qs_ptr + ch * 32;

            grim_iu8_v8i acc = {0, 0, 0, 0, 0, 0, 0, 0};

            // Step 0: k = 0..15
            {
                const int off = k_half * 8;
                grim_iu8_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                unsigned int w0 = *(const unsigned int*)(b_qs + off);
                unsigned int w1 = *(const unsigned int*)(b_qs + off + 4);
                grim_iu8_v2i b_reg;
                if (hi == 0) {
                    b_reg[0] = (int)(w0 & 0x0F0F0F0Fu);
                    b_reg[1] = (int)(w1 & 0x0F0F0F0Fu);
                } else {
                    b_reg[0] = (int)((w0 >> 4) & 0x0F0F0F0Fu);
                    b_reg[1] = (int)((w1 >> 4) & 0x0F0F0F0Fu);
                }
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, false, b_reg, acc, false);
            }

            // Step 1: k = 16..31
            {
                const int off = 16 + k_half * 8;
                grim_iu8_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                unsigned int w0 = *(const unsigned int*)(b_qs + off);
                unsigned int w1 = *(const unsigned int*)(b_qs + off + 4);
                grim_iu8_v2i b_reg;
                if (hi == 0) {
                    b_reg[0] = (int)(w0 & 0x0F0F0F0Fu);
                    b_reg[1] = (int)(w1 & 0x0F0F0F0Fu);
                } else {
                    b_reg[0] = (int)((w0 >> 4) & 0x0F0F0F0Fu);
                    b_reg[1] = (int)((w1 >> 4) & 0x0F0F0F0Fu);
                }
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, false, b_reg, acc, false);
            }

            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_r = k_half * 8 + e;
                const float d_a_e = __shfl(d_a, out_r);
                const float s_a_e = __shfl(s_a, out_r);
                facc[e] += d_a_e * d_sc * (float)acc[e] - s_a_e * dmin_m;
            }
        }
    }

    if (col_ok) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_row = tile_m + k_half * 8 + e;
            if (out_row < M) {
                C[(long long)out_row * N + col] = facc[e];
            }
        }
    }
#endif
}

// RDNA4 (gfx12) INT8 WMMA m16n64 kernel for Q5_K weights x Q8_1 activations (0 B LDS).
extern "C" __global__ void __launch_bounds__(128) grim_mmq_q5k_q81_wmma_iu8_m16n64(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int lane16   = lane & 15;
    const int k_half   = lane >> 4;
    const int tile_m   = blockIdx.y * 16;
    const int tile_n   = blockIdx.x * 64 + wave * 16;
    if (tile_m >= M || tile_n >= N) return;

    const int row      = tile_m + lane16;
    const int col      = tile_n + lane16;
    const bool row_ok  = (row < M);
    const bool col_ok  = (col < N);

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long b_col_stride = (long long)n_sb * 176;
    const unsigned char* a_row_ptr = A_q81 + (long long)(row_ok ? row : tile_m) * a_row_stride;
    const unsigned char* b_col_ptr = B_q5k + (long long)(col_ok ? col : tile_n) * b_col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char* b_sb   = b_col_ptr + (long long)sb * 176;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qh_ptr = b_sb + 16;
        const unsigned char* qs_ptr = b_sb + 48;

        #pragma unroll
        for (int sb_idx = 0; sb_idx < 8; ++sb_idx) {
            const int ch = sb_idx >> 1;
            const int hi = sb_idx & 1;

            int sc_i, m_i;
            if (sb_idx < 4) {
                sc_i = sc_ptr[sb_idx] & 63;
                m_i  = sc_ptr[sb_idx + 4] & 63;
            } else {
                sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
                m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
            }
            const float d_sc   = d_b * (float)sc_i;
            const float dmin_m = dmin_b * (float)m_i;

            const unsigned char* a_blk = a_row_ptr + (long long)(sb * 8 + sb_idx) * GRIM_Q8_1_BYTES;
            const float d_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 0)) : 0.0f;
            const float s_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 2)) : 0.0f;

            const unsigned char* a_qs = a_blk + 4;
            const unsigned char* b_qs = qs_ptr + ch * 32;

            grim_iu8_v8i acc = {0, 0, 0, 0, 0, 0, 0, 0};

            // Step 0: k = 0..15
            {
                const int off = k_half * 8;
                grim_iu8_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                unsigned int w0 = *(const unsigned int*)(b_qs + off);
                unsigned int w1 = *(const unsigned int*)(b_qs + off + 4);
                unsigned int h0 = ((*(const unsigned int*)(qh_ptr + off)     >> sb_idx) & 0x01010101u) << 4;
                unsigned int h1 = ((*(const unsigned int*)(qh_ptr + off + 4) >> sb_idx) & 0x01010101u) << 4;
                grim_iu8_v2i b_reg;
                if (hi == 0) {
                    b_reg[0] = (int)((w0 & 0x0F0F0F0Fu) | h0);
                    b_reg[1] = (int)((w1 & 0x0F0F0F0Fu) | h1);
                } else {
                    b_reg[0] = (int)(((w0 >> 4) & 0x0F0F0F0Fu) | h0);
                    b_reg[1] = (int)(((w1 >> 4) & 0x0F0F0F0Fu) | h1);
                }
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, false, b_reg, acc, false);
            }

            // Step 1: k = 16..31
            {
                const int off = 16 + k_half * 8;
                grim_iu8_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                unsigned int w0 = *(const unsigned int*)(b_qs + off);
                unsigned int w1 = *(const unsigned int*)(b_qs + off + 4);
                unsigned int h0 = ((*(const unsigned int*)(qh_ptr + off)     >> sb_idx) & 0x01010101u) << 4;
                unsigned int h1 = ((*(const unsigned int*)(qh_ptr + off + 4) >> sb_idx) & 0x01010101u) << 4;
                grim_iu8_v2i b_reg;
                if (hi == 0) {
                    b_reg[0] = (int)((w0 & 0x0F0F0F0Fu) | h0);
                    b_reg[1] = (int)((w1 & 0x0F0F0F0Fu) | h1);
                } else {
                    b_reg[0] = (int)(((w0 >> 4) & 0x0F0F0F0Fu) | h0);
                    b_reg[1] = (int)(((w1 >> 4) & 0x0F0F0F0Fu) | h1);
                }
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, false, b_reg, acc, false);
            }

            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_r = k_half * 8 + e;
                const float d_a_e = __shfl(d_a, out_r);
                const float s_a_e = __shfl(s_a, out_r);
                facc[e] += d_a_e * d_sc * (float)acc[e] - s_a_e * dmin_m;
            }
        }
    }

    if (col_ok) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_row = tile_m + k_half * 8 + e;
            if (out_row < M) {
                C[(long long)out_row * N + col] = facc[e];
            }
        }
    }
#endif
}

// RDNA4 (gfx12) INT8 WMMA m16n64 kernel for IQ4_XS weights x Q8_1 activations (0 B LDS).
// Uses signed-B WMMA (`true`) with `kvalues_iq4nl` LUT unpacked once per 16-row M-tile.
extern "C" __global__ void __launch_bounds__(128) grim_mmq_iq4xs_q81_wmma_iu8_m16n64(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    static __constant__ signed char kvals[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int lane16   = lane & 15;
    const int k_half   = lane >> 4;
    const int tile_m   = blockIdx.y * 16;
    const int tile_n   = blockIdx.x * 64 + wave * 16;
    if (tile_m >= M || tile_n >= N) return;

    const int row      = tile_m + lane16;
    const int col      = tile_n + lane16;
    const bool row_ok  = (row < M);
    const bool col_ok  = (col < N);

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long b_col_stride = (long long)n_sb * 136;
    const unsigned char* a_row_ptr = A_q81 + (long long)(row_ok ? row : tile_m) * a_row_stride;
    const unsigned char* b_col_ptr = B_iq4xs + (long long)(col_ok ? col : tile_n) * b_col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char* b_sb = b_col_ptr + (long long)sb * 136;
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const unsigned short scales_h = *(const unsigned short*)(b_sb + 2);
        const unsigned char* scales_l = b_sb + 4;
        const unsigned char* qs_ptr   = b_sb + 8;

        #pragma unroll
        for (int sb_idx = 0; sb_idx < 8; ++sb_idx) {
            const int ls = ((scales_l[sb_idx >> 1] >> (4 * (sb_idx & 1))) & 0x0F)
                         | (((scales_h >> (2 * sb_idx)) & 3) << 4);
            const float dl = d_b * (float)(ls - 32);

            const unsigned char* a_blk = a_row_ptr + (long long)(sb * 8 + sb_idx) * GRIM_Q8_1_BYTES;
            const float d_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 0)) : 0.0f;
            const unsigned char* a_qs = a_blk + 4;
            const unsigned char* b_qs = qs_ptr + sb_idx * 16;

            grim_iu8_v8i acc = {0, 0, 0, 0, 0, 0, 0, 0};

            // Read 8 packed bytes once for both low (k=0..15) and high (k=16..31) nibbles.
            const int boff = k_half * 8;
            unsigned char pb[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) pb[i] = b_qs[boff + i];

            // Step 0: k = 0..15 (low nibbles)
            {
                const int off = k_half * 8;
                grim_iu8_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                unsigned int b0 = ((unsigned int)(unsigned char)kvals[pb[0] & 0xF])
                                | ((unsigned int)(unsigned char)kvals[pb[1] & 0xF] << 8)
                                | ((unsigned int)(unsigned char)kvals[pb[2] & 0xF] << 16)
                                | ((unsigned int)(unsigned char)kvals[pb[3] & 0xF] << 24);
                unsigned int b1 = ((unsigned int)(unsigned char)kvals[pb[4] & 0xF])
                                | ((unsigned int)(unsigned char)kvals[pb[5] & 0xF] << 8)
                                | ((unsigned int)(unsigned char)kvals[pb[6] & 0xF] << 16)
                                | ((unsigned int)(unsigned char)kvals[pb[7] & 0xF] << 24);
                grim_iu8_v2i b_reg = {(int)b0, (int)b1};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, true, b_reg, acc, false);
            }

            // Step 1: k = 16..31 (high nibbles)
            {
                const int off = 16 + k_half * 8;
                grim_iu8_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                unsigned int b0 = ((unsigned int)(unsigned char)kvals[pb[0] >> 4])
                                | ((unsigned int)(unsigned char)kvals[pb[1] >> 4] << 8)
                                | ((unsigned int)(unsigned char)kvals[pb[2] >> 4] << 16)
                                | ((unsigned int)(unsigned char)kvals[pb[3] >> 4] << 24);
                unsigned int b1 = ((unsigned int)(unsigned char)kvals[pb[4] >> 4])
                                | ((unsigned int)(unsigned char)kvals[pb[5] >> 4] << 8)
                                | ((unsigned int)(unsigned char)kvals[pb[6] >> 4] << 16)
                                | ((unsigned int)(unsigned char)kvals[pb[7] >> 4] << 24);
                grim_iu8_v2i b_reg = {(int)b0, (int)b1};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, true, b_reg, acc, false);
            }

            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_r = k_half * 8 + e;
                const float d_a_e = __shfl(d_a, out_r);
                facc[e] += d_a_e * dl * (float)acc[e];
            }
        }
    }

    if (col_ok) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_row = tile_m + k_half * 8 + e;
            if (out_row < M) {
                C[(long long)out_row * N + col] = facc[e];
            }
        }
    }
#endif
}

// ---- m16n64 register-direct family (standalone slice) ----------------------
// The text between the BEGIN/END markers is a self-contained HIP slice: it
// needs only the shared device prelude and the Q8_1 geometry macros. Tests
// compile exactly this slice (plus the LDS MMQ engine's kernel for the same
// format) through `launch_from_source`, so the family is gated without the
// aggregate translation unit. Keep it free of symbols defined elsewhere in
// this file.
// M16N64_FAMILY_BEGIN
// RDNA4 (gfx12) INT8 WMMA m16n64 kernel for Q6_K weights x Q8_1 activations (0 B LDS).
// Q6_K scales every 16-wide half of a 32-weight block separately, so each K=16
// WMMA step gets its own 6-bit sub-block scale (same split as
// grim_mmq_q6k_wmma_32x64's sSc[col][2] epilogue).
// Epilogue order (bitwise with the LDS MMQ kernel): per 32-block, first half
// scale then second half scale, each `f_acc += sDa * sSc * (float)acc`, and
// the K order (superblock, 32-block, half) matches the LDS kernel's loop.
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef int grim_m16_v2i __attribute__((ext_vector_type(2)));
typedef int grim_m16_v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned int grim_m16_ld_u32(const unsigned char* p) {
    unsigned int v;
    __builtin_memcpy(&v, p, 4);
    return v;
}
#endif

extern "C" __global__ void __launch_bounds__(128) grim_mmq_q6k_q81_wmma_iu8_m16n64(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int lane16   = lane & 15;
    const int k_half   = lane >> 4;
    // Grid order: blockIdx.x = 16-row M tile, blockIdx.y = 64-column N tile,
    // so consecutive CTAs share a weight tile in cache across M tiles.
    const int tile_m   = blockIdx.x * 16;
    const int tile_n   = blockIdx.y * 64 + wave * 16;
    if (tile_m >= M || tile_n >= N) return;

    const int row      = tile_m + lane16;
    const int col      = tile_n + lane16;
    const bool row_ok  = (row < M);
    const bool col_ok  = (col < N);

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long b_col_stride = (long long)n_sb * 210;
    const unsigned char* a_row_ptr = A_q81 + (long long)(row_ok ? row : tile_m) * a_row_stride;
    const unsigned char* b_col_ptr = B_q6k + (long long)(col_ok ? col : tile_n) * b_col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char* b_sb = b_col_ptr + (long long)sb * 210;
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
        const signed char* scs = (const signed char*)(b_sb + 192);

        #pragma unroll
        for (int sb_idx = 0; sb_idx < 8; ++sb_idx) {
            const int n   = sb_idx >> 2;
            const int qtr = sb_idx & 3;
            const unsigned char* ql_p = b_sb + n * 64 + ((qtr & 1) ? 32 : 0);
            const unsigned char* qh_p = b_sb + 128 + n * 32;

            const unsigned char* a_blk = a_row_ptr + (long long)(sb * 8 + sb_idx) * GRIM_Q8_1_BYTES;
            const float d_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 0)) : 0.0f;
            const unsigned char* a_qs = a_blk + 4;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int off = h * 16 + k_half * 8;
                const float d_sc = d_b * (float)scs[n * 8 + 2 * qtr + h];
                grim_m16_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                const unsigned int ql0 = grim_m16_ld_u32(ql_p + off);
                const unsigned int ql1 = grim_m16_ld_u32(ql_p + off + 4);
                const unsigned int qh0 = grim_m16_ld_u32(qh_p + off);
                const unsigned int qh1 = grim_m16_ld_u32(qh_p + off + 4);
                unsigned int w0 = (qtr & 2) ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu);
                unsigned int w1 = (qtr & 2) ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu);
                w0 |= ((qh0 >> (2 * qtr)) & 0x03030303u) << 4;
                w1 |= ((qh1 >> (2 * qtr)) & 0x03030303u) << 4;
                // Exact borrow-free per-byte (u6 - 32) into signed i8.
                grim_m16_v2i b_reg = {
                    (int)(((w0 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u),
                    (int)(((w1 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u)
                };
                grim_m16_v8i acc = {0, 0, 0, 0, 0, 0, 0, 0};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, true, b_reg, acc, false);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int out_r = k_half * 8 + e;
                    const float sDa = __shfl(d_a, out_r);
                    facc[e] += sDa * d_sc * (float)acc[e];
                }
            }
        }
    }

    if (col_ok) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_row = tile_m + k_half * 8 + e;
            if (out_row < M) {
                C[(long long)out_row * N + col] = facc[e];
            }
        }
    }
#endif
}
// RDNA4 (gfx12) INT8 WMMA m16n64 kernel for Q3_K weights x Q8_1 activations (0 B LDS).
// Q3_K packs 3-bit magnitudes: 2 bits in qs (one code per byte, four 32-weight
// runs interleaved by shift) plus one sign-ish bit in hmask. Codes are
// `qv - (hm ? 0 : 4)` (range [-4, 3]) and the 16-wide scales come from the
// ggml 12-byte shuffle, so the sub16 epilogue applies one scale per K=16 step.
// Epilogue order (bitwise with the LDS MMQ kernel): per 32-block, first half
// scale then second half scale, each `f_acc += sDa * sSc * (float)acc`, K in
// (superblock, 32-block, half) order.
extern "C" __global__ void __launch_bounds__(128) grim_mmq_q3k_q81_wmma_iu8_m16n64(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q3k,
    float* __restrict__ C,
    int M, int N, int K)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int lane16   = lane & 15;
    const int k_half   = lane >> 4;
    // Grid order: blockIdx.x = 16-row M tile, blockIdx.y = 64-column N tile,
    // so consecutive CTAs share a weight tile in cache across M tiles.
    const int tile_m   = blockIdx.x * 16;
    const int tile_n   = blockIdx.y * 64 + wave * 16;
    if (tile_m >= M || tile_n >= N) return;

    const int row      = tile_m + lane16;
    const int col      = tile_n + lane16;
    const bool row_ok  = (row < M);
    const bool col_ok  = (col < N);

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long b_col_stride = (long long)n_sb * 110;
    const unsigned char* a_row_ptr = A_q81 + (long long)(row_ok ? row : tile_m) * a_row_stride;
    const unsigned char* b_col_ptr = B_q3k + (long long)(col_ok ? col : tile_n) * b_col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char* b_sb = b_col_ptr + (long long)sb * 110;
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 108));
        const unsigned int aux0 = grim_m16_ld_u32(b_sb + 96);
        const unsigned int aux1 = grim_m16_ld_u32(b_sb + 100);
        const unsigned int tmp  = grim_m16_ld_u32(b_sb + 104);
        const unsigned int qw0 = (aux0 & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        const unsigned int qw1 = (aux1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const unsigned int qw2 = ((aux0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        const unsigned int qw3 = ((aux1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);

        #pragma unroll
        for (int sb_idx = 0; sb_idx < 8; ++sb_idx) {
            const int n = sb_idx >> 2;
            const int j = sb_idx & 3;

            const unsigned char* a_blk = a_row_ptr + (long long)(sb * 8 + sb_idx) * GRIM_Q8_1_BYTES;
            const float d_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 0)) : 0.0f;
            const unsigned char* a_qs = a_blk + 4;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int off = h * 16 + k_half * 8;
                const int sc_idx = n * 8 + j * 2 + h;
                const unsigned int sc_word =
                    (sc_idx < 4) ? qw0 : ((sc_idx < 8) ? qw1 : ((sc_idx < 12) ? qw2 : qw3));
                const int sc_byte = (int)((sc_word >> (8 * (sc_idx & 3))) & 0xFFu);
                const float d_sc = d_b * (float)(sc_byte - 32);
                grim_m16_v2i a_reg = {
                    *(const int*)(a_qs + off),
                    *(const int*)(a_qs + off + 4)
                };
                const unsigned int qs0 = grim_m16_ld_u32(b_sb + 32 + n * 32 + h * 16 + k_half * 8);
                const unsigned int qs1 = grim_m16_ld_u32(b_sb + 32 + n * 32 + h * 16 + k_half * 8 + 4);
                const unsigned int hm0 = grim_m16_ld_u32(b_sb + h * 16 + k_half * 8);
                const unsigned int hm1 = grim_m16_ld_u32(b_sb + h * 16 + k_half * 8 + 4);
                const unsigned int x0 = ((qs0 >> (2 * j)) & 0x03030303u)
                    | (((hm0 >> (j + n * 4)) & 0x01010101u) << 2);
                const unsigned int x1 = ((qs1 >> (2 * j)) & 0x03030303u)
                    | (((hm1 >> (j + n * 4)) & 0x01010101u) << 2);
                // Exact per-byte (x - 4), x in 0..7, into signed i8.
                grim_m16_v2i b_reg = {
                    (int)((((x0 + 0x04040404u) & 0x07070707u)
                           ^ (((~x0 & 0x04040404u) >> 2) * 0xF8u))),
                    (int)((((x1 + 0x04040404u) & 0x07070707u)
                           ^ (((~x1 & 0x04040404u) >> 2) * 0xF8u)))
                };
                grim_m16_v8i acc = {0, 0, 0, 0, 0, 0, 0, 0};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, true, b_reg, acc, false);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int out_r = k_half * 8 + e;
                    const float sDa = __shfl(d_a, out_r);
                    facc[e] += sDa * d_sc * (float)acc[e];
                }
            }
        }
    }

    if (col_ok) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_row = tile_m + k_half * 8 + e;
            if (out_row < M) {
                C[(long long)out_row * N + col] = facc[e];
            }
        }
    }
#endif
}
__device__ __forceinline__ unsigned int grim_m16_sign_apply(unsigned int g, unsigned int s4) {
    // Expand 4 sign bits to a per-byte 0xFF/0 mask, then negate selected bytes:
    // (g ^ m) + (m & 1) is exact per byte because every codebook byte is >= 1
    // (so the +1 cannot carry into the next byte).
    const unsigned int m = ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (g ^ m) + (m & 0x01010101u);
}

// RDNA4 (gfx12) INT8 WMMA m16n64 kernel for IQ3_S weights x Q8_1 activations (0 B LDS).
// One 9-bit grid index pair (8 bits qs + 1 bit qh) and one 8-bit sign byte per
// lane; the 32-wide scale `d * (1 + 2*nib)` applies once per 32-block (sub32
// epilogue).
// Epilogue order (bitwise with the LDS MMQ kernel): one
// `f_acc += sDa * sSc * (float)acc + sMin * sSa` per 32-block after both K=16
// steps (sMin is zero here, kept so the fma contraction matches), K in
// (superblock, 32-block) order.
extern "C" __global__ void __launch_bounds__(128) grim_mmq_iq3s_q81_wmma_iu8_m16n64(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3s,
    float* __restrict__ C,
    int M, int N, int K)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int lane16   = lane & 15;
    const int k_half   = lane >> 4;
    // Grid order: blockIdx.x = 16-row M tile, blockIdx.y = 64-column N tile,
    // so consecutive CTAs share a weight tile in cache across M tiles.
    const int tile_m   = blockIdx.x * 16;
    const int tile_n   = blockIdx.y * 64 + wave * 16;
    if (tile_m >= M || tile_n >= N) return;

    const int row      = tile_m + lane16;
    const int col      = tile_n + lane16;
    const bool row_ok  = (row < M);
    const bool col_ok  = (col < N);

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long b_col_stride = (long long)n_sb * 110;
    const unsigned char* a_row_ptr = A_q81 + (long long)(row_ok ? row : tile_m) * a_row_stride;
    const unsigned char* b_col_ptr = B_iq3s + (long long)(col_ok ? col : tile_n) * b_col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char* b_sb = b_col_ptr + (long long)sb * 110;
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const unsigned char* scs = b_sb + 106;

        #pragma unroll
        for (int sb_idx = 0; sb_idx < 8; ++sb_idx) {
            const int nib = (sb_idx & 1) ? (scs[sb_idx >> 1] >> 4) : (scs[sb_idx >> 1] & 0xF);
            const float d_sc = d_b * (1.0f + 2.0f * (float)nib);

            const unsigned char* a_blk = a_row_ptr + (long long)(sb * 8 + sb_idx) * GRIM_Q8_1_BYTES;
            const float d_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 0)) : 0.0f;
            const float s_a = row_ok ? fp16_to_float_device(*(const unsigned short*)(a_blk + 2)) : 0.0f;
            const unsigned char* a_qs = a_blk + 4;
            const unsigned char qh_b = b_sb[66 + sb_idx];

            grim_m16_v8i acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int l = 2 * h + k_half;
                const unsigned int signs = b_sb[74 + sb_idx * 4 + l];
                const int idx0 = b_sb[2 + sb_idx * 8 + 2 * l]
                               | (int)(((qh_b >> (2 * l)) & 1u) << 8);
                const int idx1 = b_sb[2 + sb_idx * 8 + 2 * l + 1]
                               | (int)(((qh_b >> (2 * l + 1)) & 1u) << 8);
                grim_m16_v2i a_reg = {
                    *(const int*)(a_qs + h * 16 + k_half * 8),
                    *(const int*)(a_qs + h * 16 + k_half * 8 + 4)
                };
                grim_m16_v2i b_reg = {
                    (int)grim_m16_sign_apply(IQ3S_GRID[idx0], signs & 0xFu),
                    (int)grim_m16_sign_apply(IQ3S_GRID[idx1], (signs >> 4) & 0xFu)
                };
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_reg, true, b_reg, acc, false);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_r = k_half * 8 + e;
                const float sDa = __shfl(d_a, out_r);
                const float sSa = __shfl(s_a, out_r);
                // Same expression shape as the LDS kernel's sub32 epilogue
                // (sMin is zero here) so the fma contraction is identical.
                const float sMin = 0.0f;
                facc[e] += sDa * d_sc * (float)acc[e] + sMin * sSa;
            }
        }
    }

    if (col_ok) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_row = tile_m + k_half * 8 + e;
            if (out_row < M) {
                C[(long long)out_row * N + col] = facc[e];
            }
        }
    }
#endif
}
// M16N64_FAMILY_END
// Dedicated M=1 FP32 streaming GEMV: 1 wave32 per output row, 4 waves/CTA,
// float4 coalesced non-temporal weight loads (zero MALL thrash, 128-bit/lane).
extern "C" __global__ void __launch_bounds__(128) grim_fp32_gemv_nt4_m1(
    const float* __restrict__ act,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col  = blockIdx.x * 4 + wave;
    const int row  = blockIdx.y;
    if (row >= M || col >= N) return;

    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    const grim_f32_v4* a4 = reinterpret_cast<const grim_f32_v4*>(act + (long long)row * K);
    const grim_f32_v4* w4 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)col * K);
    const int k4 = K >> 2;

    float sum = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        grim_f32_v4 av = a4[i];
        grim_f32_v4 wv = __builtin_nontemporal_load(w4 + i);
        sum = fmaf(av[0], wv[0], sum);
        sum = fmaf(av[1], wv[1], sum);
        sum = fmaf(av[2], wv[2], sum);
        sum = fmaf(av[3], wv[3], sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor(sum, off);
    }
    if (lane == 0) {
        out[(long long)row * N + col] = sum;
    }
}

// Proto A: 4 output rows per wave sharing 1 float4 activation load (4x MLP, 0 B LDS, regular loads).
extern "C" __global__ void __launch_bounds__(128) grim_fp32_gemv_4row_ilp4(
    const float* __restrict__ act,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int M, int N, int K)
{
    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = (blockIdx.x * 4 + wave) * 4;
    const int row  = blockIdx.y;
    if (row >= M || col0 >= N) return;

    const grim_f32_v4* a4 = reinterpret_cast<const grim_f32_v4*>(act + (long long)row * K);
    const int k4 = K >> 2;
    const grim_f32_v4* w0 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)col0 * K);
    const grim_f32_v4* w1 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)min(col0 + 1, N - 1) * K);
    const grim_f32_v4* w2 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)min(col0 + 2, N - 1) * K);
    const grim_f32_v4* w3 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)min(col0 + 3, N - 1) * K);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        grim_f32_v4 av = a4[i];
        grim_f32_v4 v0 = w0[i];
        grim_f32_v4 v1 = w1[i];
        grim_f32_v4 v2 = w2[i];
        grim_f32_v4 v3 = w3[i];
        s0 = fmaf(av[0], v0[0], fmaf(av[1], v0[1], fmaf(av[2], v0[2], fmaf(av[3], v0[3], s0))));
        s1 = fmaf(av[0], v1[0], fmaf(av[1], v1[1], fmaf(av[2], v1[2], fmaf(av[3], v1[3], s1))));
        s2 = fmaf(av[0], v2[0], fmaf(av[1], v2[1], fmaf(av[2], v2[2], fmaf(av[3], v2[3], s2))));
        s3 = fmaf(av[0], v3[0], fmaf(av[1], v3[1], fmaf(av[2], v3[2], fmaf(av[3], v3[3], s3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off);
        s1 += __shfl_xor(s1, off);
        s2 += __shfl_xor(s2, off);
        s3 += __shfl_xor(s3, off);
    }
    if (lane == 0) {
        out[(long long)row * N + col0] = s0;
        if (col0 + 1 < N) out[(long long)row * N + col0 + 1] = s1;
        if (col0 + 2 < N) out[(long long)row * N + col0 + 2] = s2;
        if (col0 + 3 < N) out[(long long)row * N + col0 + 3] = s3;
    }
}

// Proto B: 8 output rows per wave sharing 1 float4 activation load (8x MLP, 0 B LDS).
extern "C" __global__ void __launch_bounds__(64) grim_fp32_gemv_8row_ilp4(
    const float* __restrict__ act,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int M, int N, int K)
{
    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = (blockIdx.x * 2 + wave) * 8;
    const int row  = blockIdx.y;
    if (row >= M || col0 >= N) return;

    const grim_f32_v4* a4 = reinterpret_cast<const grim_f32_v4*>(act + (long long)row * K);
    const int k4 = K >> 2;
    const grim_f32_v4* wp[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        wp[r] = reinterpret_cast<const grim_f32_v4*>(weight + (long long)min(col0 + r, N - 1) * K);
    }

    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = lane; i < k4; i += 32) {
        grim_f32_v4 av = a4[i];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            grim_f32_v4 v = wp[r][i];
            s[r] = fmaf(av[0], v[0], fmaf(av[1], v[1], fmaf(av[2], v[2], fmaf(av[3], v[3], s[r]))));
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s[r] += __shfl_xor(s[r], off);
        if (lane == 0 && col0 + r < N) out[(long long)row * N + col0 + r] = s[r];
    }
}

// Proto C: 4 output rows per wave + 2x K-unroll (8 float4 loads/iter) + non-temporal weight loads.
extern "C" __global__ void __launch_bounds__(128) grim_fp32_gemv_4row_nt_unroll2(
    const float* __restrict__ act,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int M, int N, int K)
{
    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = (blockIdx.x * 4 + wave) * 4;
    const int row  = blockIdx.y;
    if (row >= M || col0 >= N) return;

    const grim_f32_v4* a4 = reinterpret_cast<const grim_f32_v4*>(act + (long long)row * K);
    const int k4 = K >> 2;
    const grim_f32_v4* w0 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)col0 * K);
    const grim_f32_v4* w1 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)min(col0 + 1, N - 1) * K);
    const grim_f32_v4* w2 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)min(col0 + 2, N - 1) * K);
    const grim_f32_v4* w3 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)min(col0 + 3, N - 1) * K);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = lane;
    for (; i + 32 < k4; i += 64) {
        grim_f32_v4 av0 = a4[i];
        grim_f32_v4 av1 = a4[i + 32];
        grim_f32_v4 v0a = __builtin_nontemporal_load(w0 + i);
        grim_f32_v4 v1a = __builtin_nontemporal_load(w1 + i);
        grim_f32_v4 v2a = __builtin_nontemporal_load(w2 + i);
        grim_f32_v4 v3a = __builtin_nontemporal_load(w3 + i);
        grim_f32_v4 v0b = __builtin_nontemporal_load(w0 + i + 32);
        grim_f32_v4 v1b = __builtin_nontemporal_load(w1 + i + 32);
        grim_f32_v4 v2b = __builtin_nontemporal_load(w2 + i + 32);
        grim_f32_v4 v3b = __builtin_nontemporal_load(w3 + i + 32);
        s0 = fmaf(av0[0], v0a[0], fmaf(av0[1], v0a[1], fmaf(av0[2], v0a[2], fmaf(av0[3], v0a[3], s0))));
        s1 = fmaf(av0[0], v1a[0], fmaf(av0[1], v1a[1], fmaf(av0[2], v1a[2], fmaf(av0[3], v1a[3], s1))));
        s2 = fmaf(av0[0], v2a[0], fmaf(av0[1], v2a[1], fmaf(av0[2], v2a[2], fmaf(av0[3], v2a[3], s2))));
        s3 = fmaf(av0[0], v3a[0], fmaf(av0[1], v3a[1], fmaf(av0[2], v3a[2], fmaf(av0[3], v3a[3], s3))));
        s0 = fmaf(av1[0], v0b[0], fmaf(av1[1], v0b[1], fmaf(av1[2], v0b[2], fmaf(av1[3], v0b[3], s0))));
        s1 = fmaf(av1[0], v1b[0], fmaf(av1[1], v1b[1], fmaf(av1[2], v1b[2], fmaf(av1[3], v1b[3], s1))));
        s2 = fmaf(av1[0], v2b[0], fmaf(av1[1], v2b[1], fmaf(av1[2], v2b[2], fmaf(av1[3], v2b[3], s2))));
        s3 = fmaf(av1[0], v3b[0], fmaf(av1[1], v3b[1], fmaf(av1[2], v3b[2], fmaf(av1[3], v3b[3], s3))));
    }
    for (; i < k4; i += 32) {
        grim_f32_v4 av = a4[i];
        grim_f32_v4 v0 = __builtin_nontemporal_load(w0 + i);
        grim_f32_v4 v1 = __builtin_nontemporal_load(w1 + i);
        grim_f32_v4 v2 = __builtin_nontemporal_load(w2 + i);
        grim_f32_v4 v3 = __builtin_nontemporal_load(w3 + i);
        s0 = fmaf(av[0], v0[0], fmaf(av[1], v0[1], fmaf(av[2], v0[2], fmaf(av[3], v0[3], s0))));
        s1 = fmaf(av[0], v1[0], fmaf(av[1], v1[1], fmaf(av[2], v1[2], fmaf(av[3], v1[3], s1))));
        s2 = fmaf(av[0], v2[0], fmaf(av[1], v2[1], fmaf(av[2], v2[2], fmaf(av[3], v2[3], s2))));
        s3 = fmaf(av[0], v3[0], fmaf(av[1], v3[1], fmaf(av[2], v3[2], fmaf(av[3], v3[3], s3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off);
        s1 += __shfl_xor(s1, off);
        s2 += __shfl_xor(s2, off);
        s3 += __shfl_xor(s3, off);
    }
    if (lane == 0) {
        out[(long long)row * N + col0] = s0;
        if (col0 + 1 < N) out[(long long)row * N + col0 + 1] = s1;
        if (col0 + 2 < N) out[(long long)row * N + col0 + 2] = s2;
        if (col0 + 3 < N) out[(long long)row * N + col0 + 3] = s3;
    }
}

// Proto D: 4 waves (128 threads) cooperating on 1 output row (max DRAM channel parallelism).
extern "C" __global__ void __launch_bounds__(128) grim_fp32_gemv_4wave_1row(
    const float* __restrict__ act,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int M, int N, int K)
{
    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    __shared__ float smem[4];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col  = blockIdx.x;
    const int row  = blockIdx.y;
    if (row >= M || col >= N) return;

    const grim_f32_v4* a4 = reinterpret_cast<const grim_f32_v4*>(act + (long long)row * K);
    const grim_f32_v4* w4 = reinterpret_cast<const grim_f32_v4*>(weight + (long long)col * K);
    const int k4 = K >> 2;

    float sum = 0.0f;
    for (int i = tid; i < k4; i += 128) {
        grim_f32_v4 av = a4[i];
        grim_f32_v4 wv = w4[i];
        sum = fmaf(av[0], wv[0], fmaf(av[1], wv[1], fmaf(av[2], wv[2], fmaf(av[3], wv[3], sum))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) smem[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        out[(long long)row * N + col] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// 4-wave-per-row (128 threads/CTA, 16 B LDS) cold-DRAM M=1 dot4 GEMV for Q4_K x Q8_1.
// Each wave strides super-blocks `sb = wave; sb < n_sb; sb += 4`; 32 lanes process 8 weights/lane.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q4k_q81_gemv_4wave_1row(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float smem[4];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col  = blockIdx.x;
    const int row  = blockIdx.y;
    if (row >= M || col >= N) return;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / 32) * 36;
    const unsigned char* b_col = B_q4k + (long long)col * n_sb * 144;

    const int sb_idx = lane >> 2;      // 0..7 (which 32-weight sub-block)
    const int q4_off = (lane & 3) * 8; // 0, 8, 16, 24 (8 weights per lane)
    const int ch     = sb_idx >> 1;
    const int hi     = sb_idx & 1;

    float sum = 0.0f;
    for (int sb = wave; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 144;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qs_ptr = b_sb + 16;

        int sc_i, m_i;
        if (sb_idx < 4) {
            sc_i = sc_ptr[sb_idx] & 63;
            m_i  = sc_ptr[sb_idx + 4] & 63;
        } else {
            sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
            m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
        }

        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
        const int a0 = *(const int*)(a_blk + 4 + q4_off);
        const int a1 = *(const int*)(a_blk + 4 + q4_off + 4);

        const unsigned char* b_qs = qs_ptr + ch * 32 + q4_off;
        unsigned int w0 = *(const unsigned int*)(b_qs);
        unsigned int w1 = *(const unsigned int*)(b_qs + 4);
        int q0 = (int)(hi == 0 ? (w0 & 0x0F0F0F0Fu) : ((w0 >> 4) & 0x0F0F0F0Fu));
        int q1 = (int)(hi == 0 ? (w1 & 0x0F0F0F0Fu) : ((w1 >> 4) & 0x0F0F0F0Fu));

        int dot = __builtin_amdgcn_sudot4(true, a0, true, q0, __builtin_amdgcn_sudot4(true, a1, true, q1, 0, false), false);
        sum += d_a * (d_b * (float)sc_i) * (float)dot;
        if ((lane & 3) == 0) {
            sum -= s_a * (dmin_b * (float)m_i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) smem[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        C[(long long)row * N + col] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// 4-wave-per-row (128 threads/CTA, 16 B LDS) cold-DRAM M=1 dot4 GEMV for Q5_K x Q8_1.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q5k_q81_gemv_4wave_1row(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float smem[4];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col  = blockIdx.x;
    const int row  = blockIdx.y;
    if (row >= M || col >= N) return;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / 32) * 36;
    const unsigned char* b_col = B_q5k + (long long)col * n_sb * 176;

    const int sb_idx = lane >> 2;
    const int q4_off = (lane & 3) * 8;
    const int ch     = sb_idx >> 1;
    const int hi     = sb_idx & 1;

    float sum = 0.0f;
    for (int sb = wave; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 176;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qh_ptr = b_sb + 16;
        const unsigned char* qs_ptr = b_sb + 48;

        int sc_i, m_i;
        if (sb_idx < 4) {
            sc_i = sc_ptr[sb_idx] & 63;
            m_i  = sc_ptr[sb_idx + 4] & 63;
        } else {
            sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
            m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
        }

        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
        const int a0 = *(const int*)(a_blk + 4 + q4_off);
        const int a1 = *(const int*)(a_blk + 4 + q4_off + 4);

        const unsigned char* b_qs = qs_ptr + ch * 32 + q4_off;
        unsigned int w0 = *(const unsigned int*)(b_qs);
        unsigned int w1 = *(const unsigned int*)(b_qs + 4);
        unsigned int h0 = ((*(const unsigned int*)(qh_ptr + q4_off)     >> sb_idx) & 0x01010101u) << 4;
        unsigned int h1 = ((*(const unsigned int*)(qh_ptr + q4_off + 4) >> sb_idx) & 0x01010101u) << 4;
        int q0 = (int)((hi == 0 ? (w0 & 0x0F0F0F0Fu) : ((w0 >> 4) & 0x0F0F0F0Fu)) | h0);
        int q1 = (int)((hi == 0 ? (w1 & 0x0F0F0F0Fu) : ((w1 >> 4) & 0x0F0F0F0Fu)) | h1);

        int dot = __builtin_amdgcn_sudot4(true, a0, true, q0, __builtin_amdgcn_sudot4(true, a1, true, q1, 0, false), false);
        sum += d_a * (d_b * (float)sc_i) * (float)dot;
        if ((lane & 3) == 0) {
            sum -= s_a * (dmin_b * (float)m_i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) smem[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        C[(long long)row * N + col] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// 4-wave-per-row (128 threads/CTA, 16 B LDS) cold-DRAM M=1 dot4 GEMV for IQ4_XS x Q8_1.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq4xs_q81_gemv_4wave_1row(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    static __constant__ signed char kvals[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    __shared__ float smem[4];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col  = blockIdx.x;
    const int row  = blockIdx.y;
    if (row >= M || col >= N) return;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / 32) * 36;
    const unsigned char* b_col = B_iq4xs + (long long)col * n_sb * 136;

    const int sb_idx = lane >> 2;      // 0..7
    const int sub_l  = lane & 3;       // 0..3 -> 0,1 = low nibbles (k=0..15), 2,3 = high nibbles (k=16..31)
    const int is_hi  = sub_l >> 1;
    const int boff   = (sub_l & 1) * 8;
    const int aoff   = sub_l * 8;

    float sum = 0.0f;
    for (int sb = wave; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 136;
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const unsigned short scales_h = *(const unsigned short*)(b_sb + 2);
        const unsigned char* scales_l = b_sb + 4;
        const unsigned char* qs_ptr   = b_sb + 8;

        const int ls = ((scales_l[sb_idx >> 1] >> (4 * (sb_idx & 1))) & 0x0F)
                     | (((scales_h >> (2 * sb_idx)) & 3) << 4);
        const float dl = d_b * (float)(ls - 32);

        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const int a0 = *(const int*)(a_blk + 4 + aoff);
        const int a1 = *(const int*)(a_blk + 4 + aoff + 4);

        const unsigned char* b_qs = qs_ptr + sb_idx * 16 + boff;
        unsigned int q0 = 0, q1 = 0;
        if (is_hi == 0) {
            q0 = ((unsigned int)(unsigned char)kvals[b_qs[0] & 0xF])
               | ((unsigned int)(unsigned char)kvals[b_qs[1] & 0xF] << 8)
               | ((unsigned int)(unsigned char)kvals[b_qs[2] & 0xF] << 16)
               | ((unsigned int)(unsigned char)kvals[b_qs[3] & 0xF] << 24);
            q1 = ((unsigned int)(unsigned char)kvals[b_qs[4] & 0xF])
               | ((unsigned int)(unsigned char)kvals[b_qs[5] & 0xF] << 8)
               | ((unsigned int)(unsigned char)kvals[b_qs[6] & 0xF] << 16)
               | ((unsigned int)(unsigned char)kvals[b_qs[7] & 0xF] << 24);
        } else {
            q0 = ((unsigned int)(unsigned char)kvals[b_qs[0] >> 4])
               | ((unsigned int)(unsigned char)kvals[b_qs[1] >> 4] << 8)
               | ((unsigned int)(unsigned char)kvals[b_qs[2] >> 4] << 16)
               | ((unsigned int)(unsigned char)kvals[b_qs[3] >> 4] << 24);
            q1 = ((unsigned int)(unsigned char)kvals[b_qs[4] >> 4])
               | ((unsigned int)(unsigned char)kvals[b_qs[5] >> 4] << 8)
               | ((unsigned int)(unsigned char)kvals[b_qs[6] >> 4] << 16)
               | ((unsigned int)(unsigned char)kvals[b_qs[7] >> 4] << 24);
        }

        int dot = __builtin_amdgcn_sudot4(true, a0, true, (int)q0, __builtin_amdgcn_sudot4(true, a1, true, (int)q1, 0, false), false);
        sum += d_a * dl * (float)dot;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) smem[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        C[(long long)row * N + col] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// 4 independent rows/CTA (128 threads/CTA, 0 B LDS, zero __syncthreads()) + 128-bit (uint4)
// coalesced super-block loads: 8 lanes/super-block x 4 super-blocks in parallel per wave.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q4k_q81_gemv_4row_u4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    const int row    = blockIdx.y;
    if (row >= M || col >= N) return;

    const int n_sb   = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / 32) * 36;
    const unsigned char* b_col = B_q4k + (long long)col * n_sb * 144;

    const int sb_g   = lane >> 3; // 0..3 (4 super-blocks in parallel per wave)
    const int sb_idx = lane & 7;  // 0..7 (32-weight sub-block)
    const int ch     = sb_idx >> 1;
    const int hi     = sb_idx & 1;

    float sum = 0.0f;
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 144;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qs_ptr = b_sb + 16;

        int sc_i, m_i;
        if (sb_idx < 4) {
            sc_i = sc_ptr[sb_idx] & 63;
            m_i  = sc_ptr[sb_idx + 4] & 63;
        } else {
            sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
            m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
        }

        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
        const uint4 a_lo = *(const uint4*)(a_blk + 4);
        const uint4 a_hi = *(const uint4*)(a_blk + 20);

        const unsigned char* b_qs = qs_ptr + ch * 32;
        const uint4 w_lo = *(const uint4*)(b_qs);
        const uint4 w_hi = *(const uint4*)(b_qs + 16);

        int dot = 0;
        if (hi == 0) {
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, (int)(w_lo.x & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, (int)(w_lo.y & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, (int)(w_lo.z & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, (int)(w_lo.w & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, (int)(w_hi.x & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, (int)(w_hi.y & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, (int)(w_hi.z & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, (int)(w_hi.w & 0x0F0F0F0Fu), dot, false);
        } else {
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, (int)((w_lo.x >> 4) & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, (int)((w_lo.y >> 4) & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, (int)((w_lo.z >> 4) & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, (int)((w_lo.w >> 4) & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, (int)((w_hi.x >> 4) & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, (int)((w_hi.y >> 4) & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, (int)((w_hi.z >> 4) & 0x0F0F0F0Fu), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, (int)((w_hi.w >> 4) & 0x0F0F0F0Fu), dot, false);
        }
        sum += d_a * (d_b * (float)sc_i) * (float)dot - s_a * (dmin_b * (float)m_i);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) C[(long long)row * N + col] = sum;
}


// 4 independent rows/CTA (128 threads/CTA, 0 B LDS, zero __syncthreads()) + uint4 loads for Q5_K.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q5k_q81_gemv_4row_u4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    const int row    = blockIdx.y;
    if (row >= M || col >= N) return;

    const int n_sb   = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / 32) * 36;
    const unsigned char* b_col = B_q5k + (long long)col * n_sb * 176;

    const int sb_g   = lane >> 3;
    const int sb_idx = lane & 7;
    const int ch     = sb_idx >> 1;
    const int hi     = sb_idx & 1;

    float sum = 0.0f;
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 176;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qh_ptr = b_sb + 16;
        const unsigned char* qs_ptr = b_sb + 48;

        int sc_i, m_i;
        if (sb_idx < 4) {
            sc_i = sc_ptr[sb_idx] & 63;
            m_i  = sc_ptr[sb_idx + 4] & 63;
        } else {
            sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
            m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
        }

        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
        const uint4 a_lo = *(const uint4*)(a_blk + 4);
        const uint4 a_hi = *(const uint4*)(a_blk + 20);

        const unsigned char* b_qs = qs_ptr + ch * 32;
        const uint4 w_lo = *(const uint4*)(b_qs);
        const uint4 w_hi = *(const uint4*)(b_qs + 16);
        const uint4 h_lo = *(const uint4*)(qh_ptr);
        const uint4 h_hi = *(const uint4*)(qh_ptr + 16);

        int dot = 0;
        if (hi == 0) {
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, (int)((w_lo.x & 0x0F0F0F0Fu) | (((h_lo.x >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, (int)((w_lo.y & 0x0F0F0F0Fu) | (((h_lo.y >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, (int)((w_lo.z & 0x0F0F0F0Fu) | (((h_lo.z >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, (int)((w_lo.w & 0x0F0F0F0Fu) | (((h_lo.w >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, (int)((w_hi.x & 0x0F0F0F0Fu) | (((h_hi.x >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, (int)((w_hi.y & 0x0F0F0F0Fu) | (((h_hi.y >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, (int)((w_hi.z & 0x0F0F0F0Fu) | (((h_hi.z >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, (int)((w_hi.w & 0x0F0F0F0Fu) | (((h_hi.w >> sb_idx) & 0x01010101u) << 4)), dot, false);
        } else {
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, (int)(((w_lo.x >> 4) & 0x0F0F0F0Fu) | (((h_lo.x >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, (int)(((w_lo.y >> 4) & 0x0F0F0F0Fu) | (((h_lo.y >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, (int)(((w_lo.z >> 4) & 0x0F0F0F0Fu) | (((h_lo.z >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, (int)(((w_lo.w >> 4) & 0x0F0F0F0Fu) | (((h_lo.w >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, (int)(((w_hi.x >> 4) & 0x0F0F0F0Fu) | (((h_hi.x >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, (int)(((w_hi.y >> 4) & 0x0F0F0F0Fu) | (((h_hi.y >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, (int)(((w_hi.z >> 4) & 0x0F0F0F0Fu) | (((h_hi.z >> sb_idx) & 0x01010101u) << 4)), dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, (int)(((w_hi.w >> 4) & 0x0F0F0F0Fu) | (((h_hi.w >> sb_idx) & 0x01010101u) << 4)), dot, false);
        }
        sum += d_a * (d_b * (float)sc_i) * (float)dot - s_a * (dmin_b * (float)m_i);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) C[(long long)row * N + col] = sum;
}



// 4 independent rows/CTA (128 threads/CTA, 0 B LDS, zero __syncthreads()) + uint4 loads for IQ4_XS.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq4xs_q81_gemv_4row_u4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    static __constant__ signed char kvals[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    const int row    = blockIdx.y;
    if (row >= M || col >= N) return;

    const int n_sb   = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / 32) * 36;
    const unsigned char* b_col = B_iq4xs + (long long)col * n_sb * 136;

    const int sb_g   = lane >> 3;
    const int sb_idx = lane & 7;

    float sum = 0.0f;
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 136;
        const uint2 hdr = *(const uint2*)b_sb;
        const float d_b = fp16_to_float_device((unsigned short)(hdr.x & 0xFFFFu));
        const unsigned int scales_h = hdr.x >> 16;
        const unsigned int scales_l = hdr.y;

        const int ls = (int)((scales_l >> (4 * sb_idx)) & 0x0Fu)
                     | (int)(((scales_h >> (2 * sb_idx)) & 3u) << 4);
        const float dl = d_b * (float)(ls - 32);

        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const uint4 a_lo = *(const uint4*)(a_blk + 4);
        const uint4 a_hi = *(const uint4*)(a_blk + 20);

        const unsigned char* b_qs = b_sb + 8 + sb_idx * 16;
        const uint2 bq01 = *(const uint2*)(b_qs + 0);
        const uint2 bq23 = *(const uint2*)(b_qs + 8);
        const unsigned int w0 = bq01.x, w1 = bq01.y, w2 = bq23.x, w3 = bq23.y;
        int dot = 0;
        // Low nibbles (k=0..15)
        {
            unsigned int q0 = ((unsigned int)(unsigned char)kvals[w0 & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w0 >> 8) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w0 >> 16) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w0 >> 24) & 0xFu] << 24);
            unsigned int q1 = ((unsigned int)(unsigned char)kvals[w1 & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w1 >> 8) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w1 >> 16) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w1 >> 24) & 0xFu] << 24);
            unsigned int q2 = ((unsigned int)(unsigned char)kvals[w2 & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w2 >> 8) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w2 >> 16) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w2 >> 24) & 0xFu] << 24);
            unsigned int q3 = ((unsigned int)(unsigned char)kvals[w3 & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w3 >> 8) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w3 >> 16) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w3 >> 24) & 0xFu] << 24);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, (int)q0, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, (int)q1, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, (int)q2, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, (int)q3, dot, false);
        }
        // High nibbles (k=16..31)
        {
            unsigned int q0 = ((unsigned int)(unsigned char)kvals[(w0 >> 4) & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w0 >> 12) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w0 >> 20) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w0 >> 28) & 0xFu] << 24);
            unsigned int q1 = ((unsigned int)(unsigned char)kvals[(w1 >> 4) & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w1 >> 12) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w1 >> 20) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w1 >> 28) & 0xFu] << 24);
            unsigned int q2 = ((unsigned int)(unsigned char)kvals[(w2 >> 4) & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w2 >> 12) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w2 >> 20) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w2 >> 28) & 0xFu] << 24);
            unsigned int q3 = ((unsigned int)(unsigned char)kvals[(w3 >> 4) & 0xFu])
                            | ((unsigned int)(unsigned char)kvals[(w3 >> 12) & 0xFu] << 8)
                            | ((unsigned int)(unsigned char)kvals[(w3 >> 20) & 0xFu] << 16)
                            | ((unsigned int)(unsigned char)kvals[(w3 >> 28) & 0xFu] << 24);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, (int)q0, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, (int)q1, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, (int)q2, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, (int)q3, dot, false);
        }
        sum += d_a * dl * (float)dot;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) C[(long long)row * N + col] = sum;
}



// 4 independent rows/CTA (128 threads/CTA, 0 B LDS, zero __syncthreads()) + uint4 loads for Q6_K.
// Accelerates Q6_K lm_head (248K x 5120) and Q6_K down_proj/v_proj on cold DRAM.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q6k_q81_gemv_4row_u4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    const int row    = blockIdx.y;
    if (row >= M || col >= N) return;

    const int n_sb   = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / 32) * 36;
    const unsigned char* b_col = B_q6k + (long long)col * n_sb * 210;

    const int sb_g     = lane >> 3;         // 0..3
    const int sb_idx   = lane & 7;          // 0..7 (32-weight Q8_1 block)
    const int half     = sb_idx >> 2;       // 0 or 1
    const int quad     = sb_idx & 3;        // 0..3
    const int ql_off   = half * 64 + ((quad & 1) ? 32 : 0);
    const int hi_nib   = (quad >= 2) ? 1 : 0;
    const int qh_shift = quad * 2;
    const int sc_base  = half * 8 + quad * 2;

    float sum = 0.0f;
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 210;
        const unsigned char* ql_p = b_sb + ql_off;
        const unsigned char* qh_p = b_sb + 128 + half * 32;
        const signed char*   sc_p = (const signed char*)(b_sb + 192);
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));

        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const uint4 a_lo = *(const uint4*)(a_blk + 4);
        const uint4 a_hi = *(const uint4*)(a_blk + 20);

        // Unaligned-safe 4x u32 loads (210 B stride is 2-byte aligned).
        unsigned int ql0[4], ql1[4], qh0[4], qh1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* p0 = ql_p + i * 4;
            const unsigned char* p1 = ql_p + 16 + i * 4;
            const unsigned char* h0 = qh_p + i * 4;
            const unsigned char* h1 = qh_p + 16 + i * 4;
            ql0[i] = (unsigned int)p0[0] | ((unsigned int)p0[1] << 8) | ((unsigned int)p0[2] << 16) | ((unsigned int)p0[3] << 24);
            ql1[i] = (unsigned int)p1[0] | ((unsigned int)p1[1] << 8) | ((unsigned int)p1[2] << 16) | ((unsigned int)p1[3] << 24);
            qh0[i] = (unsigned int)h0[0] | ((unsigned int)h0[1] << 8) | ((unsigned int)h0[2] << 16) | ((unsigned int)h0[3] << 24);
            qh1[i] = (unsigned int)h1[0] | ((unsigned int)h1[1] << 8) | ((unsigned int)h1[2] << 16) | ((unsigned int)h1[3] << 24);
        }

        auto unpack_q6 = [&](unsigned int ql_w, unsigned int qh_w) -> int {
            unsigned int lo = hi_nib ? ((ql_w >> 4) & 0x0F0F0F0Fu) : (ql_w & 0x0F0F0F0Fu);
            unsigned int hi = ((qh_w >> qh_shift) & 0x03030303u) << 4;
            unsigned int u6 = lo | hi;
            // Exact borrow-free per-byte (u6 - 32) into signed i8:
            return (int)(((u6 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        };

        int dot0 = 0;
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, unpack_q6(ql0[0], qh0[0]), dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, unpack_q6(ql0[1], qh0[1]), dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, unpack_q6(ql0[2], qh0[2]), dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, unpack_q6(ql0[3], qh0[3]), dot0, false);

        int dot1 = 0;
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, unpack_q6(ql1[0], qh1[0]), dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, unpack_q6(ql1[1], qh1[1]), dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, unpack_q6(ql1[2], qh1[2]), dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, unpack_q6(ql1[3], qh1[3]), dot1, false);

        sum += d_a * d_b * ((float)sc_p[sc_base] * (float)dot0 + (float)sc_p[sc_base + 1] * (float)dot1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) C[(long long)row * N + col] = sum;
}



// Multi-row (M=2..8) 4row_u4 for Q4_K: loads each 144 B weight super-block ONCE and reuses it
// across all M activation rows in registers (1x DRAM weight traffic for MTP verify M=2..5!).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q4k_q81_gemv_4row_u4_multi(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N) return;

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_q4k + (long long)col * n_sb * 144;

    const int sb_g   = lane >> 3;
    const int sb_idx = lane & 7;
    const int ch     = sb_idx >> 1;
    const int hi     = sb_idx & 1;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 144;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qs_ptr = b_sb + 16;

        int sc_i, m_i;
        if (sb_idx < 4) {
            sc_i = sc_ptr[sb_idx] & 63;
            m_i  = sc_ptr[sb_idx + 4] & 63;
        } else {
            sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
            m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
        }
        const float d_sc   = d_b * (float)sc_i;
        const float dmin_m = dmin_b * (float)m_i;

        const unsigned char* b_qs = qs_ptr + ch * 32;
        const uint4 w_lo = *(const uint4*)(b_qs);
        const uint4 w_hi = *(const uint4*)(b_qs + 16);
        int q[8];
        if (hi == 0) {
            q[0] = (int)(w_lo.x & 0x0F0F0F0Fu); q[1] = (int)(w_lo.y & 0x0F0F0F0Fu);
            q[2] = (int)(w_lo.z & 0x0F0F0F0Fu); q[3] = (int)(w_lo.w & 0x0F0F0F0Fu);
            q[4] = (int)(w_hi.x & 0x0F0F0F0Fu); q[5] = (int)(w_hi.y & 0x0F0F0F0Fu);
            q[6] = (int)(w_hi.z & 0x0F0F0F0Fu); q[7] = (int)(w_hi.w & 0x0F0F0F0Fu);
        } else {
            q[0] = (int)((w_lo.x >> 4) & 0x0F0F0F0Fu); q[1] = (int)((w_lo.y >> 4) & 0x0F0F0F0Fu);
            q[2] = (int)((w_lo.z >> 4) & 0x0F0F0F0Fu); q[3] = (int)((w_lo.w >> 4) & 0x0F0F0F0Fu);
            q[4] = (int)((w_hi.x >> 4) & 0x0F0F0F0Fu); q[5] = (int)((w_hi.y >> 4) & 0x0F0F0F0Fu);
            q[6] = (int)((w_hi.z >> 4) & 0x0F0F0F0Fu); q[7] = (int)((w_hi.w >> 4) & 0x0F0F0F0Fu);
        }

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        for (int r = 0; r < M; ++r) {
            const unsigned char* a_blk = A_q81 + (long long)r * a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot = 0;
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q[0], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q[1], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q[2], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q[3], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q[4], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q[5], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q[6], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q[7], dot, false);
            sum[r] += d_a * d_sc * (float)dot - s_a * dmin_m;
        }
    }
    for (int r = 0; r < M; ++r) {
        float s = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[(long long)r * N + col] = s;
    }
}

// Multi-row (M=2..8) 4row_u4 for Q5_K: 1x DRAM weight load reused across all M rows.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q5k_q81_gemv_4row_u4_multi(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N) return;

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_q5k + (long long)col * n_sb * 176;

    const int sb_g   = lane >> 3;
    const int sb_idx = lane & 7;
    const int ch     = sb_idx >> 1;
    const int hi     = sb_idx & 1;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 176;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qh_ptr = b_sb + 16;
        const unsigned char* qs_ptr = b_sb + 48;

        int sc_i, m_i;
        if (sb_idx < 4) {
            sc_i = sc_ptr[sb_idx] & 63;
            m_i  = sc_ptr[sb_idx + 4] & 63;
        } else {
            sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
            m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
        }
        const float d_sc   = d_b * (float)sc_i;
        const float dmin_m = dmin_b * (float)m_i;

        const unsigned char* b_qs = qs_ptr + ch * 32;
        const uint4 w_lo = *(const uint4*)(b_qs);
        const uint4 w_hi = *(const uint4*)(b_qs + 16);
        const uint4 h_lo = *(const uint4*)(qh_ptr);
        const uint4 h_hi = *(const uint4*)(qh_ptr + 16);
        int q[8];
        if (hi == 0) {
            q[0] = (int)((w_lo.x & 0x0F0F0F0Fu) | (((h_lo.x >> sb_idx) & 0x01010101u) << 4));
            q[1] = (int)((w_lo.y & 0x0F0F0F0Fu) | (((h_lo.y >> sb_idx) & 0x01010101u) << 4));
            q[2] = (int)((w_lo.z & 0x0F0F0F0Fu) | (((h_lo.z >> sb_idx) & 0x01010101u) << 4));
            q[3] = (int)((w_lo.w & 0x0F0F0F0Fu) | (((h_lo.w >> sb_idx) & 0x01010101u) << 4));
            q[4] = (int)((w_hi.x & 0x0F0F0F0Fu) | (((h_hi.x >> sb_idx) & 0x01010101u) << 4));
            q[5] = (int)((w_hi.y & 0x0F0F0F0Fu) | (((h_hi.y >> sb_idx) & 0x01010101u) << 4));
            q[6] = (int)((w_hi.z & 0x0F0F0F0Fu) | (((h_hi.z >> sb_idx) & 0x01010101u) << 4));
            q[7] = (int)((w_hi.w & 0x0F0F0F0Fu) | (((h_hi.w >> sb_idx) & 0x01010101u) << 4));
        } else {
            q[0] = (int)(((w_lo.x >> 4) & 0x0F0F0F0Fu) | (((h_lo.x >> sb_idx) & 0x01010101u) << 4));
            q[1] = (int)(((w_lo.y >> 4) & 0x0F0F0F0Fu) | (((h_lo.y >> sb_idx) & 0x01010101u) << 4));
            q[2] = (int)(((w_lo.z >> 4) & 0x0F0F0F0Fu) | (((h_lo.z >> sb_idx) & 0x01010101u) << 4));
            q[3] = (int)(((w_lo.w >> 4) & 0x0F0F0F0Fu) | (((h_lo.w >> sb_idx) & 0x01010101u) << 4));
            q[4] = (int)(((w_hi.x >> 4) & 0x0F0F0F0Fu) | (((h_hi.x >> sb_idx) & 0x01010101u) << 4));
            q[5] = (int)(((w_hi.y >> 4) & 0x0F0F0F0Fu) | (((h_hi.y >> sb_idx) & 0x01010101u) << 4));
            q[6] = (int)(((w_hi.z >> 4) & 0x0F0F0F0Fu) | (((h_hi.z >> sb_idx) & 0x01010101u) << 4));
            q[7] = (int)(((w_hi.w >> 4) & 0x0F0F0F0Fu) | (((h_hi.w >> sb_idx) & 0x01010101u) << 4));
        }

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        for (int r = 0; r < M; ++r) {
            const unsigned char* a_blk = A_q81 + (long long)r * a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot = 0;
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q[0], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q[1], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q[2], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q[3], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q[4], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q[5], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q[6], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q[7], dot, false);
            // Same expression tree as the m=1 kernel (inline products,
            // not pre-rounded temps) so M=2 rows are bitwise equal.
            sum[r] += d_a * (d_b * (float)sc_i) * (float)dot - s_a * (dmin_b * (float)m_i);
        }
    }
    for (int r = 0; r < M; ++r) {
        float s = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[(long long)r * N + col] = s;
    }
}

// Multi-row (M=2..8) 4row_u4 for IQ4_XS: 1x DRAM weight + 1x LUT unpack reused across all M rows.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq4xs_q81_gemv_4row_u4_multi(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    static __constant__ signed char kvals[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N) return;

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_iq4xs + (long long)col * n_sb * 136;

    const int sb_g   = lane >> 3;
    const int sb_idx = lane & 7;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 136;
        const uint2 hdr = *(const uint2*)b_sb;
        const float d_b = fp16_to_float_device((unsigned short)(hdr.x & 0xFFFFu));
        const unsigned int scales_h = hdr.x >> 16;
        const unsigned int scales_l = hdr.y;

        const int ls = (int)((scales_l >> (4 * sb_idx)) & 0x0Fu)
                     | (int)(((scales_h >> (2 * sb_idx)) & 3u) << 4);
        const float dl = d_b * (float)(ls - 32);

        const unsigned char* b_qs = b_sb + 8 + sb_idx * 16;
        const uint2 bq01 = *(const uint2*)(b_qs + 0);
        const uint2 bq23 = *(const uint2*)(b_qs + 8);
        const unsigned int w0 = bq01.x, w1 = bq01.y, w2 = bq23.x, w3 = bq23.y;
        int q[8];
        q[0] = (int)(((unsigned int)(unsigned char)kvals[w0 & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w0 >> 8) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w0 >> 16) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w0 >> 24) & 0xFu] << 24));
        q[1] = (int)(((unsigned int)(unsigned char)kvals[w1 & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w1 >> 8) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w1 >> 16) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w1 >> 24) & 0xFu] << 24));
        q[2] = (int)(((unsigned int)(unsigned char)kvals[w2 & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w2 >> 8) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w2 >> 16) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w2 >> 24) & 0xFu] << 24));
        q[3] = (int)(((unsigned int)(unsigned char)kvals[w3 & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w3 >> 8) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w3 >> 16) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w3 >> 24) & 0xFu] << 24));
        q[4] = (int)(((unsigned int)(unsigned char)kvals[(w0 >> 4) & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w0 >> 12) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w0 >> 20) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w0 >> 28) & 0xFu] << 24));
        q[5] = (int)(((unsigned int)(unsigned char)kvals[(w1 >> 4) & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w1 >> 12) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w1 >> 20) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w1 >> 28) & 0xFu] << 24));
        q[6] = (int)(((unsigned int)(unsigned char)kvals[(w2 >> 4) & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w2 >> 12) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w2 >> 20) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w2 >> 28) & 0xFu] << 24));
        q[7] = (int)(((unsigned int)(unsigned char)kvals[(w3 >> 4) & 0xFu]) | ((unsigned int)(unsigned char)kvals[(w3 >> 12) & 0xFu] << 8) | ((unsigned int)(unsigned char)kvals[(w3 >> 20) & 0xFu] << 16) | ((unsigned int)(unsigned char)kvals[(w3 >> 28) & 0xFu] << 24));

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        for (int r = 0; r < M; ++r) {
            const unsigned char* a_blk = A_q81 + (long long)r * a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot = 0;
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q[0], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q[1], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q[2], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q[3], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q[4], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q[5], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q[6], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q[7], dot, false);
            sum[r] += d_a * dl * (float)dot;
        }
    }
    for (int r = 0; r < M; ++r) {
        float s = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[(long long)r * N + col] = s;
    }
}

// Multi-row (M=2..8) 4row_u4 for Q6_K: 1x DRAM weight load reused across all M rows (lm_head + down_proj/v_proj).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q6k_q81_gemv_4row_u4_multi(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N) return;

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_q6k + (long long)col * n_sb * 210;

    const int sb_g     = lane >> 3;
    const int sb_idx   = lane & 7;
    const int half     = sb_idx >> 2;
    const int quad     = sb_idx & 3;
    const int ql_off   = half * 64 + ((quad & 1) ? 32 : 0);
    const int hi_nib   = (quad >= 2) ? 1 : 0;
    const int qh_shift = quad * 2;
    const int sc_base  = half * 8 + quad * 2;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 210;
        const unsigned char* ql_p = b_sb + ql_off;
        const unsigned char* qh_p = b_sb + 128 + half * 32;
        const signed char*   sc_p = (const signed char*)(b_sb + 192);
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
        // RAW sub-block scales; d_b is folded in the accumulation below in
        // the exact expression tree of the m=1 kernel. Pre-scaling rounds
        // once earlier and breaks bitwise M=2-vs-2xM=1 parity.
        const float sc0 = (float)sc_p[sc_base];
        const float sc1 = (float)sc_p[sc_base + 1];

        int q0[4], q1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* p0 = ql_p + i * 4;
            const unsigned char* p1 = ql_p + 16 + i * 4;
            const unsigned char* h0 = qh_p + i * 4;
            const unsigned char* h1 = qh_p + 16 + i * 4;
            unsigned int ql0 = (unsigned int)p0[0] | ((unsigned int)p0[1] << 8) | ((unsigned int)p0[2] << 16) | ((unsigned int)p0[3] << 24);
            unsigned int ql1 = (unsigned int)p1[0] | ((unsigned int)p1[1] << 8) | ((unsigned int)p1[2] << 16) | ((unsigned int)p1[3] << 24);
            unsigned int qh0 = (unsigned int)h0[0] | ((unsigned int)h0[1] << 8) | ((unsigned int)h0[2] << 16) | ((unsigned int)h0[3] << 24);
            unsigned int qh1 = (unsigned int)h1[0] | ((unsigned int)h1[1] << 8) | ((unsigned int)h1[2] << 16) | ((unsigned int)h1[3] << 24);
            unsigned int u6_0 = (hi_nib ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu)) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
            unsigned int u6_1 = (hi_nib ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu)) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
            q0[i] = (int)(((u6_0 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            q1[i] = (int)(((u6_1 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        for (int r = 0; r < M; ++r) {
            const unsigned char* a_blk = A_q81 + (long long)r * a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot0 = 0;
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q0[0], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q0[1], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q0[2], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q0[3], dot0, false);
            int dot1 = 0;
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q1[0], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q1[1], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q1[2], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q1[3], dot1, false);
            sum[r] += d_a * d_b * (sc0 * (float)dot0 + sc1 * (float)dot1);
        }
    }
    for (int r = 0; r < M; ++r) {
        float s = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[(long long)r * N + col] = s;
    }
}

// Multi-row (M=2..8) exact f32act Q6_K GEMV (0 B LDS, zero VGPR spill, 1x DRAM weight read across M rows).
// Replaces grim_dot4_q6k_f32act_gemv_r4 on gfx12 for MTP lm_head (saves ~5.5 ms/step on M=3..5).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q6k_f32act_gemv_4row_multi(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N) return;

    const int n_sb   = K / 256;
    const unsigned char* b_col = B_q6k + (long long)col * n_sb * 210;

    const int sb_g     = lane >> 3;
    const int sb_idx   = lane & 7;
    const int half     = sb_idx >> 2;
    const int quad     = sb_idx & 3;
    const int ql_off   = half * 64 + ((quad & 1) ? 32 : 0);
    const int hi_nib   = (quad >= 2) ? 1 : 0;
    const int qh_shift = quad * 2;
    const int sc_base  = half * 8 + quad * 2;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 210;
        const unsigned char* ql_p = b_sb + ql_off;
        const unsigned char* qh_p = b_sb + 128 + half * 32;
        const signed char*   sc_p = (const signed char*)(b_sb + 192);
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
        const float sc0 = d_b * (float)sc_p[sc_base];
        const float sc1 = d_b * (float)sc_p[sc_base + 1];

        int q0[4], q1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* p0 = ql_p + i * 4;
            const unsigned char* p1 = ql_p + 16 + i * 4;
            const unsigned char* h0 = qh_p + i * 4;
            const unsigned char* h1 = qh_p + 16 + i * 4;
            unsigned int ql0 = (unsigned int)p0[0] | ((unsigned int)p0[1] << 8) | ((unsigned int)p0[2] << 16) | ((unsigned int)p0[3] << 24);
            unsigned int ql1 = (unsigned int)p1[0] | ((unsigned int)p1[1] << 8) | ((unsigned int)p1[2] << 16) | ((unsigned int)p1[3] << 24);
            unsigned int qh0 = (unsigned int)h0[0] | ((unsigned int)h0[1] << 8) | ((unsigned int)h0[2] << 16) | ((unsigned int)h0[3] << 24);
            unsigned int qh1 = (unsigned int)h1[0] | ((unsigned int)h1[1] << 8) | ((unsigned int)h1[2] << 16) | ((unsigned int)h1[3] << 24);
            unsigned int u6_0 = (hi_nib ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu)) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
            unsigned int u6_1 = (hi_nib ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu)) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
            q0[i] = (int)(((u6_0 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            q1[i] = (int)(((u6_1 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }

        const int a_off = sb * 256 + sb_idx * 32;
        for (int r = 0; r < M; ++r) {
            const float* a_ptr = act_f32 + (long long)r * K + a_off;
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 a0 = *(const float4*)(a_ptr + i * 4);
                const float4 a1 = *(const float4*)(a_ptr + 16 + i * 4);
                const unsigned int w0 = (unsigned int)q0[i];
                const unsigned int w1 = (unsigned int)q1[i];
                acc0 += a0.x * (float)(signed char)(w0 & 0xFFu)
                      + a0.y * (float)(signed char)((w0 >> 8) & 0xFFu)
                      + a0.z * (float)(signed char)((w0 >> 16) & 0xFFu)
                      + a0.w * (float)(signed char)((w0 >> 24) & 0xFFu);
                acc1 += a1.x * (float)(signed char)(w1 & 0xFFu)
                      + a1.y * (float)(signed char)((w1 >> 8) & 0xFFu)
                      + a1.z * (float)(signed char)((w1 >> 16) & 0xFFu)
                      + a1.w * (float)(signed char)((w1 >> 24) & 0xFFu);
            }
            sum[r] += sc0 * acc0 + sc1 * acc1;
        }
    }
    for (int r = 0; r < M; ++r) {
        float s = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[(long long)r * N + col] = s;
    }
}

// RDNA4 (gfx12) 3x BF16 high+low emulated FP32 WMMA m16n64 (0 B LDS, ~21-bit mantissa).
// Splits x = hi + lo (bf16_hi = rtz/rne bf16(x), bf16_lo = bf16(x - hi)) and computes
// A_hi*B_hi + A_hi*B_lo + A_lo*B_hi via __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12.
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef __bf16 grim_bf16_v8 __attribute__((ext_vector_type(8)));
typedef float  grim_f32_v8  __attribute__((ext_vector_type(8)));
#endif

extern "C" __global__ void __launch_bounds__(128) grim_fp32_wmma12_bf16hilo_m16n64(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int lane16 = lane & 15;
    const int k_half = lane >> 4;
    const int tile_m = blockIdx.y * 16;
    const int tile_n = blockIdx.x * 64 + wave * 16;
    if (tile_m >= M || tile_n >= N) return;

    const int row     = tile_m + lane16;
    const int col     = tile_n + lane16;
    const bool row_ok = (row < M);
    const bool col_ok = (col < N);

    const float* a_row = A + (long long)(row_ok ? row : tile_m) * K;
    const float* b_col = B + (long long)(col_ok ? col : tile_n) * K;

    grim_f32_v8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = 0; k < K; k += 16) {
        const int off = k + k_half * 8;
        grim_bf16_v8 a_hi, a_lo, b_hi, b_lo;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float av = row_ok ? a_row[off + i] : 0.0f;
            float bv = col_ok ? b_col[off + i] : 0.0f;
            __bf16 ahi = (__bf16)av;
            __bf16 bhi = (__bf16)bv;
            a_hi[i] = ahi;
            a_lo[i] = (__bf16)(av - (float)ahi);
            b_hi[i] = bhi;
            b_lo[i] = (__bf16)(bv - (float)bhi);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_hi, b_hi, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_hi, b_lo, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_lo, b_hi, acc);
    }

    if (col_ok) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_row = tile_m + k_half * 8 + e;
            if (out_row < M) {
                C[(long long)out_row * N + col] = acc[e];
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128) grim_mmq_q4k_q81_m16n64(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int tid = threadIdx.x; // 0..127
    const int col_base = blockIdx.x * 64;
    const int row_base = blockIdx.y * 16;
    if (row_base >= M || col_base >= N) return;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long col_stride = (long long)n_sb * GRIM_Q4K_BYTES;

    __shared__ int          A_q[16][8][8];
    __shared__ float        A_d[16][8];
    __shared__ float        A_s[16][8];
    __shared__ unsigned int B_qs[64][32];
    __shared__ float        B_dsc[64][8];
    __shared__ float        B_dm[64][8];

    // Output mapping: each thread computes 1 row (0..15) x 8 columns (col_g*8 .. col_g*8+7).
    const int row_t = tid & 15;
    const int col_g = tid >> 4; // 0..7
    const int c0 = col_g * 8;
    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Cooperative load indices:
    // A: 128 threads = 16 rows x 8 sub-blocks (1:1).
    const int a_r   = tid >> 3; // 0..15
    const int a_sub = tid & 7;  // 0..7
    const bool a_valid = (row_base + a_r < M);

    // B: 128 threads = 64 cols x 2 halves (each loads 16 u32 qs words + 4 sub-block scales).
    const int b_c    = tid >> 1; // 0..63
    const int b_half = tid & 1;  // 0..1
    const bool b_valid = (col_base + b_c < N);
    const unsigned char* b_col_ptr = B_q4k + (long long)(col_base + b_c) * col_stride;

    for (int sb = 0; sb < n_sb; sb++) {
        // 1. Load A_q81 tile into LDS
        if (a_valid) {
            const unsigned char* a_blk = A_q81 + (long long)(row_base + a_r) * a_row_stride
                                               + (long long)(sb * 8 + a_sub) * GRIM_Q8_1_BYTES;
            A_d[a_r][a_sub] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            A_s[a_r][a_sub] = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
            int tmp[8];
            __builtin_memcpy(tmp, a_blk + 4, 32);
            #pragma unroll
            for (int w = 0; w < 8; w++) A_q[a_r][a_sub][w] = tmp[w];
        } else {
            A_d[a_r][a_sub] = 0.0f;
            A_s[a_r][a_sub] = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) A_q[a_r][a_sub][w] = 0;
        }

        // 2. Load B_q4k tile into LDS
        if (b_valid) {
            const unsigned char* b_sb = b_col_ptr + (long long)sb * GRIM_Q4K_BYTES;
            const uint4 hdr = ((const uint4*)b_sb)[0];
            const float d    = fp16_to_float_device((unsigned short)(hdr.x & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(hdr.x >> 16));
            const unsigned sc0 = hdr.y, sc1 = hdr.z, sc2 = hdr.w;
            if (b_half == 0) {
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    const int sh = 8 * s;
                    B_dsc[b_c][s] = d    * (float)((sc0 >> sh) & 63u);
                    B_dm[b_c][s]  = dmin * (float)((sc1 >> sh) & 63u);
                }
                const uint4* qsrc = (const uint4*)(b_sb + 16);
                #pragma unroll
                for (int v = 0; v < 4; v++) {
                    const uint4 qv = qsrc[v];
                    B_qs[b_c][v * 4 + 0] = qv.x;
                    B_qs[b_c][v * 4 + 1] = qv.y;
                    B_qs[b_c][v * 4 + 2] = qv.z;
                    B_qs[b_c][v * 4 + 3] = qv.w;
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    const int sh = 8 * s;
                    const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                    const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                    const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                    const int sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                    const int m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
                    B_dsc[b_c][4 + s] = d    * (float)sc;
                    B_dm[b_c][4 + s]  = dmin * (float)m;
                }
                const uint4* qsrc = (const uint4*)(b_sb + 16 + 64);
                #pragma unroll
                for (int v = 0; v < 4; v++) {
                    const uint4 qv = qsrc[v];
                    B_qs[b_c][16 + v * 4 + 0] = qv.x;
                    B_qs[b_c][16 + v * 4 + 1] = qv.y;
                    B_qs[b_c][16 + v * 4 + 2] = qv.z;
                    B_qs[b_c][16 + v * 4 + 3] = qv.w;
                }
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                B_dsc[b_c][b_half * 4 + s] = 0.0f;
                B_dm[b_c][b_half * 4 + s]  = 0.0f;
            }
            #pragma unroll
            for (int w = 0; w < 16; w++) B_qs[b_c][b_half * 16 + w] = 0u;
        }

        __syncthreads();

        // 3. Compute 1 row x 8 cols across all 8 sub-blocks
        #pragma unroll
        for (int sub = 0; sub < 8; sub++) {
            const float d_a   = A_d[row_t][sub];
            const float sum_a = A_s[row_t][sub];
            int a4[8];
            #pragma unroll
            for (int w = 0; w < 8; w++) a4[w] = A_q[row_t][sub][w];
            const int chunk_base = (sub >> 1) * 8;
            const int hi = sub & 1;

            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int col = c0 + j;
                int pos = 0;
                #pragma unroll
                for (int w = 0; w < 8; w++) {
                    const unsigned qw = B_qs[col][chunk_base + w];
                    const unsigned nib = hi ? ((qw >> 4) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
                    pos = grim_sdot4(a4[w], (int)nib, pos);
                }
                facc[j] += B_dsc[col][sub] * ((float)pos * d_a) - B_dm[col][sub] * sum_a;
            }
        }

        __syncthreads();
    }

    if (row_base + row_t < M) {
        const long long out_row = (long long)(row_base + row_t) * N + col_base + c0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (col_base + c0 + j < N) {
                C[out_row + j] = facc[j];
            }
        }
    }
}
extern "C" __global__ void grim_dot4_q4k_q81_gemv_ref(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q4k_superblocks = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q4k + (long long)(col_base + j) * n_q4k_superblocks * GRIM_Q4K_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Each thread processes superblocks in strided fashion across the wave (lane, lane + 32, ...)
    for (int sb = lane; sb < n_q4k_superblocks; sb += 32) {
        // One Q4_K superblock corresponds to 8 Q8_1 activation blocks (256 elements)
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * GRIM_Q4K_BYTES;

            const unsigned short* h_ptr = (const unsigned short*)b_sb;
            float d    = fp16_to_float_device(h_ptr[0]);
            float dmin = fp16_to_float_device(h_ptr[1]);

            const unsigned char* scales = b_sb + 4;
            const unsigned char* qs     = b_sb + 16;

            // 8 sub-blocks of 32 elements
            #pragma unroll
            for (int is = 0; is < 8; ++is) {
                const unsigned char* a_blk = a_sb + is * GRIM_Q8_1_BYTES;
                float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);

                unsigned char sc, m;
                if (is < 4) {
                    sc = scales[is] & 63;
                    m  = scales[is + 4] & 63;
                } else {
                    sc = (scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4);
                    m  = (scales[is + 4] >> 4)  | ((scales[is] >> 6) << 4);
                }

                // Sub-block is: group = is / 2 (0..3), half = is % 2 (0: low nibble, 1: high nibble)
                int group = is / 2;
                int half  = is % 2;
                const unsigned char* qs_sub = qs + group * 32;

                int pos_dot = 0;
                #pragma unroll
                for (int e = 0; e < 32; e += 4) {
                    int a4;
                    __builtin_memcpy(&a4, a_codes + e, 4);

                    // Unpack 4 nibbles into 4 i8 values packed in one i32
                    unsigned char b0 = qs_sub[e + 0];
                    unsigned char b1 = qs_sub[e + 1];
                    unsigned char b2 = qs_sub[e + 2];
                    unsigned char b3 = qs_sub[e + 3];

                    int q0 = half ? (b0 >> 4) : (b0 & 0x0F);
                    int q1 = half ? (b1 >> 4) : (b1 & 0x0F);
                    int q2 = half ? (b2 >> 4) : (b2 & 0x0F);
                    int q3 = half ? (b3 >> 4) : (b3 & 0x0F);

                    int q4 = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);

                    pos_dot = grim_sdot4(a4, q4, pos_dot);
                }

                // Two-dot decomposition: value_i = d * sc * q_i - dmin * m
                // dot = sum(a_i * value_i) = d * sc * sum(a_i * q_i) - dmin * m * sum(a_i)
                float sub_res = d * (float)sc * ((float)pos_dot * d_a) - dmin * (float)m * sum_a;
                facc[j] += sub_res;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


#define GRIM_Q5K_SUPERBLOCK_SIZE 256
#define GRIM_Q5K_BYTES           176

// Step 2.1: Q5_K sub-block-per-lane GEMV. Maps lane = (sb_slot = lane>>3, sub = lane&7):
// 8 lanes share a super-block, a wave covers 4 super-blocks per step, every lane owns one whole 32-weight
// sub-block (so the dmin*m*sum_a term is applied exactly once per sub-block).
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q5k_q81_gemv_sub(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub   = lane & 7;
    const int slot  = lane >> 3;
    const int group = sub >> 1;
    const int half  = sub & 1;
    const int hshift = 2 * group + half;

    const int n_sb = K / GRIM_Q5K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q5K_BYTES;
    const unsigned char* b0 = B_q5k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        const float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q5K_BYTES;
            const unsigned short* h_ptr = (const unsigned short*)b_sb;
            const float d    = fp16_to_float_device(h_ptr[0]);
            const float dmin = fp16_to_float_device(h_ptr[1]);
            const unsigned char* scales = b_sb + 4;
            int sc, m;
            if (sub < 4) {
                sc = scales[sub] & 63;
                m  = scales[sub + 4] & 63;
            } else {
                sc = (scales[sub + 4] & 0x0F) | ((scales[sub - 4] >> 6) << 4);
                m  = (scales[sub + 4] >> 4)   | ((scales[sub] >> 6) << 4);
            }
            const uint4* qs4 = (const uint4*)(b_sb + 48 + group * 32);
            const uint4* qh4 = (const uint4*)(b_sb + 16);
            const uint4 q0 = qs4[0], q1 = qs4[1];
            const uint4 h0 = qh4[0], h1 = qh4[1];
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                const unsigned msb = ((hw[w] >> hshift) & 0x01010101u) << 4;
                pos = grim_sdot4(a4[w], (int)(nib | msb), pos);
            }
            facc[j] += d * (float)sc * ((float)pos * d_a) - dmin * (float)m * sum_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Step 2.2 (#1 + #2): Q5_K sub-block-per-lane GEMV v2:
//   (#1) 4-column load batching before the sudot4 loop.
//   (#2) De-duplicated 16 B qs (`b_sb + 48 + sub*16`) and 16 B qh (`b_sb + 16 + half*16`)
//        loads exchanged between even/odd sub-lanes via `__shfl_xor(..., 1)`,
//        cutting vector loads per lane from four uint4s (64 B) to two uint4s (32 B)
//        per column, plus 16 B uint4 header+scale unpacking.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q5k_q81_gemv_sub_v2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub    = lane & 7;
    const int slot   = lane >> 3;
    const int group  = sub >> 1;
    const int half   = sub & 1;
    const int hshift = 2 * group + half;

    const int n_sb = K / GRIM_Q5K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q5K_BYTES;
    const unsigned char* b0 = B_q5k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f, sum_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        uint4 hdr_v[4];
        uint4 q_own_v[4];
        uint4 h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q5K_BYTES;
                hdr_v[j]   = ((const uint4*)b_sb)[0];
                h_own_v[j] = *(const uint4*)(b_sb + 16 + half * 16);
                q_own_v[j] = *(const uint4*)(b_sb + 48 + sub * 16);
            } else {
                hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                h_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
                q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = hdr_v[j].x;
            const unsigned sc0 = hdr_v[j].y;
            const unsigned sc1 = hdr_v[j].z;
            const unsigned sc2 = hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = q_own_v[j];
            const uint4 h_own = h_own_v[j];
            uint4 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const uint4 h0_v = half ? h_part : h_own;
            const uint4 h1_v = half ? h_own  : h_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const unsigned hw[8] = {h0_v.x, h0_v.y, h0_v.z, h0_v.w, h1_v.x, h1_v.y, h1_v.z, h1_v.w};

            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                const unsigned msb = ((hw[w] >> hshift) & 0x01010101u) << 4;
                pos = grim_sdot4(a4[w], (int)(nib | msb), pos);
            }
            if (sb_valid) {
                facc[j] += d * (float)sc * ((float)pos * d_a) - dmin * (float)m * sum_a;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Q5_K sub-block-per-lane GEMV v3 with software pipelining (prefetch):
// Prefetches weight headers (hdr_v) and chunks (q_own_v, h_own_v) for the next 4 super-blocks (sb_base + 4)
// while calculating dequantization and dot products for the current 4 super-blocks.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q5k_q81_gemv_sub_v3_prefetch(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub    = lane & 7;
    const int slot   = lane >> 3;
    const int group  = sub >> 1;
    const int half   = sub & 1;
    const int hshift = 2 * group + half;

    const int n_sb = K / GRIM_Q5K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q5K_BYTES;
    const unsigned char* b0 = B_q5k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int sb_base = 0;

    // Prefetch first stage
    float cur_d_a = 0.0f, cur_sum_a = 0.0f;
    int cur_a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool cur_sb_valid = (sb_base + slot < n_sb);

    uint4 cur_hdr_v[4];
    uint4 cur_q_own_v[4];
    uint4 cur_h_own_v[4];

    if (cur_sb_valid) {
        const int sb = sb_base + slot;
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        cur_d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        cur_sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
        __builtin_memcpy(cur_a4, a_blk + 4, 32);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q5K_BYTES;
                cur_hdr_v[j]   = ((const uint4*)b_sb)[0];
                cur_h_own_v[j] = *(const uint4*)(b_sb + 16 + half * 16);
                cur_q_own_v[j] = *(const uint4*)(b_sb + 48 + sub * 16);
            } else {
                cur_hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                cur_h_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
                cur_q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    for (; sb_base + 4 < n_sb; sb_base += 4) {
        // Prefetch next stage (sb_base + 4)
        const int next_sb = sb_base + 4 + slot;
        const bool next_sb_valid = (next_sb < n_sb);
        float next_d_a = 0.0f, next_sum_a = 0.0f;
        int next_a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        uint4 next_hdr_v[4];
        uint4 next_q_own_v[4];
        uint4 next_h_own_v[4];

        if (next_sb_valid) {
            const unsigned char* next_a_blk = a_row + (next_sb * 8 + sub) * GRIM_Q8_1_BYTES;
            next_d_a   = fp16_to_float_device(((const unsigned short*)next_a_blk)[0]);
            next_sum_a = fp16_to_float_device(((const unsigned short*)next_a_blk)[1]);
            __builtin_memcpy(next_a4, next_a_blk + 4, 32);

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)next_sb * GRIM_Q5K_BYTES;
                    next_hdr_v[j]   = ((const uint4*)b_sb)[0];
                    next_h_own_v[j] = *(const uint4*)(b_sb + 16 + half * 16);
                    next_q_own_v[j] = *(const uint4*)(b_sb + 48 + sub * 16);
                } else {
                    next_hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                    next_h_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
                    next_q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        // Compute current stage
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = cur_hdr_v[j].x;
            const unsigned sc0 = cur_hdr_v[j].y;
            const unsigned sc1 = cur_hdr_v[j].z;
            const unsigned sc2 = cur_hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = cur_q_own_v[j];
            const uint4 h_own = cur_h_own_v[j];
            uint4 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const uint4 h0_v = half ? h_part : h_own;
            const uint4 h1_v = half ? h_own  : h_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const unsigned hw[8] = {h0_v.x, h0_v.y, h0_v.z, h0_v.w, h1_v.x, h1_v.y, h1_v.z, h1_v.w};

            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                const unsigned msb = ((hw[w] >> hshift) & 0x01010101u) << 4;
                pos = grim_sdot4(cur_a4[w], (int)(nib | msb), pos);
            }
            if (cur_sb_valid) {
                facc[j] += d * (float)sc * ((float)pos * cur_d_a) - dmin * (float)m * cur_sum_a;
            }
        }

        // Rotate stage registers
        cur_d_a   = next_d_a;
        cur_sum_a = next_sum_a;
        #pragma unroll
        for (int w = 0; w < 8; w++) cur_a4[w] = next_a4[w];
        cur_sb_valid = next_sb_valid;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            cur_hdr_v[j]   = next_hdr_v[j];
            cur_q_own_v[j] = next_q_own_v[j];
            cur_h_own_v[j] = next_h_own_v[j];
        }
    }

    // Process remainder/final stage
    if (cur_sb_valid) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = cur_hdr_v[j].x;
            const unsigned sc0 = cur_hdr_v[j].y;
            const unsigned sc1 = cur_hdr_v[j].z;
            const unsigned sc2 = cur_hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = cur_q_own_v[j];
            const uint4 h_own = cur_h_own_v[j];
            uint4 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const uint4 h0_v = half ? h_part : h_own;
            const uint4 h1_v = half ? h_own  : h_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const unsigned hw[8] = {h0_v.x, h0_v.y, h0_v.z, h0_v.w, h1_v.x, h1_v.y, h1_v.z, h1_v.w};

            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                const unsigned msb = ((hw[w] >> hshift) & 0x01010101u) << 4;
                pos = grim_sdot4(cur_a4[w], (int)(nib | msb), pos);
            }
            facc[j] += d * (float)sc * ((float)pos * cur_d_a) - dmin * (float)m * cur_sum_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Q5_K sub-block-per-lane GEMV with 2-row weight reuse (M=2 multi-row decode):
// Processes 2 activation rows per wave block, loading B_q5k weights ONCE and reusing
// across both rows in registers to halve DRAM load traffic during M=2 decode.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q5k_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);

    const int sub    = lane & 7;
    const int slot   = lane >> 3;
    const int group  = sub >> 1;
    const int half   = sub & 1;
    const int hshift = 2 * group + half;

    const int n_sb = K / GRIM_Q5K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q5K_BYTES;
    const unsigned char* b0 = B_q5k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, sum_a0 = 0.0f;
        float d_a1 = 0.0f, sum_a1 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0   = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            sum_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[1]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1   = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                sum_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[1]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        uint4 hdr_v[4];
        uint4 q_own_v[4];
        uint4 h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q5K_BYTES;
                hdr_v[j]   = ((const uint4*)b_sb)[0];
                h_own_v[j] = *(const uint4*)(b_sb + 16 + half * 16);
                q_own_v[j] = *(const uint4*)(b_sb + 48 + sub * 16);
            } else {
                hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                h_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
                q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = hdr_v[j].x;
            const unsigned sc0 = hdr_v[j].y;
            const unsigned sc1 = hdr_v[j].z;
            const unsigned sc2 = hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = q_own_v[j];
            const uint4 h_own = h_own_v[j];
            uint4 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const uint4 h0_v = half ? h_part : h_own;
            const uint4 h1_v = half ? h_own  : h_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const unsigned hw[8] = {h0_v.x, h0_v.y, h0_v.z, h0_v.w, h1_v.x, h1_v.y, h1_v.z, h1_v.w};

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                const unsigned msb = ((hw[w] >> hshift) & 0x01010101u) << 4;
                const int qval = (int)(nib | msb);
                pos0 = grim_sdot4(a4_0[w], qval, pos0);
                if (r1_valid) pos1 = grim_sdot4(a4_1[w], qval, pos1);
            }
            if (sb_valid) {
                facc0[j] += d_a0 * (d * (float)sc) * (float)pos0 - sum_a0 * (dmin * (float)m);
                if (r1_valid) {
                    facc1[j] += d_a1 * (d * (float)sc) * (float)pos1 - sum_a1 * (dmin * (float)m);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_q5k_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q5k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const bool r2_valid = (row_base + 2 < M);
    const bool r3_valid = (row_base + 3 < M);

    const int sub    = lane & 7;
    const int slot   = lane >> 3;
    const int group  = sub >> 1;
    const int half   = sub & 1;
    const int hshift = 2 * group + half;

    const int n_sb = K / GRIM_Q5K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const unsigned char* a_row2 = A_q81 + (long long)(r2_valid ? (row_base + 2) : row_base) * a_row_stride;
    const unsigned char* a_row3 = A_q81 + (long long)(r3_valid ? (row_base + 3) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q5K_BYTES;
    const unsigned char* b0 = B_q5k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, sum_a0 = 0.0f;
        float d_a1 = 0.0f, sum_a1 = 0.0f;
        float d_a2 = 0.0f, sum_a2 = 0.0f;
        float d_a3 = 0.0f, sum_a3 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0   = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            sum_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[1]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1   = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                sum_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[1]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
            if (r2_valid) {
                const unsigned char* a_blk2 = a_row2 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a2   = fp16_to_float_device(((const unsigned short*)a_blk2)[0]);
                sum_a2 = fp16_to_float_device(((const unsigned short*)a_blk2)[1]);
                __builtin_memcpy(a4_2, a_blk2 + 4, 32);
            }
            if (r3_valid) {
                const unsigned char* a_blk3 = a_row3 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a3   = fp16_to_float_device(((const unsigned short*)a_blk3)[0]);
                sum_a3 = fp16_to_float_device(((const unsigned short*)a_blk3)[1]);
                __builtin_memcpy(a4_3, a_blk3 + 4, 32);
            }
        }

        uint4 hdr_v[4];
        uint4 q_own_v[4];
        uint4 h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q5K_BYTES;
                hdr_v[j]   = ((const uint4*)b_sb)[0];
                h_own_v[j] = *(const uint4*)(b_sb + 16 + half * 16);
                q_own_v[j] = *(const uint4*)(b_sb + 48 + sub * 16);
            } else {
                hdr_v[j]   = make_uint4(0u, 0u, 0u, 0u);
                h_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
                q_own_v[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned h0  = hdr_v[j].x;
            const unsigned sc0 = hdr_v[j].y;
            const unsigned sc1 = hdr_v[j].z;
            const unsigned sc2 = hdr_v[j].w;
            const float d    = fp16_to_float_device((unsigned short)(h0 & 0xFFFFu));
            const float dmin = fp16_to_float_device((unsigned short)(h0 >> 16));

            int sc, m;
            if (sub < 4) {
                const int sh = 8 * sub;
                sc = (int)((sc0 >> sh) & 63u);
                m  = (int)((sc1 >> sh) & 63u);
            } else {
                const int sh = 8 * (sub - 4);
                const unsigned b_hi = (sc2 >> sh) & 0xFFu;
                const unsigned b_lo = (sc0 >> sh) & 0xFFu;
                const unsigned b_mi = (sc1 >> sh) & 0xFFu;
                sc = (int)((b_hi & 0x0Fu) | ((b_lo >> 6) << 4));
                m  = (int)((b_hi >> 4)    | ((b_mi >> 6) << 4));
            }

            const uint4 q_own = q_own_v[j];
            const uint4 h_own = h_own_v[j];
            uint4 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const uint4 q0 = half ? q_part : q_own;
            const uint4 q1 = half ? q_own  : q_part;
            const uint4 h0_v = half ? h_part : h_own;
            const uint4 h1_v = half ? h_own  : h_part;
            const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const unsigned hw[8] = {h0_v.x, h0_v.y, h0_v.z, h0_v.w, h1_v.x, h1_v.y, h1_v.z, h1_v.w};

            int pos0 = 0, pos1 = 0, pos2 = 0, pos3 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned nib = half ? ((qw[w] >> 4) & 0x0F0F0F0Fu) : (qw[w] & 0x0F0F0F0Fu);
                const unsigned msb = ((hw[w] >> hshift) & 0x01010101u) << 4;
                const int qval = (int)(nib | msb);
                pos0 = grim_sdot4(a4_0[w], qval, pos0);
                if (r1_valid) pos1 = grim_sdot4(a4_1[w], qval, pos1);
                if (r2_valid) pos2 = grim_sdot4(a4_2[w], qval, pos2);
                if (r3_valid) pos3 = grim_sdot4(a4_3[w], qval, pos3);
            }
            if (sb_valid) {
                facc0[j] += d_a0 * (d * (float)sc) * (float)pos0 - sum_a0 * (dmin * (float)m);
                if (r1_valid) facc1[j] += d_a1 * (d * (float)sc) * (float)pos1 - sum_a1 * (dmin * (float)m);
                if (r2_valid) facc2[j] += d_a2 * (d * (float)sc) * (float)pos2 - sum_a2 * (dmin * (float)m);
                if (r3_valid) facc3[j] += d_a3 * (d * (float)sc) * (float)pos3 - sum_a3 * (dmin * (float)m);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
            if (r2_valid) facc2[j] += __shfl_xor(facc2[j], off);
            if (r3_valid) facc3[j] += __shfl_xor(facc3[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            if (r2_valid) C[(long long)(row_base + 2) * N + col_base + j] = facc2[j];
            if (r3_valid) C[(long long)(row_base + 3) * N + col_base + j] = facc3[j];
        }
    }
}

#define GRIM_Q6K_SUPERBLOCK_SIZE 256
#define GRIM_Q6K_BYTES           210

// SPEED-DOT (Phase 4.5): Q6_K x Q8_1 GEMV via V_DOT4_I32_IU8 (__builtin_amdgcn_sudot4).
// 256-element super-block (210 bytes) processed across 8 sub-blocks of 32 elements.
extern "C" __global__ void grim_dot4_q6k_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M,
    int N,
    int K)
{
    const int lane = threadIdx.x; // 0..31
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q6k_superblocks = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q6k + (long long)(col_base + j) * n_q6k_superblocks * GRIM_Q6K_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = lane; sb < n_q6k_superblocks; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * GRIM_Q6K_BYTES;

            const unsigned char* ql     = b_sb;
            const unsigned char* qh     = b_sb + 128;
            const signed char*   scales = (const signed char*)(b_sb + 192);
            const unsigned short* d_ptr = (const unsigned short*)(b_sb + 208);
            float d = fp16_to_float_device(d_ptr[0]);

            // REGISTER PRESSURE (2026-10-22): 192 VGPRs + 88 B of scratch
            // spill per thread. Same reasoning and the same bit-identity
            // argument as the Q5_K sibling above: bounding the unroll
            // changes neither the int32 accumulation order nor the float
            // accumulation order.
            #pragma unroll 2
            for (int is_sub = 0; is_sub < 8; ++is_sub) {
                const unsigned char* a_blk = a_sb + is_sub * GRIM_Q8_1_BYTES;
                float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);

                int n = is_sub / 4;
                int quarter = is_sub % 4;
                // is_sub 0..7: for is_sub < 4 (n=0): quarter 0..3
                // scales indexing: sc_idx = n * 8 + (quarter / 2) + 2 * (quarter % 2)... wait,
                // let's use exact formula:
                // quarter = is_sub % 4; n = is_sub / 4;
                // In each 32-element sub-block, l goes from 0..31: is = l/16, so elements 0..15 have is=0, elements 16..31 have is=1.
                // We process two halves of 16 elements:
                #pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    int sc_idx = n * 8 + half16 + 2 * quarter;
                    signed char sc = scales[sc_idx];

                    int pos_dot = 0;
                    float fsum16 = 0.0f;

                    #pragma unroll 2
                    for (int e16 = 0; e16 < 16; e16 += 4) {
                        int e = half16 * 16 + e16;
                        int a4;
                        __builtin_memcpy(&a4, a_codes + e, 4);

                        // M7.2c (the IQ group-hoisting recipe): the four
                        // activation codes are already in `a4` — re-reading
                        // them as four 1-byte loads was pure waste.
                        fsum16 += (float)((int)(signed char)(a4 & 0xFF)
                                        + (int)(signed char)((a4 >> 8) & 0xFF)
                                        + (int)(signed char)((a4 >> 16) & 0xFF)
                                        + (int)(signed char)((a4 >> 24) & 0xFF));

                        int l0 = e + 0;
                        int l1 = e + 1;
                        int l2 = e + 2;
                        int l3 = e + 3;

                        int ql_off0 = n * 64 + l0 + ((quarter & 1) ? 32 : 0);
                        int ql_off1 = n * 64 + l1 + ((quarter & 1) ? 32 : 0);
                        int ql_off2 = n * 64 + l2 + ((quarter & 1) ? 32 : 0);
                        int ql_off3 = n * 64 + l3 + ((quarter & 1) ? 32 : 0);

                        // The four ql codes and the four qh high bits are
                        // four CONSECUTIVE bytes each. Q6_K's super-block
                        // stride is 210 B, so the block base is only 2-byte
                        // aligned, and a dword read there is not guaranteed
                        // aligned -- but a ushort read always is, and two
                        // ushorts plus a shift rebuild the same dword.
                        unsigned short ql01, ql23, qh01, qh23;
                        __builtin_memcpy(&ql01, ql + ql_off0, 2);
                        __builtin_memcpy(&ql23, ql + ql_off2, 2);
                        __builtin_memcpy(&qh01, qh + n * 32 + l0, 2);
                        __builtin_memcpy(&qh23, qh + n * 32 + l2, 2);
                        unsigned qlw = (unsigned)ql01 | ((unsigned)ql23 << 16);
                        unsigned qhw = (unsigned)qh01 | ((unsigned)qh23 << 16);

                        // Byte i of `nibw` is code i in its low nibble; byte i
                        // of `qhw` shifted is the 2-bit qh field of that code.
                        unsigned nibw = (quarter & 2) ? ((qlw >> 4) & 0x0F0F0F0Fu)
                                                     : (qlw & 0x0F0F0F0Fu);
                        unsigned qhb = (qhw >> (2 * quarter)) & 0x03030303u;

                        int q4 = (int)(nibw | (qhb << 4));
                        pos_dot = grim_sdot4(a4, q4, pos_dot);
                    }

                    // formula: value_i = d * sc * (q_code - 32)
                    // sum = d * sc * sum(a_i * q_i) - d * sc * 32 * sum(a_i)
                    float sub_res = d * (float)sc * ((float)pos_dot * d_a - 32.0f * (fsum16 * d_a));
                    facc[j] += sub_res;
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// Step 2.1: Q6_K sub-block-per-lane GEMV (same lane map as the Q5_K `_sub`
// kernel: lane>>3 = super-block slot, lane&7 = 32-weight sub-block). The
// 210 B super-block stride only guarantees 2 B alignment, so ql/qh words are
// read through a 2-byte-aligned u32 type and the compiler picks the widest
// legal access. The q-32 offset term is folded exactly in int32:
// sum a*(q-32) = pos - 32*asum. Tolerance-gated vs the stock kernel.
typedef unsigned int __attribute__((aligned(2))) grim_u32_a2;
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_q81_gemv_sub(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub = lane & 7;
    const int slot = lane >> 3;
    const int nh = sub >> 2;          // 128-weight half of the super-block
    const int quarter = sub & 3;
    const int ql_off = nh * 64 + ((quarter & 1) ? 32 : 0);
    const int qh_off = 128 + nh * 32;
    const int qh_shift = 2 * quarter;
    const bool hi_nib = (quarter & 2) != 0;
    const int sc0 = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);
        int asum0 = 0, asum1 = 0;
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            asum0 = grim_sdot4(a4[w], 0x01010101, asum0);
            asum1 = grim_sdot4(a4[w + 4], 0x01010101, asum1);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
            const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
            const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
            const signed char* scales = (const signed char*)(b_sb + 192);
            const float d = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = qlw[w];
                const unsigned qh = qhw[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            const float s0 = (float)scales[sc0];
            const float s1 = (float)scales[sc0 + 1];
            facc[j] += d * d_a * (s0 * (float)(pos0 - 32 * asum0) + s1 * (float)(pos1 - 32 * asum1));
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Step 2.2 (#1 + #2): Q6_K sub-block-per-lane GEMV v2:
//   (#1) 4-column load batching before the sudot4 loop.
//   (#2) De-duplicated 16 B ql (`ql_off + (hi_nib?16:0)`, exchanged with `lane ^ 2`)
//        and 16 B qh (`qh_off + ((quarter&1)?16:0)`, exchanged with `lane ^ 1`),
//        cutting ql+qh memory loads per lane in half (64 B/col -> 32 B/col).
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_q81_gemv_sub_v2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int asum0 = 0, asum1 = 0;
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                asum0 = grim_sdot4(a4[w], 0x01010101, asum0);
                asum1 = grim_sdot4(a4[w + 4], 0x01010101, asum1);
            }
        }

        unsigned short d_v[4];
        unsigned short sc_v[4];
        unsigned ql_own_v[4][4];
        unsigned qh_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_v[j]  = *(const unsigned short*)(b_sb + 208);
                sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = qlw[u];
                    qh_own_v[j][u] = qhw[u];
                }
            } else {
                d_v[j]  = 0u;
                sc_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = 0u;
                    qh_own_v[j][u] = 0u;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d  = fp16_to_float_device(d_v[j]);
            const float s0 = (float)(signed char)(sc_v[j] & 0xFFu);
            const float s1 = (float)(signed char)(sc_v[j] >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own_v[j][u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own_v[j][u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own_v[j];
            const unsigned* ql1 = hi_nib ? ql_own_v[j] : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : qh_own_v[j];
            const unsigned* qh1 = q_odd ? qh_own_v[j] : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = ql_all[w];
                const unsigned qh = qh_all[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d * d_a * (s0 * (float)(pos0 - 32 * asum0) + s1 * (float)(pos1 - 32 * asum1));
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Q6_K sub-block-per-lane GEMV v3 with software pipelining (prefetch):
// Prefetches weight headers (d, sc) and chunks (ql, qh) for the next 4 super-blocks (sb_base + 4)
// while calculating dequantization and dot products for the current 4 super-blocks.
// High-occupancy Q6_K M=1 GEMV (v4): 64 threads (2 wave32s x 2 cols each = 4 cols/WG),
// no double-buffering -> ~36 VGPRs vs 104+ in v3_prefetch (2-3x higher RDNA4 occupancy
// for lm_head [248320, 5120] and ffn_down [5120, 17408]).
extern "C" __global__ void __launch_bounds__(64) grim_dot4_q6k_q81_gemv_sub_v4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;   // 0..1
    const int lane = threadIdx.x & 31;   // 0..31
    const int col_base = blockIdx.x * 4 + wave * 2;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 2 <= N) ? 2 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[2] = {0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int asum0 = 0, asum1 = 0;

        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                asum0 = grim_sdot4(a4[w], 0x01010101, asum0);
                asum1 = grim_sdot4(a4[w + 4], 0x01010101, asum1);
            }
        }

        #pragma unroll
        for (int j = 0; j < 2; j++) {
            if (j >= active_cols) break;
            unsigned short d_raw = 0u;
            unsigned short sc_raw = 0u;
            unsigned ql_own[4] = {0u, 0u, 0u, 0u};
            unsigned qh_own[4] = {0u, 0u, 0u, 0u};
            if (sb_valid) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_raw  = *(const unsigned short*)(b_sb + 208);
                sc_raw = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own[u] = qlw[u];
                    qh_own[u] = qhw[u];
                }
            }

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own[u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own[u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own;
            const unsigned* ql1 = hi_nib ? ql_own  : ql_part;
            const unsigned* qh0 = q_odd  ? qh_part : qh_own;
            const unsigned* qh1 = q_odd  ? qh_own  : qh_part;

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                const unsigned nib0 = hi_nib ? ((ql0[w] >> 4) & 0x0F0F0F0Fu) : (ql0[w] & 0x0F0F0F0Fu);
                const unsigned hb0  = (qh0[w] >> qh_shift) & 0x03030303u;
                pos0 = grim_sdot4(a4[w], (int)(nib0 | (hb0 << 4)), pos0);

                const unsigned nib1 = hi_nib ? ((ql1[w] >> 4) & 0x0F0F0F0Fu) : (ql1[w] & 0x0F0F0F0Fu);
                const unsigned hb1  = (qh1[w] >> qh_shift) & 0x03030303u;
                pos1 = grim_sdot4(a4[w + 4], (int)(nib1 | (hb1 << 4)), pos1);
            }
            if (sb_valid) {
                const float d  = fp16_to_float_device(d_raw);
                const float s0 = (float)(signed char)(sc_raw & 0xFFu);
                const float s1 = (float)(signed char)(sc_raw >> 8);
                facc[j] += d * d_a * (s0 * (float)(pos0 - 32 * asum0) + s1 * (float)(pos1 - 32 * asum1));
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 2; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc[j] += __shfl_xor(facc[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_q81_gemv_sub_v3_prefetch(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int sb_base = 0;

    // Prefetch first stage
    float cur_d_a = 0.0f;
    int cur_a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int cur_asum0 = 0, cur_asum1 = 0;
    bool cur_sb_valid = (sb_base + slot < n_sb);

    unsigned short cur_d_v[4] = {0, 0, 0, 0};
    unsigned short cur_sc_v[4] = {0, 0, 0, 0};
    unsigned cur_ql_own_v[4][4];
    unsigned cur_qh_own_v[4][4];

    if (cur_sb_valid) {
        const int sb = sb_base + slot;
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        cur_d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        __builtin_memcpy(cur_a4, a_blk + 4, 32);
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            cur_asum0 = grim_sdot4(cur_a4[w], 0x01010101, cur_asum0);
            cur_asum1 = grim_sdot4(cur_a4[w + 4], 0x01010101, cur_asum1);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                cur_d_v[j]  = *(const unsigned short*)(b_sb + 208);
                cur_sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    cur_ql_own_v[j][u] = qlw[u];
                    cur_qh_own_v[j][u] = qhw[u];
                }
            } else {
                cur_d_v[j]  = 0u;
                cur_sc_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    cur_ql_own_v[j][u] = 0u;
                    cur_qh_own_v[j][u] = 0u;
                }
            }
        }
    }

    for (; sb_base + 4 < n_sb; sb_base += 4) {
        // Prefetch next stage (sb_base + 4)
        const int next_sb = sb_base + 4 + slot;
        const bool next_sb_valid = (next_sb < n_sb);
        float next_d_a = 0.0f;
        int next_a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int next_asum0 = 0, next_asum1 = 0;
        unsigned short next_d_v[4] = {0, 0, 0, 0};
        unsigned short next_sc_v[4] = {0, 0, 0, 0};
        unsigned next_ql_own_v[4][4];
        unsigned next_qh_own_v[4][4];

        if (next_sb_valid) {
            const unsigned char* next_a_blk = a_row + (next_sb * 8 + sub) * GRIM_Q8_1_BYTES;
            next_d_a = fp16_to_float_device(((const unsigned short*)next_a_blk)[0]);
            __builtin_memcpy(next_a4, next_a_blk + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                next_asum0 = grim_sdot4(next_a4[w], 0x01010101, next_asum0);
                next_asum1 = grim_sdot4(next_a4[w + 4], 0x01010101, next_asum1);
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)next_sb * GRIM_Q6K_BYTES;
                    next_d_v[j]  = *(const unsigned short*)(b_sb + 208);
                    next_sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                    const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                    const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        next_ql_own_v[j][u] = qlw[u];
                        next_qh_own_v[j][u] = qhw[u];
                    }
                } else {
                    next_d_v[j]  = 0u;
                    next_sc_v[j] = 0u;
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        next_ql_own_v[j][u] = 0u;
                        next_qh_own_v[j][u] = 0u;
                    }
                }
            }
        }

        // Compute on cur
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d  = fp16_to_float_device(cur_d_v[j]);
            const float s0 = (float)(signed char)(cur_sc_v[j] & 0xFFu);
            const float s1 = (float)(signed char)(cur_sc_v[j] >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)cur_ql_own_v[j][u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)cur_qh_own_v[j][u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : cur_ql_own_v[j];
            const unsigned* ql1 = hi_nib ? cur_ql_own_v[j] : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : cur_qh_own_v[j];
            const unsigned* qh1 = q_odd ? cur_qh_own_v[j] : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = ql_all[w];
                const unsigned qh = qh_all[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));
                if (w < 4) pos0 = grim_sdot4(cur_a4[w], q4, pos0);
                else       pos1 = grim_sdot4(cur_a4[w], q4, pos1);
            }
            if (cur_sb_valid) {
                facc[j] += d * cur_d_a * (s0 * (float)(pos0 - 32 * cur_asum0) + s1 * (float)(pos1 - 32 * cur_asum1));
            }
        }

        // Advance pipeline
        cur_d_a = next_d_a;
        #pragma unroll
        for (int w = 0; w < 8; w++) cur_a4[w] = next_a4[w];
        cur_asum0 = next_asum0;
        cur_asum1 = next_asum1;
        cur_sb_valid = next_sb_valid;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            cur_d_v[j] = next_d_v[j];
            cur_sc_v[j] = next_sc_v[j];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                cur_ql_own_v[j][u] = next_ql_own_v[j][u];
                cur_qh_own_v[j][u] = next_qh_own_v[j][u];
            }
        }
    }

    // Compute remaining buffered stage
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j >= active_cols) break;
        const float d  = fp16_to_float_device(cur_d_v[j]);
        const float s0 = (float)(signed char)(cur_sc_v[j] & 0xFFu);
        const float s1 = (float)(signed char)(cur_sc_v[j] >> 8);

        unsigned ql_part[4], qh_part[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            ql_part[u] = (unsigned)__shfl_xor((int)cur_ql_own_v[j][u], 2);
            qh_part[u] = (unsigned)__shfl_xor((int)cur_qh_own_v[j][u], 1);
        }
        const unsigned* ql0 = hi_nib ? ql_part : cur_ql_own_v[j];
        const unsigned* ql1 = hi_nib ? cur_ql_own_v[j] : ql_part;
        const unsigned* qh0 = q_odd ? qh_part : cur_qh_own_v[j];
        const unsigned* qh1 = q_odd ? cur_qh_own_v[j] : qh_part;
        const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
        const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

        int pos0 = 0, pos1 = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            const unsigned ql = ql_all[w];
            const unsigned qh = qh_all[w];
            const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
            const unsigned hb = (qh >> qh_shift) & 0x03030303u;
            const int q4 = (int)(nib | (hb << 4));
            if (w < 4) pos0 = grim_sdot4(cur_a4[w], q4, pos0);
            else       pos1 = grim_sdot4(cur_a4[w], q4, pos1);
        }
        if (cur_sb_valid) {
            facc[j] += d * cur_d_a * (s0 * (float)(pos0 - 32 * cur_asum0) + s1 * (float)(pos1 - 32 * cur_asum1));
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Multi-Row Q6_K GEMV (R=2 row reuse):
// Processes 2 activation rows per wave block, loading B_q6k weights ONCE and reusing
// across both rows in registers to halve DRAM load traffic during M=2 decode.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int asum0_0 = 0, asum1_0 = 0;
        int asum0_1 = 0, asum1_1 = 0;

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                asum0_0 = grim_sdot4(a4_0[w], 0x01010101, asum0_0);
                asum1_0 = grim_sdot4(a4_0[w + 4], 0x01010101, asum1_0);
            }

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    asum0_1 = grim_sdot4(a4_1[w], 0x01010101, asum0_1);
                    asum1_1 = grim_sdot4(a4_1[w + 4], 0x01010101, asum1_1);
                }
            }
        }

        unsigned short d_v[4];
        unsigned short sc_v[4];
        unsigned ql_own_v[4][4];
        unsigned qh_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_v[j]  = *(const unsigned short*)(b_sb + 208);
                sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = qlw[u];
                    qh_own_v[j][u] = qhw[u];
                }
            } else {
                d_v[j]  = 0u;
                sc_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = 0u;
                    qh_own_v[j][u] = 0u;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d  = fp16_to_float_device(d_v[j]);
            const float s0 = (float)(signed char)(sc_v[j] & 0xFFu);
            const float s1 = (float)(signed char)(sc_v[j] >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own_v[j][u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own_v[j][u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own_v[j];
            const unsigned* ql1 = hi_nib ? ql_own_v[j] : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : qh_own_v[j];
            const unsigned* qh1 = q_odd ? qh_own_v[j] : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            int pos0_0 = 0, pos1_0 = 0;
            int pos0_1 = 0, pos1_1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = ql_all[w];
                const unsigned qh = qh_all[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));
                if (w < 4) {
                    pos0_0 = grim_sdot4(a4_0[w], q4, pos0_0);
                    if (r1_valid) pos0_1 = grim_sdot4(a4_1[w], q4, pos0_1);
                } else {
                    pos1_0 = grim_sdot4(a4_0[w], q4, pos1_0);
                    if (r1_valid) pos1_1 = grim_sdot4(a4_1[w], q4, pos1_1);
                }
            }
            if (sb_valid) {
                facc0[j] += d * d_a0 * (s0 * (float)(pos0_0 - 32 * asum0_0) + s1 * (float)(pos1_0 - 32 * asum1_0));
                if (r1_valid) {
                    facc1[j] += d * d_a1 * (s0 * (float)(pos0_1 - 32 * asum0_1) + s1 * (float)(pos1_1 - 32 * asum1_1));
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) {
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            }
        }
    }
}

// Q6_K Quad-Row Weight Reuse dot4 GEMV (R=4, for M >= 3 decode/verify).
// High-occupancy Q6_K M=2 GEMV v4: 64 threads = 2 wave32s x 2 cols x 2 rows = 4 cols/block.
// Loads 1 col at a time (no [4][4] staging arrays) -> ~44 VGPRs vs ~100 in rows_r2.
extern "C" __global__ void __launch_bounds__(64) grim_dot4_q6k_q81_gemv_rows_r2_v4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;   // 0..1
    const int lane = threadIdx.x & 31;   // 0..31
    const int col_base = blockIdx.x * 4 + wave * 2;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 2 <= N) ? 2 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc0[2] = {0.0f, 0.0f};
    float facc1[2] = {0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f;
        int a4_0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int a4_1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int asum0_0 = 0, asum1_0 = 0;
        int asum0_1 = 0, asum1_1 = 0;

        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                asum0_0 = grim_sdot4(a4_0[w], 0x01010101, asum0_0);
                asum1_0 = grim_sdot4(a4_0[w + 4], 0x01010101, asum1_0);
            }
            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    asum0_1 = grim_sdot4(a4_1[w], 0x01010101, asum0_1);
                    asum1_1 = grim_sdot4(a4_1[w + 4], 0x01010101, asum1_1);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 2; j++) {
            if (j >= active_cols) break;
            unsigned short d_raw = 0u;
            unsigned short sc_raw = 0u;
            unsigned ql_own[4] = {0u, 0u, 0u, 0u};
            unsigned qh_own[4] = {0u, 0u, 0u, 0u};
            if (sb_valid) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_raw  = *(const unsigned short*)(b_sb + 208);
                sc_raw = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own[u] = qlw[u];
                    qh_own[u] = qhw[u];
                }
            }

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own[u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own[u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own;
            const unsigned* ql1 = hi_nib ? ql_own  : ql_part;
            const unsigned* qh0 = q_odd  ? qh_part : qh_own;
            const unsigned* qh1 = q_odd  ? qh_own  : qh_part;

            int pos0_0 = 0, pos1_0 = 0;
            int pos0_1 = 0, pos1_1 = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                const unsigned nib0 = hi_nib ? ((ql0[w] >> 4) & 0x0F0F0F0Fu) : (ql0[w] & 0x0F0F0F0Fu);
                const unsigned hb0  = (qh0[w] >> qh_shift) & 0x03030303u;
                const int q4_0 = (int)(nib0 | (hb0 << 4));
                pos0_0 = grim_sdot4(a4_0[w], q4_0, pos0_0);
                if (r1_valid) pos0_1 = grim_sdot4(a4_1[w], q4_0, pos0_1);

                const unsigned nib1 = hi_nib ? ((ql1[w] >> 4) & 0x0F0F0F0Fu) : (ql1[w] & 0x0F0F0F0Fu);
                const unsigned hb1  = (qh1[w] >> qh_shift) & 0x03030303u;
                const int q4_1 = (int)(nib1 | (hb1 << 4));
                pos1_0 = grim_sdot4(a4_0[w + 4], q4_1, pos1_0);
                if (r1_valid) pos1_1 = grim_sdot4(a4_1[w + 4], q4_1, pos1_1);
            }
            if (sb_valid) {
                const float d  = fp16_to_float_device(d_raw);
                const float s0 = (float)(signed char)(sc_raw & 0xFFu);
                const float s1 = (float)(signed char)(sc_raw >> 8);
                facc0[j] += d * d_a0 * (s0 * (float)(pos0_0 - 32 * asum0_0) + s1 * (float)(pos1_0 - 32 * asum1_0));
                if (r1_valid) {
                    facc1[j] += d * d_a1 * (s0 * (float)(pos0_1 - 32 * asum0_1) + s1 * (float)(pos1_1 - 32 * asum1_1));
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 2; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) {
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            }
        }
    }
}

// High-occupancy Q6_K M>=3 GEMV v4: 64 threads = 2 wave32s x 2 cols x 4 rows = 4 cols/block.
// Loads 1 col at a time (no [4][4] staging arrays) -> ~64 VGPRs vs ~128+ (spilling) in rows_r4.
extern "C" __global__ void __launch_bounds__(64) grim_dot4_q6k_q81_gemv_rows_r4_v4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;   // 0..1
    const int lane = threadIdx.x & 31;   // 0..31
    const int col_base = blockIdx.x * 4 + wave * 2;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 4 <= M) ? 4 : (M - row_base);

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 2 <= N) ? 2 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4][2];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        facc[r][0] = 0.0f;
        facc[r][1] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int a4[4][8];
        int asum0[4] = {0, 0, 0, 0};
        int asum1[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (sb_valid && r < active_rows) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + r) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    asum0[r] = grim_sdot4(a4[r][w], 0x01010101, asum0[r]);
                    asum1[r] = grim_sdot4(a4[r][w + 4], 0x01010101, asum1[r]);
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        #pragma unroll
        for (int j = 0; j < 2; j++) {
            if (j >= active_cols) break;
            unsigned short d_raw = 0u;
            unsigned short sc_raw = 0u;
            unsigned ql_own[4] = {0u, 0u, 0u, 0u};
            unsigned qh_own[4] = {0u, 0u, 0u, 0u};
            if (sb_valid) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_raw  = *(const unsigned short*)(b_sb + 208);
                sc_raw = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own[u] = qlw[u];
                    qh_own[u] = qhw[u];
                }
            }

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own[u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own[u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own;
            const unsigned* ql1 = hi_nib ? ql_own  : ql_part;
            const unsigned* qh0 = q_odd  ? qh_part : qh_own;
            const unsigned* qh1 = q_odd  ? qh_own  : qh_part;

            int pos0[4] = {0, 0, 0, 0};
            int pos1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                const unsigned nib0 = hi_nib ? ((ql0[w] >> 4) & 0x0F0F0F0Fu) : (ql0[w] & 0x0F0F0F0Fu);
                const unsigned hb0  = (qh0[w] >> qh_shift) & 0x03030303u;
                const int q4_0 = (int)(nib0 | (hb0 << 4));
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    if (r < active_rows) pos0[r] = grim_sdot4(a4[r][w], q4_0, pos0[r]);
                }

                const unsigned nib1 = hi_nib ? ((ql1[w] >> 4) & 0x0F0F0F0Fu) : (ql1[w] & 0x0F0F0F0Fu);
                const unsigned hb1  = (qh1[w] >> qh_shift) & 0x03030303u;
                const int q4_1 = (int)(nib1 | (hb1 << 4));
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    if (r < active_rows) pos1[r] = grim_sdot4(a4[r][w + 4], q4_1, pos1[r]);
                }
            }
            if (sb_valid) {
                const float d  = fp16_to_float_device(d_raw);
                const float s0 = (float)(signed char)(sc_raw & 0xFFu);
                const float s1 = (float)(signed char)(sc_raw >> 8);
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    if (r < active_rows) {
                        facc[r][j] += d * d_a[r] * (s0 * (float)(pos0[r] - 32 * asum0[r]) + s1 * (float)(pos1[r] - 32 * asum1[r]));
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        if (r >= active_rows) break;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 4 <= M) ? 4 : (M - row_base);

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int a4[4][8];
        int asum0[4] = {0, 0, 0, 0};
        int asum1[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (sb_valid && r < active_rows) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + r) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    asum0[r] = grim_sdot4(a4[r][w], 0x01010101, asum0[r]);
                    asum1[r] = grim_sdot4(a4[r][w + 4], 0x01010101, asum1[r]);
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        unsigned short d_v[4];
        unsigned short sc_v[4];
        unsigned ql_own_v[4][4];
        unsigned qh_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_v[j]  = *(const unsigned short*)(b_sb + 208);
                sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = qlw[u];
                    qh_own_v[j][u] = qhw[u];
                }
            } else {
                d_v[j]  = 0u;
                sc_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = 0u;
                    qh_own_v[j][u] = 0u;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d  = fp16_to_float_device(d_v[j]);
            const float s0 = (float)(signed char)(sc_v[j] & 0xFFu);
            const float s1 = (float)(signed char)(sc_v[j] >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own_v[j][u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own_v[j][u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own_v[j];
            const unsigned* ql1 = hi_nib ? ql_own_v[j] : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : qh_own_v[j];
            const unsigned* qh1 = q_odd ? qh_own_v[j] : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            int pos0[4] = {0, 0, 0, 0};
            int pos1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = ql_all[w];
                const unsigned qh = qh_all[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));
                if (w < 4) {
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        if (r < active_rows) pos0[r] = grim_sdot4(a4[r][w], q4, pos0[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        if (r < active_rows) pos1[r] = grim_sdot4(a4[r][w], q4, pos1[r]);
                    }
                }
            }
            if (sb_valid) {
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    if (r < active_rows) {
                        facc[r][j] += d * d_a[r] * (s0 * (float)(pos0[r] - 32 * asum0[r]) + s1 * (float)(pos1[r] - 32 * asum1[r]));
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        if (r >= active_rows) break;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}
// M7.2h: Q6_K dot4 GEMV with f32 activations (exact path for LM head).
//
// Like grim_dot4_q6k_q81_gemv but reads f32 activations directly instead of
// Q8_1 packed. No activation quantization — act_f32[i] is used raw, so the
// only error source is the Q6_K weight dequantization (which is exact, no
// dmin term, so no rounding of the stored f16 sum). This gives near-dot4
// speed with f32 activation exactness for the vocab-scale LM head GEMV.
//
// Scalar MACs replace grim_sdot4 since activations are f32, not int8 — we
// lose the dot4 instruction but keep the packed weight dequant structure.
// Measured on the real 27B output.weight (Q6_K, n=248320, k=5120):
//   exact fused-dequant: 4.9 GB/s (~213 ms/token on the head)
//   dot4 q81:            78.5 GB/s (~13 ms/token, but Q8_1 act quant error)
//   dot4 f32act:         ~20-30 GB/s (~45-70 ms/token, exact activations)
//
// Not on any dispatch path; only tests/q6k_f32act_dot4_parity.rs launches it.
// The dispatch wires it in via launch_dot4_q6k_f32act_gemv_for_ab.
// M7.2h: Q6_K sub-block-per-lane GEMV with f32 activations (exact path for LM head).
//
// Ports the 4-column batched, sub-block-per-lane structure from
// `grim_dot4_q6k_q81_gemv_sub_v2` while reading raw f32 activations without
// Q8_1 quantization error.
//
// All 32 lanes per wave are active (lane & 7 = 8 sub-blocks per super-block,
// lane >> 3 = 4 super-block slots). Vector float loads and wave shuffles
// replace serial 256-weight loops.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_f32act_gemv_r2(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M,
    int N,
    int K)
{
    const int lane = threadIdx.x; // 0..31
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;
    const bool r1_valid = (row_base + 1 < M);

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const float* a_row0 = act_f32 + (long long)row_base * K;
    const float* a_row1 = act_f32 + (long long)(r1_valid ? (row_base + 1) : row_base) * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);

        float a_sub0[32];
        float a_sub1[32];
        if (sb_valid) {
            const float* a_ptr0 = a_row0 + sb * 256 + sub * 32;
            const float* a_ptr1 = a_row1 + sb * 256 + sub * 32;
            #pragma unroll
            for (int e = 0; e < 32; e++) {
                a_sub0[e] = a_ptr0[e];
                a_sub1[e] = r1_valid ? a_ptr1[e] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 32; e++) {
                a_sub0[e] = 0.0f;
                a_sub1[e] = 0.0f;
            }
        }

        unsigned short d_v[4];
        unsigned short sc_v[4];
        unsigned ql_own_v[4][4];
        unsigned qh_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_v[j]  = *(const unsigned short*)(b_sb + 208);
                sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = qlw[u];
                    qh_own_v[j][u] = qhw[u];
                }
            } else {
                d_v[j]  = 0u;
                sc_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = 0u;
                    qh_own_v[j][u] = 0u;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d  = fp16_to_float_device(d_v[j]);
            const float s0 = (float)(signed char)(sc_v[j] & 0xFFu);
            const float s1 = (float)(signed char)(sc_v[j] >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own_v[j][u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own_v[j][u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own_v[j];
            const unsigned* ql1 = hi_nib ? ql_own_v[j] : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : qh_own_v[j];
            const unsigned* qh1 = q_odd ? qh_own_v[j] : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            float pos0_0 = 0.0f, pos1_0 = 0.0f;
            float pos0_1 = 0.0f, pos1_1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = ql_all[w];
                const unsigned qh = qh_all[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));

                const float fq0 = (float)(((q4 >> 0) & 0xFF) - 32);
                const float fq1 = (float)(((q4 >> 8) & 0xFF) - 32);
                const float fq2 = (float)(((q4 >> 16) & 0xFF) - 32);
                const float fq3 = (float)(((q4 >> 24) & 0xFF) - 32);

                const float dot0 = a_sub0[w * 4 + 0] * fq0
                                 + a_sub0[w * 4 + 1] * fq1
                                 + a_sub0[w * 4 + 2] * fq2
                                 + a_sub0[w * 4 + 3] * fq3;
                const float dot1 = a_sub1[w * 4 + 0] * fq0
                                 + a_sub1[w * 4 + 1] * fq1
                                 + a_sub1[w * 4 + 2] * fq2
                                 + a_sub1[w * 4 + 3] * fq3;

                if (w < 4) { pos0_0 += dot0; pos0_1 += dot1; }
                else       { pos1_0 += dot0; pos1_1 += dot1; }
            }
            if (sb_valid) {
                facc0[j] += d * (s0 * pos0_0 + s1 * pos1_0);
                facc1[j] += d * (s0 * pos0_1 + s1 * pos1_1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            facc1[j] += __shfl_xor(facc1[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) {
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            }
        }
    }
}

// Q6_K Quad-Row Weight Reuse GEMV with f32 activations (R=4, for M >= 3 LM head).
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_f32act_gemv_r4(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M,
    int N,
    int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;
    const int active_rows = (row_base + 4 <= M) ? 4 : (M - row_base);

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);

        unsigned short d_v[4];
        unsigned short sc_v[4];
        unsigned ql_own_v[4][4];
        unsigned qh_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_v[j]  = *(const unsigned short*)(b_sb + 208);
                sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = qlw[u];
                    qh_own_v[j][u] = qhw[u];
                }
            } else {
                d_v[j]  = 0u;
                sc_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = 0u;
                    qh_own_v[j][u] = 0u;
                }
            }
        }

        const int a_off = sb * 256 + sub * 32;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d  = fp16_to_float_device(d_v[j]);
            const float s0 = (float)(signed char)(sc_v[j] & 0xFFu);
            const float s1 = (float)(signed char)(sc_v[j] >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own_v[j][u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own_v[j][u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own_v[j];
            const unsigned* ql1 = hi_nib ? ql_own_v[j] : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : qh_own_v[j];
            const unsigned* qh1 = q_odd ? qh_own_v[j] : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            float pos0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float pos1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (sb_valid) {
                #pragma unroll
                for (int w = 0; w < 8; w++) {
                    const unsigned ql = ql_all[w];
                    const unsigned qh = qh_all[w];
                    const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                    const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                    const int q4 = (int)(nib | (hb << 4));

                    const float fq0 = (float)(((q4 >> 0) & 0xFF) - 32);
                    const float fq1 = (float)(((q4 >> 8) & 0xFF) - 32);
                    const float fq2 = (float)(((q4 >> 16) & 0xFF) - 32);
                    const float fq3 = (float)(((q4 >> 24) & 0xFF) - 32);

                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        if (r < active_rows) {
                            const float* ap = act_f32 + (long long)(row_base + r) * K + a_off + w * 4;
                            const float dot = ap[0] * fq0 + ap[1] * fq1 + ap[2] * fq2 + ap[3] * fq3;
                            if (w < 4) pos0[r] += dot;
                            else       pos1[r] += dot;
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    if (r < active_rows) {
                        facc[r][j] += d * (s0 * pos0[r] + s1 * pos1[r]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        if (r >= active_rows) break;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }

    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            #pragma unroll
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_f32act_gemv(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M,
    int N,
    int K)
{
    const int lane = threadIdx.x; // 0..31
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);

        // Preload the 32 raw f32 activations for this lane's subblock:
        // subblock has 32 values: elements 0..15 in half 0, elements 16..31 in half 1.
        float a_sub[32];
        if (sb_valid) {
            const float* a_ptr = a_row + sb * 256 + sub * 32;
            #pragma unroll
            for (int e = 0; e < 32; e++) {
                a_sub[e] = a_ptr[e];
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 32; e++) {
                a_sub[e] = 0.0f;
            }
        }

        unsigned short d_v[4];
        unsigned short sc_v[4];
        unsigned ql_own_v[4][4];
        unsigned qh_own_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_v[j]  = *(const unsigned short*)(b_sb + 208);
                sc_v[j] = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = qlw[u];
                    qh_own_v[j][u] = qhw[u];
                }
            } else {
                d_v[j]  = 0u;
                sc_v[j] = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own_v[j][u] = 0u;
                    qh_own_v[j][u] = 0u;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d  = fp16_to_float_device(d_v[j]);
            const float s0 = (float)(signed char)(sc_v[j] & 0xFFu);
            const float s1 = (float)(signed char)(sc_v[j] >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own_v[j][u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own_v[j][u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own_v[j];
            const unsigned* ql1 = hi_nib ? ql_own_v[j] : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : qh_own_v[j];
            const unsigned* qh1 = q_odd ? qh_own_v[j] : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            float pos0 = 0.0f, pos1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = ql_all[w];
                const unsigned qh = qh_all[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));

                const int q0 = (q4 >> 0) & 0xFF;
                const int q1 = (q4 >> 8) & 0xFF;
                const int q2 = (q4 >> 16) & 0xFF;
                const int q3 = (q4 >> 24) & 0xFF;

                const float a0 = a_sub[w * 4 + 0];
                const float a1 = a_sub[w * 4 + 1];
                const float a2 = a_sub[w * 4 + 2];
                const float a3 = a_sub[w * 4 + 3];

                const float dot_w = a0 * (float)(q0 - 32)
                                  + a1 * (float)(q1 - 32)
                                  + a2 * (float)(q2 - 32)
                                  + a3 * (float)(q3 - 32);

                if (w < 4) pos0 += dot_w;
                else       pos1 += dot_w;
            }
            if (sb_valid) {
                facc[j] += d * (s0 * pos0 + s1 * pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}

// v2 (2026-12-08): identical math to grim_dot4_q6k_f32act_gemv, but ONE output
// column is staged at a time (#pragma unroll 1 on the column loop, weight
// words loaded inside it) instead of preloading all four into [4][4] arrays.
// The base kernel keeps 4 columns of ql/qh live (~100 VGPRs) which caps
// occupancy for its 32-thread CTAs; this keeps only one column live.
// MEASURED 2026-12-08 and REFUTED: 1.00x at the head shape (n=65536 k=5120:
// 0.884 vs 0.886 ms) - the kernel is DRAM-roofline-bound (310 GB/s ~ peak),
// not occupancy-bound - and it is NOT bit-identical (compiler FMA contraction
// differs). Kept gated OFF (GRIM_Q6K_F32ACT_V2) as a recorded negative.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q6k_f32act_gemv_v2(
    const float* __restrict__ act_f32,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M,
    int N,
    int K)
{
    const int lane = threadIdx.x; // 0..31
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub      = lane & 7;
    const int slot     = lane >> 3;
    const int nh       = sub >> 2;
    const int quarter  = sub & 3;
    const int q_odd    = quarter & 1;
    const bool hi_nib  = (quarter & 2) != 0;
    const int ql_off   = nh * 64 + (q_odd ? 32 : 0) + (hi_nib ? 16 : 0);
    const int qh_off   = 128 + nh * 32 + (q_odd ? 16 : 0);
    const int qh_shift = 2 * quarter;
    const int sc0      = nh * 8 + 2 * quarter;

    const int n_sb = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const float* a_row = act_f32 + (long long)row * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q6K_BYTES;
    const unsigned char* b0 = B_q6k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);

        float a_sub[32];
        if (sb_valid) {
            const float* a_ptr = a_row + sb * 256 + sub * 32;
            #pragma unroll
            for (int e = 0; e < 32; e++) {
                a_sub[e] = a_ptr[e];
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 32; e++) {
                a_sub[e] = 0.0f;
            }
        }

        // One column at a time: no [4][4] live arrays.
        #pragma unroll 1
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            unsigned short d_v, sc_v;
            unsigned ql_own[4], qh_own[4];
            if (sb_valid) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q6K_BYTES;
                d_v  = *(const unsigned short*)(b_sb + 208);
                sc_v = *(const unsigned short*)(b_sb + 192 + sc0);
                const grim_u32_a2* qlw = (const grim_u32_a2*)(b_sb + ql_off);
                const grim_u32_a2* qhw = (const grim_u32_a2*)(b_sb + qh_off);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own[u] = qlw[u];
                    qh_own[u] = qhw[u];
                }
            } else {
                d_v = 0u;
                sc_v = 0u;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    ql_own[u] = 0u;
                    qh_own[u] = 0u;
                }
            }
            const float d  = fp16_to_float_device(d_v);
            const float s0 = (float)(signed char)(sc_v & 0xFFu);
            const float s1 = (float)(signed char)(sc_v >> 8);

            unsigned ql_part[4], qh_part[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                ql_part[u] = (unsigned)__shfl_xor((int)ql_own[u], 2);
                qh_part[u] = (unsigned)__shfl_xor((int)qh_own[u], 1);
            }
            const unsigned* ql0 = hi_nib ? ql_part : ql_own;
            const unsigned* ql1 = hi_nib ? ql_own : ql_part;
            const unsigned* qh0 = q_odd ? qh_part : qh_own;
            const unsigned* qh1 = q_odd ? qh_own : qh_part;
            const unsigned ql_all[8] = {ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3]};
            const unsigned qh_all[8] = {qh0[0], qh0[1], qh0[2], qh0[3], qh1[0], qh1[1], qh1[2], qh1[3]};

            float pos0 = 0.0f, pos1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned ql = ql_all[w];
                const unsigned qh = qh_all[w];
                const unsigned nib = hi_nib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                const unsigned hb = (qh >> qh_shift) & 0x03030303u;
                const int q4 = (int)(nib | (hb << 4));

                const int q0 = (q4 >> 0) & 0xFF;
                const int q1 = (q4 >> 8) & 0xFF;
                const int q2 = (q4 >> 16) & 0xFF;
                const int q3 = (q4 >> 24) & 0xFF;

                const float a0 = a_sub[w * 4 + 0];
                const float a1 = a_sub[w * 4 + 1];
                const float a2 = a_sub[w * 4 + 2];
                const float a3 = a_sub[w * 4 + 3];

                const float dot_w = a0 * (float)(q0 - 32)
                                  + a1 * (float)(q1 - 32)
                                  + a2 * (float)(q2 - 32)
                                  + a3 * (float)(q3 - 32);

                if (w < 4) pos0 += dot_w;
                else       pos1 += dot_w;
            }
            if (sb_valid) {
                facc[j] += d * (s0 * pos0 + s1 * pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// M7.2c: the RETAINED ORACLE for the grim_dot4_q6k_q81_gemv group hoist — the pre-change
// kernel body, verbatim, so the hoist can be gated on BYTE-IDENTICAL
// output instead of a hand oracle. Not on any dispatch path; only
// tests/dot4_kquant_grouped_parity.rs launches it.
extern "C" __global__ void grim_dot4_q6k_q81_gemv_ref(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M,
    int N,
    int K)
{
    const int lane = threadIdx.x; // 0..31
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q6k_superblocks = K / GRIM_Q6K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q6k + (long long)(col_base + j) * n_q6k_superblocks * GRIM_Q6K_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = lane; sb < n_q6k_superblocks; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * GRIM_Q6K_BYTES;

            const unsigned char* ql     = b_sb;
            const unsigned char* qh     = b_sb + 128;
            const signed char*   scales = (const signed char*)(b_sb + 192);
            const unsigned short* d_ptr = (const unsigned short*)(b_sb + 208);
            float d = fp16_to_float_device(d_ptr[0]);

            #pragma unroll
            for (int is_sub = 0; is_sub < 8; ++is_sub) {
                const unsigned char* a_blk = a_sb + is_sub * GRIM_Q8_1_BYTES;
                float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);

                int n = is_sub / 4;
                int quarter = is_sub % 4;
                // is_sub 0..7: for is_sub < 4 (n=0): quarter 0..3
                // scales indexing: sc_idx = n * 8 + (quarter / 2) + 2 * (quarter % 2)... wait,
                // let's use exact formula:
                // quarter = is_sub % 4; n = is_sub / 4;
                // In each 32-element sub-block, l goes from 0..31: is = l/16, so elements 0..15 have is=0, elements 16..31 have is=1.
                // We process two halves of 16 elements:
                #pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    int sc_idx = n * 8 + half16 + 2 * quarter;
                    signed char sc = scales[sc_idx];

                    int pos_dot = 0;
                    float fsum16 = 0.0f;

                    #pragma unroll
                    for (int e16 = 0; e16 < 16; e16 += 4) {
                        int e = half16 * 16 + e16;
                        int a4;
                        __builtin_memcpy(&a4, a_codes + e, 4);

                        fsum16 += (float)a_codes[e + 0] + (float)a_codes[e + 1] + (float)a_codes[e + 2] + (float)a_codes[e + 3];

                        int l0 = e + 0;
                        int l1 = e + 1;
                        int l2 = e + 2;
                        int l3 = e + 3;

                        int ql_off0 = n * 64 + l0 + ((quarter & 1) ? 32 : 0);
                        int ql_off1 = n * 64 + l1 + ((quarter & 1) ? 32 : 0);
                        int ql_off2 = n * 64 + l2 + ((quarter & 1) ? 32 : 0);
                        int ql_off3 = n * 64 + l3 + ((quarter & 1) ? 32 : 0);

                        unsigned char ql0 = ql[ql_off0];
                        unsigned char ql1 = ql[ql_off1];
                        unsigned char ql2 = ql[ql_off2];
                        unsigned char ql3 = ql[ql_off3];

                        int nib0 = (quarter & 2) ? (ql0 >> 4) : (ql0 & 0x0F);
                        int nib1 = (quarter & 2) ? (ql1 >> 4) : (ql1 & 0x0F);
                        int nib2 = (quarter & 2) ? (ql2 >> 4) : (ql2 & 0x0F);
                        int nib3 = (quarter & 2) ? (ql3 >> 4) : (ql3 & 0x0F);

                        int qh0 = (qh[n * 32 + l0] >> (2 * quarter)) & 0x03;
                        int qh1 = (qh[n * 32 + l1] >> (2 * quarter)) & 0x03;
                        int qh2 = (qh[n * 32 + l2] >> (2 * quarter)) & 0x03;
                        int qh3 = (qh[n * 32 + l3] >> (2 * quarter)) & 0x03;

                        int q0 = nib0 | (qh0 << 4);
                        int q1 = nib1 | (qh1 << 4);
                        int q2 = nib2 | (qh2 << 4);
                        int q3 = nib3 | (qh3 << 4);

                        int q4 = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
                        pos_dot = grim_sdot4(a4, q4, pos_dot);
                    }

                    // formula: value_i = d * sc * (q_code - 32)
                    // sum = d * sc * sum(a_i * q_i) - d * sc * 32 * sum(a_i)
                    float sub_res = d * (float)sc * ((float)pos_dot * d_a - 32.0f * (fsum16 * d_a));
                    facc[j] += sub_res;
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// ─── Phase 4.5b: W4A4 dot8 GEMV (gfx12 sudot8, RDNA2/RDNA3 udot8 decomposition) ────
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || \
    defined(__gfx1036__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)

__device__ __forceinline__ float grim_bf16_to_float(unsigned short h) {
    unsigned int bits = ((unsigned int)h) << 16;
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// Mixed-sign 4-bit dot: A nibbles are signed [-8,7], B nibbles unsigned [0,15].
// gfx12 has V_DOT8_I32_IU4 (sudot8). RDNA2 has V_DOT8_I32_I4 / V_DOT8_U32_U4
// but NOT the mixed-sign form: read A as unsigned and subtract 16 times the
// dot of A's nibble-sign bits with B, i.e. signed_a = unsigned_a - 16*bit3(a).
// Integer math only, so this is exact for every nibble pair.
__device__ __forceinline__ int grim_w4a4_dot8(unsigned int a_word, unsigned int b_word, int acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot8(true, a_word, false, b_word, acc, false);
#else
    const unsigned int a_unsigned = a_word;
    const unsigned int a_high = (a_word >> 3) & 0x11111111u;
    return acc
        + (int)__builtin_amdgcn_udot8(a_unsigned, b_word, 0u, false)
        - 16 * (int)__builtin_amdgcn_udot8(a_high, b_word, 0u, false);
#endif
}

#define GRIM_U4_GROUP_SIZE 128

// Quantize A [M, K] -> packed SIGNED-symmetric 4-bit nibbles + scale + sum of
// codes per 128-element group.
// 128 floats -> 16 uint32 words (each word packs 8 signed 4-bit nibbles
// little-endian, two's complement; the dot8 consumer reads A signed).
extern "C" __global__ void grim_quantize_u4_group128(
    const float* __restrict__ src,
    unsigned int* __restrict__ dst_codes,
    float* __restrict__ dst_scales,
    int* __restrict__ dst_sums,
    int K,
    int n_rows)
{
    const int global_blk = blockIdx.x;
    const int n_groups = K / GRIM_U4_GROUP_SIZE;
    const int row = global_blk / n_groups;
    const int grp = global_blk % n_groups;
    if (row >= n_rows) return;

    const int tid = threadIdx.x; // Block size 32: each thread handles 4 floats
    const float* grp_src = src + (long long)row * K + grp * GRIM_U4_GROUP_SIZE;
    unsigned int* grp_dst_codes = dst_codes + ((long long)row * n_groups + grp) * 16;

    float v0 = grp_src[tid * 4 + 0];
    float v1 = grp_src[tid * 4 + 1];
    float v2 = grp_src[tid * 4 + 2];
    float v3 = grp_src[tid * 4 + 3];

    float local_max = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fabsf(v2)), fabsf(v3));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, mask));
    }

    const float d = local_max / 7.0f;
    const float inv_d = (local_max > 1e-9f) ? (7.0f / local_max) : 0.0f;

    // Signed-symmetric codes in [-8, 7]: negative activations survive as
    // negative nibbles (two's complement) instead of clamping to 0. The
    // packing below is bit-identical either way -- (unsigned char) of a
    // negative signed char is modulo 256 -- so only the range and the scale
    // change, not the layout. -8 is never emitted (symmetric range); the
    // dot8 consumer reads A signed (see grim_dot8_w4a4_gemv).
    signed char q0 = (signed char)fminf(fmaxf(__builtin_roundf(v0 * inv_d), -8.0f), 7.0f);
    signed char q1 = (signed char)fminf(fmaxf(__builtin_roundf(v1 * inv_d), -8.0f), 7.0f);
    signed char q2 = (signed char)fminf(fmaxf(__builtin_roundf(v2 * inv_d), -8.0f), 7.0f);
    signed char q3 = (signed char)fminf(fmaxf(__builtin_roundf(v3 * inv_d), -8.0f), 7.0f);

    int thread_sum = (int)q0 + (int)q1 + (int)q2 + (int)q3;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        thread_sum += __shfl_xor(thread_sum, mask);
    }

    if (tid == 0) {
        dst_scales[(long long)row * n_groups + grp] = d;
        dst_sums[(long long)row * n_groups + grp] = thread_sum;
    }

    // Pack 8 nibbles into 16 words across the 32 threads.
    // Thread 2*i supplies bits 0..15, thread 2*i+1 supplies bits 16..31.
    // Mask to nibbles explicitly: signed-char promotion sign-extends, so
    // shifting a negative q without masking would corrupt upper bits.
    unsigned int half_word = (((unsigned int)(unsigned char)q0) & 0xFu)
        | ((((unsigned int)(unsigned char)q1) & 0xFu) << 4)
        | ((((unsigned int)(unsigned char)q2) & 0xFu) << 8)
        | ((((unsigned int)(unsigned char)q3) & 0xFu) << 12);
    unsigned int other_half = __shfl_xor(half_word, 1);
    if ((tid & 1) == 0) {
        unsigned int word = half_word | (other_half << 16);
        grp_dst_codes[tid / 2] = word;
    }
}


extern "C" __global__ void grim_dot8_w4a4_gemv(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_groups = K / 128;
    const unsigned int* a_codes_row = A_codes + (long long)row * n_groups * 16;
    const float* a_scales_row = A_scales + (long long)row * n_groups;
    const int* a_sums_row = A_sums + (long long)row * n_groups;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const int words_per_col = K / 8;

    const unsigned int* b_cols[4];
    const unsigned short* b_scales_col[4];
    const unsigned char* b_zeros_col[4];

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j < active_cols) {
            int col = col_base + j;
            b_cols[j] = B_qweight + (long long)col * words_per_col;
            b_scales_col[j] = B_scales + (long long)col * n_groups;
            b_zeros_col[j] = B_zeros + (long long)col * n_groups;
        } else {
            b_cols[j] = nullptr;
            b_scales_col[j] = nullptr;
            b_zeros_col[j] = nullptr;
        }
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = lane; g < n_groups; g += 32) {
        float d_a = a_scales_row[g];
        int sum_qa = a_sums_row[g];
        const unsigned int* a_grp = a_codes_row + g * 16;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            float d_b = grim_bf16_to_float(b_scales_col[j][g]);
            int z_b = (int)b_zeros_col[j][g];
            const unsigned int* b_grp = b_cols[j] + g * 16;

            int iacc = 0;
            #pragma unroll
            for (int w = 0; w < 16; w++) {
                unsigned int a_word = a_grp[w];
                unsigned int b_word = b_grp[w];
                // A signed (symmetric [-8, 7] nibbles), B unsigned (0-15 with
                // zero point): the mixed-sign dot the W4A4 format requires.
                iacc = grim_w4a4_dot8(a_word, b_word, iacc);
            }

            // Two-dot zero-point algebraic formulation:
            // sum_i (A_i * W_i) = d_a * d_b * (iacc - z_b * sum_qa)
            float grp_val = d_a * d_b * (float)(iacc - z_b * sum_qa);
            facc[j] += grp_val;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc[j] += __shfl_xor(facc[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


extern "C" __global__ void __launch_bounds__(128) grim_dot8_w4a4_gemv_v5(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave    = threadIdx.x >> 5;         // 0..3
    const int lane    = threadIdx.x & 31;         // wave-local lane 0..31
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row      = blockIdx.y;

    if (row >= M || col_base >= N) return;

    const int n_groups = K / 128;
    const unsigned int* a_codes_row = A_codes + (long long)row * n_groups * 16;
    const float* a_scales_row = A_scales + (long long)row * n_groups;
    const int* a_sums_row = A_sums + (long long)row * n_groups;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const int words_per_col = K / 8;

    const unsigned int* b_cols[4];
    const unsigned short* b_scales_col[4];
    const unsigned char* b_zeros_col[4];

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col = col_base + ((j < active_cols) ? j : 0);
        b_cols[j] = B_qweight + (long long)col * words_per_col;
        b_scales_col[j] = B_scales + (long long)col * n_groups;
        b_zeros_col[j] = B_zeros + (long long)col * n_groups;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // v5: ONE predicated loop replaces v3's fast loop + scalar tail. Same
    // per-lane ascending group order and the same uint2 loads — only the
    // tail's scalar iterations become full-width predicated steps, so no
    // lane ever idles on the last <128 groups and the unroll covers them.
    for (int g = lane; g < n_groups; g += 128) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const int gu = g + u * 32;
            if (gu >= n_groups) break;   // ascending: later u only larger
            const float d_a = a_scales_row[gu];
            const int sum_qa = a_sums_row[gu];
            const uint4* a_v4 = (const uint4*)(a_codes_row + gu * 16);
            const uint4 av0 = a_v4[0];
            const uint4 av1 = a_v4[1];
            const uint4 av2 = a_v4[2];
            const uint4 av3 = a_v4[3];
            const unsigned int aw[16] = {
                av0.x, av0.y, av0.z, av0.w,
                av1.x, av1.y, av1.z, av1.w,
                av2.x, av2.y, av2.z, av2.w,
                av3.x, av3.y, av3.z, av3.w
            };

            unsigned short b_sc_raw[4];
            unsigned char b_zr_raw[4];
            uint2 bv[4][8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                b_sc_raw[j] = b_scales_col[j][gu];
                b_zr_raw[j] = b_zeros_col[j][gu];
                const uint2* b_v2 = (const uint2*)(b_cols[j] + gu * 16);
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    bv[j][v] = b_v2[v];
                }
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const float d_b = grim_bf16_to_float(b_sc_raw[j]);
                const int z_b = (int)b_zr_raw[j];
                int iacc = 0;
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    iacc = grim_w4a4_dot8(aw[v * 2 + 0], bv[j][v].x, iacc);
                    iacc = grim_w4a4_dot8(aw[v * 2 + 1], bv[j][v].y, iacc);
                }
                facc[j] += d_a * d_b * (float)(iacc - z_b * sum_qa);
            }
        }
    }


    // Per-wave butterfly: default width = warpSize(32) segments the block into
    // 4 waves, so each wave reduces its own 4 columns (verbatim v2 line).
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc[j] += __shfl_xor(facc[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// WhiteCrow v6: Multi-Row (R=2) dot8 GEMV:
// Processes 2 activation rows per blockIdx.y, loading 4 columns of B weights ONCE
// and computing dual dot8 accumulations into facc0[4] and facc1[4].
extern "C" __global__ void __launch_bounds__(128) grim_dot8_w4a4_gemv_rows_r2(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;         // 0..3
    const int lane     = threadIdx.x & 31;         // wave-local lane 0..31
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 2;

    if (row_base >= M || col_base >= N) return;
    const bool r1_valid = (row_base + 1 < M);

    const int n_groups = K / 128;
    const unsigned int* a_codes_row0 = A_codes + (long long)row_base * n_groups * 16;
    const unsigned int* a_codes_row1 = A_codes + (long long)(r1_valid ? (row_base + 1) : row_base) * n_groups * 16;
    const float* a_scales_row0 = A_scales + (long long)row_base * n_groups;
    const float* a_scales_row1 = A_scales + (long long)(r1_valid ? (row_base + 1) : row_base) * n_groups;
    const int* a_sums_row0 = A_sums + (long long)row_base * n_groups;
    const int* a_sums_row1 = A_sums + (long long)(r1_valid ? (row_base + 1) : row_base) * n_groups;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const int words_per_col = K / 8;

    const unsigned int* b_cols[4];
    const unsigned short* b_scales_col[4];
    const unsigned char* b_zeros_col[4];

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col = col_base + ((j < active_cols) ? j : 0);
        b_cols[j] = B_qweight + (long long)col * words_per_col;
        b_scales_col[j] = B_scales + (long long)col * n_groups;
        b_zeros_col[j] = B_zeros + (long long)col * n_groups;
    }

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = lane; g < n_groups; g += 128) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const int gu = g + u * 32;
            if (gu >= n_groups) break;

            const float d_a0 = a_scales_row0[gu];
            const float d_a1 = a_scales_row1[gu];
            const int sum_qa0 = a_sums_row0[gu];
            const int sum_qa1 = a_sums_row1[gu];

            const uint4* a_v4_0 = (const uint4*)(a_codes_row0 + gu * 16);
            const uint4* a_v4_1 = (const uint4*)(a_codes_row1 + gu * 16);

            const uint4 av0_0 = a_v4_0[0], av1_0 = a_v4_0[1], av2_0 = a_v4_0[2], av3_0 = a_v4_0[3];
            const uint4 av0_1 = a_v4_1[0], av1_1 = a_v4_1[1], av2_1 = a_v4_1[2], av3_1 = a_v4_1[3];

            const unsigned int aw0[16] = {
                av0_0.x, av0_0.y, av0_0.z, av0_0.w,
                av1_0.x, av1_0.y, av1_0.z, av1_0.w,
                av2_0.x, av2_0.y, av2_0.z, av2_0.w,
                av3_0.x, av3_0.y, av3_0.z, av3_0.w
            };

            const unsigned int aw1[16] = {
                av0_1.x, av0_1.y, av0_1.z, av0_1.w,
                av1_1.x, av1_1.y, av1_1.z, av1_1.w,
                av2_1.x, av2_1.y, av2_1.z, av2_1.w,
                av3_1.x, av3_1.y, av3_1.z, av3_1.w
            };

            unsigned short b_sc_raw[4];
            unsigned char b_zr_raw[4];
            uint2 bv[4][8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                b_sc_raw[j] = b_scales_col[j][gu];
                b_zr_raw[j] = b_zeros_col[j][gu];
                const uint2* b_v2 = (const uint2*)(b_cols[j] + gu * 16);
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    bv[j][v] = b_v2[v];
                }
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const float d_b = grim_bf16_to_float(b_sc_raw[j]);
                const int z_b = (int)b_zr_raw[j];
                int iacc0 = 0;
                int iacc1 = 0;
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    iacc0 = grim_w4a4_dot8(aw0[v * 2 + 0], bv[j][v].x, iacc0);
                    iacc0 = grim_w4a4_dot8(aw0[v * 2 + 1], bv[j][v].y, iacc0);
                    if (r1_valid) {
                        iacc1 = grim_w4a4_dot8(aw1[v * 2 + 0], bv[j][v].x, iacc1);
                        iacc1 = grim_w4a4_dot8(aw1[v * 2 + 1], bv[j][v].y, iacc1);
                    }
                }
                facc0[j] += d_a0 * d_b * (float)(iacc0 - z_b * sum_qa0);
                if (r1_valid) {
                    facc1[j] += d_a1 * d_b * (float)(iacc1 - z_b * sum_qa1);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) {
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
            }
        }
    }
}

// Bake-off prototypes (2026-12-13, quest Q9): the R=2 kernel above generalized
// to any row count. The B words for the group are loaded ONCE, then each row
// loads only its own A words and runs the dots against the shared B registers.
// Same math and accumulation order as rows_r2 per row, so r4/r8 outputs must
// agree with the shipped kernels to f32 association noise.
#define GRIM_W4A4_ROWS_KERNEL(NAME, R) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
    const unsigned int* __restrict__ A_codes, \
    const float* __restrict__ A_scales, \
    const int* __restrict__ A_sums, \
    const unsigned int* __restrict__ B_qweight, \
    const unsigned short* __restrict__ B_scales, \
    const unsigned char* __restrict__ B_zeros, \
    float* __restrict__ C, int M, int N, int K) \
{ \
    const int wave     = threadIdx.x >> 5; \
    const int lane     = threadIdx.x & 31; \
    const int col_base = blockIdx.x * 16 + wave * 4; \
    const int row_base = blockIdx.y * (R); \
    if (row_base >= M || col_base >= N) return; \
    const int n_groups = K / 128; \
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base); \
    const int words_per_col = K / 8; \
    const unsigned int* b_cols[4]; \
    const unsigned short* b_scales_col[4]; \
    const unsigned char* b_zeros_col[4]; \
    _Pragma("unroll") \
    for (int j = 0; j < 4; j++) { \
        int col = col_base + ((j < active_cols) ? j : 0); \
        b_cols[j] = B_qweight + (long long)col * words_per_col; \
        b_scales_col[j] = B_scales + (long long)col * n_groups; \
        b_zeros_col[j] = B_zeros + (long long)col * n_groups; \
    } \
    float facc[R][4]; \
    _Pragma("unroll") \
    for (int r = 0; r < (R); ++r) \
        _Pragma("unroll") \
        for (int j = 0; j < 4; ++j) facc[r][j] = 0.0f; \
    for (int g = lane; g < n_groups; g += 128) { \
        _Pragma("unroll") \
        for (int u = 0; u < 4; u++) { \
            const int gu = g + u * 32; \
            if (gu >= n_groups) break; \
            unsigned short b_sc_raw[4]; \
            unsigned char b_zr_raw[4]; \
            uint2 bv[4][8]; \
            _Pragma("unroll") \
            for (int j = 0; j < 4; j++) { \
                b_sc_raw[j] = b_scales_col[j][gu]; \
                b_zr_raw[j] = b_zeros_col[j][gu]; \
                const uint2* b_v2 = (const uint2*)(b_cols[j] + gu * 16); \
                _Pragma("unroll") \
                for (int v = 0; v < 8; v++) bv[j][v] = b_v2[v]; \
            } \
            _Pragma("unroll") \
            for (int r = 0; r < (R); ++r) { \
                const int row = row_base + r; \
                if (row >= M) continue; \
                const float d_a = A_scales[(long long)row * n_groups + gu]; \
                const int sum_qa = A_sums[(long long)row * n_groups + gu]; \
                const uint4* a_v4 = (const uint4*)(A_codes \
                    + (long long)row * n_groups * 16 + gu * 16); \
                const uint4 av0 = a_v4[0], av1 = a_v4[1]; \
                const uint4 av2 = a_v4[2], av3 = a_v4[3]; \
                const unsigned int aw[16] = { \
                    av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w, \
                    av2.x, av2.y, av2.z, av2.w, av3.x, av3.y, av3.z, av3.w \
                }; \
                _Pragma("unroll") \
                for (int j = 0; j < 4; j++) { \
                    if (j >= active_cols) break; \
                    const float d_b = grim_bf16_to_float(b_sc_raw[j]); \
                    const int z_b = (int)b_zr_raw[j]; \
                    int iacc = 0; \
                    _Pragma("unroll") \
                    for (int v = 0; v < 8; v++) { \
                        iacc = grim_w4a4_dot8(aw[v * 2 + 0], bv[j][v].x, iacc); \
                        iacc = grim_w4a4_dot8(aw[v * 2 + 1], bv[j][v].y, iacc); \
                    } \
                    facc[r][j] += d_a * d_b * (float)(iacc - z_b * sum_qa); \
                } \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (int r = 0; r < (R); ++r) { \
        _Pragma("unroll") \
        for (int j = 0; j < 4; j++) { \
            _Pragma("unroll") \
            for (int off = 16; off > 0; off >>= 1) facc[r][j] += __shfl_xor(facc[r][j], off); \
        } \
    } \
    if (lane == 0) { \
        _Pragma("unroll") \
        for (int r = 0; r < (R); ++r) { \
            const int row = row_base + r; \
            if (row >= M) continue; \
            _Pragma("unroll") \
            for (int j = 0; j < active_cols; j++) \
                C[(long long)row * N + col_base + j] = facc[r][j]; \
        } \
    } \
}
GRIM_W4A4_ROWS_KERNEL(grim_dot8_w4a4_gemv_rows_r4, 4)
GRIM_W4A4_ROWS_KERNEL(grim_dot8_w4a4_gemv_rows_r8, 8)

// ─── WhiteCrowX: W4A4 through the 16x16x32 IU4 WMMA ─────────────────────────
//
// Same 128-value group as the dot8 arm (64 B u4 codes + bf16 scale + u8 zero),
// consumed by V_WMMA_I32_16X16X32_IU4. The gfx12 IU4 ABI: lane l supplies 16
// nibbles of A row l%16 (K range 16*(l/16)..+15) and 16 nibbles of B column
// l%16 (same K range); lane l owns C rows 8*(l/16)+j for j=0..7 at column l%16.
// A 128-group is four K=32 fragments; fragment f is the group's bytes
// 16f..16f+15, and lane l reads the 8 bytes at 16f + 8*(l/16) of every group -
// the fragment order the host oracle in device/compute/dot_gemv.rs pins to the
// base WhiteCrow nibble order. One wave computes a full 16x16 output tile, so
// there is no cross-lane reduction. The u8 zero is applied as the exact
// integer correction C = sum(nib*a) - zero*sum(a) per group, in f32 after the
// group's four fragments (the WMMA accumulator is i32 and exact).
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef int grim_wcx_v2i __attribute__((ext_vector_type(2)));
typedef int grim_wcx_v4i __attribute__((ext_vector_type(4)));
typedef int grim_wcx_v8i __attribute__((ext_vector_type(8)));

// Load fragments 2p and 2p+1 of one 64-byte group slice in one 16-byte read
// per lane: lanes 0-15 read bytes [32p, 32p+16), lanes 16-31 read
// [32p+16, 32p+32) - both halves of the SAME 32-byte sector, so the
// coalescer issues one request per column instead of one per half (the
// baseline 8-byte form requested every sector twice). Each lane receives a
// full fragment but only its half's 8 bytes are its operand; the missing
// 8-byte word is swapped between the halves. `src` must be 16-byte aligned
// at the group base: the address is 32p + 16*half, never 8 + 32p.
__device__ __forceinline__ void grim_wcx_load_pair(
    const unsigned char* src, int half, int p,
    grim_wcx_v2i& f_even, grim_wcx_v2i& f_odd)
{
    const grim_wcx_v4i raw = *(const grim_wcx_v4i*)(src + 32 * p + 16 * half);
    const grim_wcx_v2i lo = {raw.x, raw.y};
    const grim_wcx_v2i hi = {raw.z, raw.w};
    // Each half needs only one 8-byte word from its partner: the lower half
    // wants the partner's lo, the upper half the partner's hi. Sending a
    // half-selected word costs one shuffle per dword instead of two.
    grim_wcx_v2i sel, xch;
    sel.x = half ? lo.x : hi.x;
    sel.y = half ? lo.y : hi.y;
    xch.x = __shfl_xor(sel.x, 16);
    xch.y = __shfl_xor(sel.y, 16);
    f_even = half ? xch : lo;
    f_odd = half ? hi : xch;
}

// NIN = weight tiles per wave, R = 16-row A tiles per wave. The activation
// fragments are loaded once per group and reused across NIN independent 16x16
// WMMA chains, and the weight fragments are reused across R row tiles, so the
// two streams are amortized NIN and R ways respectively.
template <int NIN, int R>
__device__ __forceinline__ void grim_wcx_body(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K, int row0, int col0)
{
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;               // K half inside a K=32 fragment
    const int axis = lane & 15;               // A row / B column
    const int n_groups = K / 128;
    const int words_per_col = K / 8;

    // Walked pointers, not index arithmetic: every address below advances by
    // one group per iteration, which keeps the 64-bit address adds (and their
    // VCC serialization) out of the inner loop.
    const unsigned char* ap[R];
    const float* dap[R];
    const int* sap[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ar = row0 + r * 16 + axis;
        const int arow = (ar < M) ? ar : (M - 1);
        ap[r] = (const unsigned char*)(A_codes + (long long)arow * n_groups * 16);
        dap[r] = A_scales + (long long)arow * n_groups;
        sap[r] = A_sums + (long long)arow * n_groups;
    }

    const unsigned char* bp[NIN];
    const unsigned short* dbp[NIN];
    const unsigned char* zbp[NIN];
    #pragma unroll
    for (int t = 0; t < NIN; ++t) {
        const int bc = (col0 + t * 16 + axis < N) ? (col0 + t * 16 + axis) : (N - 1);
        bp[t] = (const unsigned char*)(B_qweight + (long long)bc * words_per_col);
        dbp[t] = B_scales + (long long)bc * n_groups;
        zbp[t] = B_zeros + (long long)bc * n_groups;
    }

    float facc[R][NIN][8];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NIN; ++t)
            #pragma unroll
            for (int j = 0; j < 8; ++j) facc[r][t][j] = 0.0f;

    for (int g = 0; g < n_groups; ++g) {
        grim_wcx_v8i acc[R][NIN];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NIN; ++t)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[r][t][j] = 0;

        grim_wcx_v2i afrag[R][4];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int p = 0; p < 2; ++p)
                grim_wcx_load_pair(ap[r], half, p, afrag[r][2 * p], afrag[r][2 * p + 1]);

        #pragma unroll
        for (int t = 0; t < NIN; ++t) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                grim_wcx_v2i fe, fo;
                grim_wcx_load_pair(bp[t], half, p, fe, fo);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                        true, afrag[r][2 * p], false, fe, acc[r][t], false);
                    acc[r][t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                        true, afrag[r][2 * p + 1], false, fo, acc[r][t], false);
                }
            }
        }

        float db[NIN];
        int zb[NIN];
        #pragma unroll
        for (int t = 0; t < NIN; ++t) {
            db[t] = grim_bf16_to_float(*dbp[t]);
            zb[t] = (int)*zbp[t];
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float da_own = *dap[r];
            const int sa_own = *sap[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int src = 8 * half + j;
                const float da = __shfl(da_own, src);
                const int sa = __shfl(sa_own, src);
                #pragma unroll
                for (int t = 0; t < NIN; ++t)
                    facc[r][t][j] += da * db[t] * ((float)acc[r][t][j] - (float)zb[t] * (float)sa);
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            ap[r] += 64;
            ++dap[r];
            ++sap[r];
        }
        #pragma unroll
        for (int t = 0; t < NIN; ++t) {
            bp[t] += 64;
            ++dbp[t];
            ++zbp[t];
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NIN; ++t) {
            const int cc = col0 + t * 16 + axis;
            if (cc >= N) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rr = row0 + r * 16 + 8 * half + j;
                if (rr < M) C[(long long)rr * N + cc] = facc[r][t][j];
            }
        }
}

// One entry per (NIN, R) variant. Large M: the waves take 16*R-row bands of the
// same columns (four waves per block at M<128, eight above), so the weight
// stream is shared by the block through L1 and each wave amortizes its A
// fragments over NIN 16-column tiles and its B fragments over R row tiles.
// Small M: rows are scarce, so waves split N instead and each keeps one tile.
template <int NIN, int R>
__device__ __forceinline__ void grim_wcx_entry(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;
    const int nwaves = blockDim.x >> 5;
    if (M >= 64) {
        const int row0 = (blockIdx.y * nwaves + wave) * 16 * R;
        if (row0 >= M) return;
        grim_wcx_body<NIN, R>(A_codes, A_scales, A_sums, B_qweight, B_scales, B_zeros, C,
                              M, N, K, row0, blockIdx.x * 16 * NIN);
    } else {
        const int row0 = blockIdx.y * 16;
        const int col0 = (blockIdx.x * nwaves + wave) * 16;
        if (row0 >= M || col0 >= N) return;
        grim_wcx_body<1, 1>(A_codes, A_scales, A_sums, B_qweight, B_scales, B_zeros, C,
                            M, N, K, row0, col0);
    }
}

extern "C" __global__ void __launch_bounds__(256) grim_whitecrow_x_gemv(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_wcx_entry<4, 1>(A_codes, A_scales, A_sums, B_qweight, B_scales, B_zeros, C, M, N, K);
}

// Two row tiles per wave: the weight fragments serve 32 output rows.
extern "C" __global__ void __launch_bounds__(256) grim_whitecrow_x_gemv_r2(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_wcx_entry<4, 2>(A_codes, A_scales, A_sums, B_qweight, B_scales, B_zeros, C, M, N, K);
}

// Eight column tiles per wave: the activation gather serves 128 columns.
extern "C" __global__ void __launch_bounds__(256) grim_whitecrow_x_gemv_n8(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_wcx_entry<8, 1>(A_codes, A_scales, A_sums, B_qweight, B_scales, B_zeros, C, M, N, K);
}

// Four row tiles, two column tiles: the balanced reuse point.
extern "C" __global__ void __launch_bounds__(256) grim_whitecrow_x_gemv_r4(
    const unsigned int* __restrict__ A_codes,
    const float* __restrict__ A_scales,
    const int* __restrict__ A_sums,
    const unsigned int* __restrict__ B_qweight,
    const unsigned short* __restrict__ B_scales,
    const unsigned char* __restrict__ B_zeros,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_wcx_entry<2, 4>(A_codes, A_scales, A_sums, B_qweight, B_scales, B_zeros, C, M, N, K);
}
#endif // gfx1200/gfx1201 IU4 WMMA

#endif // RDNA2 (udot8 decomposition) or gfx12 (native sudot8)

// Harness probes for the true-cold W4A4 A/B (corvid_w4a4_true_cold_ab):
// an EMPTY kernel gives the launch+sync floor of the per-iteration timing
// pattern, and a read-only streaming kernel over the same rotating weight
// copies gives the machine's DRAM ceiling under the identical pattern.
// With both, a kernel's GB/s can be judged against a measured ceiling
// instead of an assumed one.
extern "C" __global__ void grim_empty_probe() {}

// Reads `words` u32 as 4 x uint4 per thread (64 B, coalesced across the
// block) and folds them into a checksum that can never fire its publish
// branch, so the loads are live but nothing is written.
extern "C" __global__ void grim_stream_read_probe(
    const unsigned int* __restrict__ src,
    float* __restrict__ out,
    long long words)
{
    const long long i0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    float acc = 0.0f;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const long long idx = i0 + v * 4;
        if (idx < words) {
            const uint4 w = *(const uint4*)(src + idx);
            acc += (float)((w.x ^ w.y ^ w.z ^ w.w) & 0xFFFF);
        }
    }
    if (acc == 1.0e38f) {
        out[0] = acc;   // never taken; defeats dead-code elimination
    }
}

// ForestRaven decode/prefill GEMV: F32 activations quantized in-register
// (per-32-block absmax, full-fp32 scale) against per-row absmax INT8 weights
// in the framed blob ([u64 codes_len][codes N*K][u64 scales_len][scales N]).
//
// One scale multiply per output (d_a[block] * s_b[row]) instead of Q8_0's
// per-32-block B scales: the B scale stream is N fp32, not N*K/32 fp16.
// Integer accumulation via grim_sdot4 (V_DOT4_I32_IU8 on RDNA3/4), so the
// dots are exact and the only rounding is the final float scaling -- the
// host reference mirrors the in-register A quantization bit-for-bit and the
// residual is pure float-association noise.
//
// Caller contract (checked host-side in the launcher, not here): K % 32 == 0
// (block loop strides 32) and blob total == 16 + N*K + 4*N. A tail K would
// read past the codes segment into the scales stream -- numerically silent,
// so the gate lives on the host where it can refuse. N tails are handled
// via active_cols; M rows via blockIdx.y like the Q8_0 GEMV above.
//
// Measured (RX 9070 XT, gfx1200, n=k=4096, `forest_dispatch_bench`):
//   m=1 :  31.2 us, 538 GB/s -- 2.04x over the same-class Q8_0 dot4 GEMV
//         (63.5 us, 264 GB/s). The win is structural: one fp32 scale per row
//         instead of per-32-block fp16 scales, so the inner loop carries no
//         scale traffic and no fp16->fp32 conversions.
//   m=16: 191.8 us,  87.5 GB/s -- 2.60x over Q8_0 (497.7 us, 33.7 GB/s).
// Graph-capture safe (caller-owned buffers only, single launch, no scratch).
extern "C" __global__ void grim_dot4_forest_gemv(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    // Frame parse by arithmetic: the host validated the total size, so these
    // offsets are exact without reading the length prefixes.
    const signed char* Bcodes = (const signed char*)(Bblob + 8);
    const float* Bscales = (const float*)(Bblob + 8 + (long long)N * K + 8);

    const float* a_row = A + (long long)row * K;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    float s_b[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
        s_b[j] = (j < active_cols) ? Bscales[col_base + j] : 0.0f;

    const int n_blocks = K / 32;
    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_blocks; blk += 32) {
        const float* blk_src = a_row + (long long)blk * 32;

        // 1. Per-32-block activation absmax. Full-fp32 scale, deliberately
        // NOT fp16-rounded: unlike Q8_0/Q8_1 the A scale is ephemeral (never
        // stored), so rounding it would lose precision for nothing. The host
        // reference uses the same unrounded scale.
        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 32; e++)
            amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
        const float d_a   = amax / 127.0f;
        // Reciprocal-multiply, not divide-per-element: matches the host
        // reference's formula bit-for-bit (same ops, same order), and the
        // Q8_0 f32act kernel above does the same. Zero block -> all-zero
        // codes and zero scale: contributes exactly 0, no NaN.
        const float inv_a = (amax == 0.0f) ? 0.0f : (127.0f / amax);

        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_a);
            signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_a);
            signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_a);
            signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_a);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            // B codes are dense row-major: row (col_base+j) starts at
            // (col_base+j)*K, block blk at +blk*32. No per-block scale to
            // load -- one s_b[j] for the whole row, hoisted above.
            const signed char* b_blk =
                Bcodes + (long long)(col_base + j) * K + (long long)blk * 32;
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                int b4;
                __builtin_memcpy(&b4, b_blk + p * 4, 4);
                iacc = grim_sdot4(a4_reg[p], b4, iacc);
            }
            facc[j] += (float)iacc * d_a * s_b[j];
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// Step 2.2 (#1 + #2): ForestRaven GEMV v2 with 4-column load batching +
// 8-byte `uint2` vector loads (Bcodes is at `Bblob + 8`, which is 8-byte
// aligned for every `K % 32 == 0`). 100% bit-identical to `grim_dot4_forest_gemv`.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_forest_gemv_v2(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const signed char* Bcodes = (const signed char*)(Bblob + 8);
    const float* Bscales = (const float*)(Bblob + 8 + (long long)N * K + 8);
    const float* a_row = A + (long long)row * K;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    float s_b[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
        s_b[j] = (j < active_cols) ? Bscales[col_base + j] : 0.0f;

    const int n_blocks = K / 32;
    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_blocks; blk += 32) {
        // v8 B-first load ordering: issue all 4 columns' `uint2` weight loads
        // BEFORE reading and dynamic-quantizing A (`amax` + `__builtin_roundf`),
        // hiding B DRAM latency behind in-register A quantization.
        uint2 b_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const uint2* b2p =
                    (const uint2*)(Bcodes + (long long)(col_base + j) * K + (long long)blk * 32);
                b_v[j][0] = b2p[0];
                b_v[j][1] = b2p[1];
                b_v[j][2] = b2p[2];
                b_v[j][3] = b2p[3];
            } else {
                b_v[j][0] = make_uint2(0u, 0u);
                b_v[j][1] = make_uint2(0u, 0u);
                b_v[j][2] = make_uint2(0u, 0u);
                b_v[j][3] = make_uint2(0u, 0u);
            }
        }

        const float* blk_src = a_row + (long long)blk * 32;

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 32; e++)
            amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
        const float d_a   = amax / 127.0f;
        const float inv_a = (amax == 0.0f) ? 0.0f : (127.0f / amax);

        int a4_reg[8];
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_a);
            signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_a);
            signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_a);
            signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_a);
            a4_reg[p] = (int)((unsigned char)q0) |
                        ((int)((unsigned char)q1) << 8) |
                        ((int)((unsigned char)q2) << 16) |
                        ((int)((unsigned char)q3) << 24);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const int bw[8] = {
                (int)b_v[j][0].x, (int)b_v[j][0].y,
                (int)b_v[j][1].x, (int)b_v[j][1].y,
                (int)b_v[j][2].x, (int)b_v[j][2].y,
                (int)b_v[j][3].x, (int)b_v[j][3].y
            };
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                iacc = grim_sdot4(a4_reg[p], bw[p], iacc);
            }
            facc[j] += (float)iacc * d_a * s_b[j];
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// v9 multi-row hoisted-B ForestRaven GEMV: one wave loads 4 B columns ONCE per
// 32-element block and dots them against R activation rows (`facc[R][4]`),
// amortizing B DRAM reads by R while remaining 100% bit-identical to `v2`.
template <int R>
__device__ __forceinline__ void grim_dot4_forest_gemv_rows_impl(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * R;
    const int lane     = threadIdx.x;

    if (row_base >= M || col_base >= N) return;

    const signed char* Bcodes = (const signed char*)(Bblob + 8);
    const float* Bscales = (const float*)(Bblob + 8 + (long long)N * K + 8);

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const int active_rows = (row_base + R <= M) ? R : (M - row_base);
    float s_b[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
        s_b[j] = (j < active_cols) ? Bscales[col_base + j] : 0.0f;

    const int n_blocks = K / 32;
    float facc[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            facc[r][j] = 0.0f;
        }
    }

    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint2 b_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const uint2* b2p =
                    (const uint2*)(Bcodes + (long long)(col_base + j) * K + (long long)blk * 32);
                b_v[j][0] = b2p[0];
                b_v[j][1] = b2p[1];
                b_v[j][2] = b2p[2];
                b_v[j][3] = b2p[3];
            } else {
                b_v[j][0] = make_uint2(0u, 0u);
                b_v[j][1] = make_uint2(0u, 0u);
                b_v[j][2] = make_uint2(0u, 0u);
                b_v[j][3] = make_uint2(0u, 0u);
            }
        }

        int bw[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            bw[j][0] = (int)b_v[j][0].x;
            bw[j][1] = (int)b_v[j][0].y;
            bw[j][2] = (int)b_v[j][1].x;
            bw[j][3] = (int)b_v[j][1].y;
            bw[j][4] = (int)b_v[j][2].x;
            bw[j][5] = (int)b_v[j][2].y;
            bw[j][6] = (int)b_v[j][3].x;
            bw[j][7] = (int)b_v[j][3].y;
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < active_rows) {
                const float* blk_src = A + (long long)(row_base + r) * K + (long long)blk * 32;

                float amax = 0.0f;
                #pragma unroll
                for (int e = 0; e < 32; e++)
                    amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
                const float d_a   = amax / 127.0f;
                const float inv_a = (amax == 0.0f) ? 0.0f : (127.0f / amax);

                int a4_reg[8];
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_a);
                    signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_a);
                    signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_a);
                    signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_a);
                    a4_reg[p] = (int)((unsigned char)q0) |
                                ((int)((unsigned char)q1) << 8) |
                                ((int)((unsigned char)q2) << 16) |
                                ((int)((unsigned char)q3) << 24);
                }

                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    int iacc = 0;
                    #pragma unroll
                    for (int p = 0; p < 8; p++) {
                        iacc = grim_sdot4(a4_reg[p], bw[j][p], iacc);
                    }
                    facc[r][j] += (float)iacc * d_a * s_b[j];
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < active_rows) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < active_cols; j++) {
                    C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_forest_gemv_rows_r2(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_forest_gemv_rows_impl<2>(A, Bblob, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_forest_gemv_rows_r8(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_forest_gemv_rows_impl<8>(A, Bblob, C, M, N, K);
}

// v10 ForestRaven 4-wave cooperative-LDS kernels:
// All 4 waves in the 128-thread CTA cooperatively quantize the 32-block tile of `A`
// ONCE into LDS (`s_a4` + `s_da`), cutting `amax` + 32x `__builtin_roundf` VALU
// overhead by 4x across the 16 output columns of the CTA while remaining 100%
// bit-identical to `grim_dot4_forest_gemv`!
extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_forest_gemv_v10(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row      = blockIdx.y;

    if (row >= M) return;

    const signed char* Bcodes = (const signed char*)(Bblob + 8);
    const float* Bscales = (const float*)(Bblob + 8 + (long long)N * K + 8);
    const float* a_row = A + (long long)row * K;

    const int active_cols = (col_base >= N) ? 0 : ((col_base + 4 <= N) ? 4 : (N - col_base));
    float s_b[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
        s_b[j] = (j < active_cols) ? Bscales[col_base + j] : 0.0f;

    const int n_blocks = K / 32;
    __shared__ uint4 s_a4[32][2];
    __shared__ float s_da[32];

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        uint2 b_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols && blk < n_blocks) {
                const uint2* b2p =
                    (const uint2*)(Bcodes + (long long)(col_base + j) * K + (long long)blk * 32);
                b_v[j][0] = b2p[0];
                b_v[j][1] = b2p[1];
                b_v[j][2] = b2p[2];
                b_v[j][3] = b2p[3];
            } else {
                b_v[j][0] = make_uint2(0u, 0u);
                b_v[j][1] = make_uint2(0u, 0u);
                b_v[j][2] = make_uint2(0u, 0u);
                b_v[j][3] = make_uint2(0u, 0u);
            }
        }

        // Wave 0 quantizes the 32 blocks of A into LDS once for all 4 waves:
        if (wave == 0 && blk < n_blocks) {
            const float* blk_src = a_row + (long long)blk * 32;
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 32; e++)
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            const float d_a   = amax / 127.0f;
            const float inv_a = (amax == 0.0f) ? 0.0f : (127.0f / amax);

            unsigned int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_a);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_a);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_a);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_a);
                a4_reg[p] = (unsigned int)((unsigned char)q0) |
                            ((unsigned int)((unsigned char)q1) << 8) |
                            ((unsigned int)((unsigned char)q2) << 16) |
                            ((unsigned int)((unsigned char)q3) << 24);
            }
            s_a4[lane][0] = make_uint4(a4_reg[0], a4_reg[1], a4_reg[2], a4_reg[3]);
            s_a4[lane][1] = make_uint4(a4_reg[4], a4_reg[5], a4_reg[6], a4_reg[7]);
            s_da[lane]    = d_a;
        }
        __syncthreads();

        if (blk < n_blocks && active_cols > 0) {
            const uint4 av0 = s_a4[lane][0];
            const uint4 av1 = s_a4[lane][1];
            const float d_a = s_da[lane];
            const int a4_reg[8] = {
                (int)av0.x, (int)av0.y, (int)av0.z, (int)av0.w,
                (int)av1.x, (int)av1.y, (int)av1.z, (int)av1.w
            };

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const int bw[8] = {
                    (int)b_v[j][0].x, (int)b_v[j][0].y,
                    (int)b_v[j][1].x, (int)b_v[j][1].y,
                    (int)b_v[j][2].x, (int)b_v[j][2].y,
                    (int)b_v[j][3].x, (int)b_v[j][3].y
                };
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    iacc = grim_sdot4(a4_reg[p], bw[p], iacc);
                }
                facc[j] += (float)iacc * d_a * s_b[j];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


template <int R>
__device__ __forceinline__ void grim_dot4_forest_gemv_rows_v10_impl(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * R;

    if (row_base >= M) return;

    const signed char* Bcodes = (const signed char*)(Bblob + 8);
    const float* Bscales = (const float*)(Bblob + 8 + (long long)N * K + 8);

    const int active_cols = (col_base >= N) ? 0 : ((col_base + 4 <= N) ? 4 : (N - col_base));
    const int active_rows = (row_base + R <= M) ? R : (M - row_base);
    float s_b[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
        s_b[j] = (j < active_cols) ? Bscales[col_base + j] : 0.0f;

    const int n_blocks = K / 32;
    __shared__ uint4 s_a4[R][32][2];
    __shared__ float s_da[R][32];

    float facc[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            facc[r][j] = 0.0f;
        }
    }

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        uint2 b_v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols && blk < n_blocks) {
                const uint2* b2p =
                    (const uint2*)(Bcodes + (long long)(col_base + j) * K + (long long)blk * 32);
                b_v[j][0] = b2p[0];
                b_v[j][1] = b2p[1];
                b_v[j][2] = b2p[2];
                b_v[j][3] = b2p[3];
            } else {
                b_v[j][0] = make_uint2(0u, 0u);
                b_v[j][1] = make_uint2(0u, 0u);
                b_v[j][2] = make_uint2(0u, 0u);
                b_v[j][3] = make_uint2(0u, 0u);
            }
        }

        // All 4 waves cooperatively quantize A[0..R][blk_base..blk_base+32] into LDS (2 rows per wave for R=8):
        for (int r = wave; r < active_rows; r += 4) {
            if (blk < n_blocks) {
                const float* blk_src = A + (long long)(row_base + r) * K + (long long)blk * 32;
                float amax = 0.0f;
                #pragma unroll
                for (int e = 0; e < 32; e++)
                    amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
                const float d_a   = amax / 127.0f;
                const float inv_a = (amax == 0.0f) ? 0.0f : (127.0f / amax);

                unsigned int a4_reg[8];
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_a);
                    signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_a);
                    signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_a);
                    signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_a);
                    a4_reg[p] = (unsigned int)((unsigned char)q0) |
                                ((unsigned int)((unsigned char)q1) << 8) |
                                ((unsigned int)((unsigned char)q2) << 16) |
                                ((unsigned int)((unsigned char)q3) << 24);
                }
                s_a4[r][lane][0] = make_uint4(a4_reg[0], a4_reg[1], a4_reg[2], a4_reg[3]);
                s_a4[r][lane][1] = make_uint4(a4_reg[4], a4_reg[5], a4_reg[6], a4_reg[7]);
                s_da[r][lane]    = d_a;
            }
        }
        __syncthreads();

        if (blk < n_blocks && active_cols > 0) {
            int bw[4][8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                bw[j][0] = (int)b_v[j][0].x;
                bw[j][1] = (int)b_v[j][0].y;
                bw[j][2] = (int)b_v[j][1].x;
                bw[j][3] = (int)b_v[j][1].y;
                bw[j][4] = (int)b_v[j][2].x;
                bw[j][5] = (int)b_v[j][2].y;
                bw[j][6] = (int)b_v[j][3].x;
                bw[j][7] = (int)b_v[j][3].y;
            }

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < active_rows) {
                    const uint4 av0 = s_a4[r][lane][0];
                    const uint4 av1 = s_a4[r][lane][1];
                    const float d_a = s_da[r][lane];
                    const int a4_reg[8] = {
                        (int)av0.x, (int)av0.y, (int)av0.z, (int)av0.w,
                        (int)av1.x, (int)av1.y, (int)av1.z, (int)av1.w
                    };

                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if (j >= active_cols) break;
                        int iacc = 0;
                        #pragma unroll
                        for (int p = 0; p < 8; p++) {
                            iacc = grim_sdot4(a4_reg[p], bw[j][p], iacc);
                        }
                        facc[r][j] += (float)iacc * d_a * s_b[j];
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < active_rows) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < active_cols; j++) {
                    C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_forest_gemv_rows_r8_v10(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_forest_gemv_rows_v10_impl<8>(A, Bblob, C, M, N, K);
}

// ──────────────────────────────────────────────────────────────────── grim_dot4_forest_gemv_v11_coop
// ForestRaven Variant A: 4-wave cooperative quantization of A (eliminates wave 0 serialization bottleneck)
// + 128-bit uint4 vectorized loads for B (replaces 4x uint2 with 2x uint4)
extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_forest_gemv_v11_coop(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row      = blockIdx.y;

    if (row >= M) return;

    const signed char* Bcodes = (const signed char*)(Bblob + 8);
    const float* Bscales = (const float*)(Bblob + 8 + (long long)N * K + 8);
    const float* a_row = A + (long long)row * K;

    const int active_cols = (col_base >= N) ? 0 : ((col_base + 4 <= N) ? 4 : (N - col_base));
    float s_b[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
        s_b[j] = (j < active_cols) ? Bscales[col_base + j] : 0.0f;

    const int n_blocks = K / 32;
    __shared__ uint4 s_a4[32][2];
    __shared__ float s_da[32];

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;

        // 128-bit vector loads: 2x uint4 per column instead of 4x uint2
        uint4 b_v4[4][2];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols && blk < n_blocks) {
                const uint4* b4p =
                    (const uint4*)(Bcodes + (long long)(col_base + j) * K + (long long)blk * 32);
                b_v4[j][0] = b4p[0];
                b_v4[j][1] = b4p[1];
            } else {
                b_v4[j][0] = make_uint4(0u, 0u, 0u, 0u);
                b_v4[j][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Cooperative quantization: All 4 waves quantize 8 blocks each (wave*8 + lane/4)
        const int b_idx = wave * 8 + (lane >> 2);
        const int target_blk = blk_base + b_idx;
        if (target_blk < n_blocks && (lane & 3) == 0) {
            const float* blk_src = a_row + (long long)target_blk * 32;
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 32; e++)
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            const float d_a   = amax / 127.0f;
            const float inv_a = (amax == 0.0f) ? 0.0f : (127.0f / amax);

            unsigned int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_a);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_a);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_a);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_a);
                a4_reg[p] = (unsigned int)((unsigned char)q0) |
                            ((unsigned int)((unsigned char)q1) << 8) |
                            ((unsigned int)((unsigned char)q2) << 16) |
                            ((unsigned int)((unsigned char)q3) << 24);
            }
            s_a4[b_idx][0] = make_uint4(a4_reg[0], a4_reg[1], a4_reg[2], a4_reg[3]);
            s_a4[b_idx][1] = make_uint4(a4_reg[4], a4_reg[5], a4_reg[6], a4_reg[7]);
            s_da[b_idx]    = d_a;
        }
        __syncthreads();

        if (blk < n_blocks && active_cols > 0) {
            const uint4 av0 = s_a4[lane][0];
            const uint4 av1 = s_a4[lane][1];
            const float d_a = s_da[lane];
            const int a4_reg[8] = {
                (int)av0.x, (int)av0.y, (int)av0.z, (int)av0.w,
                (int)av1.x, (int)av1.y, (int)av1.z, (int)av1.w
            };

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const int bw[8] = {
                    (int)b_v4[j][0].x, (int)b_v4[j][0].y, (int)b_v4[j][0].z, (int)b_v4[j][0].w,
                    (int)b_v4[j][1].x, (int)b_v4[j][1].y, (int)b_v4[j][1].z, (int)b_v4[j][1].w
                };
                int iacc = 0;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    iacc = grim_sdot4(a4_reg[p], bw[p], iacc);
                }
                facc[j] += (float)iacc * d_a * s_b[j];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// ──────────────────────────────────────────────────────────────────── grim_dot4_forest_gemv_rows_r2_v10
// ForestRaven Variant B: 2-row weight reuse for dual decode (M=2)
extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_forest_gemv_rows_r2_v10(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_dot4_forest_gemv_rows_v10_impl<2>(A, Bblob, C, M, N, K);
}

// ──────────────────────────────────────────────────────────────────── grim_dot4_forest_gemv_rows_r2_v11_coop
// ForestRaven Variant A+B (Combined): 2-row weight reuse (M=2) + 128-bit uint4 vectorized loads + cooperative A-quantization
extern "C" __global__ void __launch_bounds__(128, 2) grim_dot4_forest_gemv_rows_r2_v11_coop(
    const float* __restrict__ A,
    const unsigned char* __restrict__ Bblob,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 2;

    if (row_base >= M) return;

    const signed char* Bcodes = (const signed char*)(Bblob + 8);
    const float* Bscales = (const float*)(Bblob + 8 + (long long)N * K + 8);

    const int active_cols = (col_base >= N) ? 0 : ((col_base + 4 <= N) ? 4 : (N - col_base));
    const int active_rows = (row_base + 2 <= M) ? 2 : (M - row_base);
    float s_b[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
        s_b[j] = (j < active_cols) ? Bscales[col_base + j] : 0.0f;

    const int n_blocks = K / 32;
    __shared__ uint4 s_a4[2][32][2];
    __shared__ float s_da[2][32];

    float facc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;

        // 128-bit vector loads: 2x uint4 per column instead of 4x uint2
        uint4 b_v4[4][2];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols && blk < n_blocks) {
                const uint4* b4p =
                    (const uint4*)(Bcodes + (long long)(col_base + j) * K + (long long)blk * 32);
                b_v4[j][0] = b4p[0];
                b_v4[j][1] = b4p[1];
            } else {
                b_v4[j][0] = make_uint4(0u, 0u, 0u, 0u);
                b_v4[j][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Cooperative quantization for both rows:
        // Wave 0 & 1 handle row 0; Wave 2 & 3 handle row 1 (each wave does 16 blocks)
        const int r_target = wave >> 1; // 0 or 1
        const int w_sub    = wave & 1;  // 0 or 1
        const int b_idx    = w_sub * 16 + (lane >> 1); // 0..31
        const int target_blk = blk_base + b_idx;
        if (r_target < active_rows && target_blk < n_blocks && (lane & 1) == 0) {
            const float* blk_src = A + (long long)(row_base + r_target) * K + (long long)target_blk * 32;
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 32; e++)
                amax = fmaxf(amax, __builtin_fabsf(blk_src[e]));
            const float d_a   = amax / 127.0f;
            const float inv_a = (amax == 0.0f) ? 0.0f : (127.0f / amax);

            unsigned int a4_reg[8];
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                signed char q0 = (signed char)__builtin_roundf(blk_src[p * 4 + 0] * inv_a);
                signed char q1 = (signed char)__builtin_roundf(blk_src[p * 4 + 1] * inv_a);
                signed char q2 = (signed char)__builtin_roundf(blk_src[p * 4 + 2] * inv_a);
                signed char q3 = (signed char)__builtin_roundf(blk_src[p * 4 + 3] * inv_a);
                a4_reg[p] = (unsigned int)((unsigned char)q0) |
                            ((unsigned int)((unsigned char)q1) << 8) |
                            ((unsigned int)((unsigned char)q2) << 16) |
                            ((unsigned int)((unsigned char)q3) << 24);
            }
            s_a4[r_target][b_idx][0] = make_uint4(a4_reg[0], a4_reg[1], a4_reg[2], a4_reg[3]);
            s_a4[r_target][b_idx][1] = make_uint4(a4_reg[4], a4_reg[5], a4_reg[6], a4_reg[7]);
            s_da[r_target][b_idx]    = d_a;
        }
        __syncthreads();

        if (blk < n_blocks && active_cols > 0) {
            const int bw[4][8] = {
                { (int)b_v4[0][0].x, (int)b_v4[0][0].y, (int)b_v4[0][0].z, (int)b_v4[0][0].w,
                  (int)b_v4[0][1].x, (int)b_v4[0][1].y, (int)b_v4[0][1].z, (int)b_v4[0][1].w },
                { (int)b_v4[1][0].x, (int)b_v4[1][0].y, (int)b_v4[1][0].z, (int)b_v4[1][0].w,
                  (int)b_v4[1][1].x, (int)b_v4[1][1].y, (int)b_v4[1][1].z, (int)b_v4[1][1].w },
                { (int)b_v4[2][0].x, (int)b_v4[2][0].y, (int)b_v4[2][0].z, (int)b_v4[2][0].w,
                  (int)b_v4[2][1].x, (int)b_v4[2][1].y, (int)b_v4[2][1].z, (int)b_v4[2][1].w },
                { (int)b_v4[3][0].x, (int)b_v4[3][0].y, (int)b_v4[3][0].z, (int)b_v4[3][0].w,
                  (int)b_v4[3][1].x, (int)b_v4[3][1].y, (int)b_v4[3][1].z, (int)b_v4[3][1].w },
            };

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (r < active_rows) {
                    const uint4 av0 = s_a4[r][lane][0];
                    const uint4 av1 = s_a4[r][lane][1];
                    const float d_a = s_da[r][lane];
                    const int a4_reg[8] = {
                        (int)av0.x, (int)av0.y, (int)av0.z, (int)av0.w,
                        (int)av1.x, (int)av1.y, (int)av1.z, (int)av1.w
                    };
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if (j >= active_cols) break;
                        int iacc = 0;
                        #pragma unroll
                        for (int p = 0; p < 8; p++) {
                            iacc = grim_sdot4(a4_reg[p], bw[j][p], iacc);
                        }
                        facc[r][j] += (float)iacc * d_a * s_b[j];
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (r < active_rows) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < active_cols; j++) {
                    C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                }
            }
        }
    }
}

// Strata S2 zero-point factorized + 4x4 byte-transposed sudot4 Q2_0 x Q8_0
// GEMV (`s2_expert_grouped.cu:268-316`). The (code - 1) zero-point is factored
// out of each 32-wide half-block dot:
//     sum_j (code_j - 1) * qy_j = sum_j code_j * qy_j - sum_j qy_j
// so both terms run as V_DOT4_I32_IU8 (`grim_sdot4`) over 4x4 byte-transposed
// activations instead of 32 scalar shift/multiply steps. All arithmetic is
// integer until the d1 * d0 scaling, exactly like grim_dot4_q2_0_q80_gemv, so
// the result is bit-identical to it (the d1/d0 float expression order is
// preserved too). Selected by GRIM_STRATA_S2_GEMV=1 in
// launch_dot4_q2_0_q80_gemv; the default dispatch keeps the scalar kernel.
extern "C" __global__ void grim_dot4_q2_0_s2_fast_gemv(
    const unsigned char* __restrict__ A_q80,
    const unsigned char* __restrict__ B_q20,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_x_blocks = K / GRIM_Q2_0_BLOCK_SIZE;   // 64-weight weight blocks
    const int n_y_blocks = K / GRIM_Q8_0_BLOCK_SIZE;   // 32-weight activation blocks

    const unsigned char* a_row =
        A_q80 + (long long)row * n_y_blocks * GRIM_Q8_0_BYTES;

    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const unsigned char* b_col[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q20 + (long long)(col_base + j) * n_x_blocks * GRIM_Q2_0_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_x_blocks; blk += 32) {
        // The two Q8_0 activation blocks that pair with this Q2_0 block.
        const unsigned char* a_blk0 = a_row + (long long)(blk * 2)     * GRIM_Q8_0_BYTES;
        const unsigned char* a_blk1 = a_row + (long long)(blk * 2 + 1) * GRIM_Q8_0_BYTES;

        float d0[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            d0[j] = (j < active_cols)
                  ? fp16_to_float_device(((const unsigned short*)(b_col[j] + blk * GRIM_Q2_0_BYTES))[0])
                  : 0.0f;
        }
        float half_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const unsigned char* a_blk = half == 0 ? a_blk0 : a_blk1;
            const float d1 = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            const signed char* qy = (const signed char*)(a_blk + 2);

            // 4x4 byte transpose: act_t[g][p] packs qy[g*16 + b*4 + p] for
            // b = 0..3, so each grim_sdot4 lanes a weight code byte with the
            // activation it multiplies. sum_qy rides the same instruction with
            // a ones operand.
            int act_t[2][4];
            int sum_qy = 0;
            #pragma unroll
            for (int g = 0; g < 2; g++) {
                #pragma unroll
                for (int p = 0; p < 4; p++) {
                    int packed =
                        ((int)(unsigned int)(unsigned char)qy[g * 16 + 0 * 4 + p]) |
                        ((int)(unsigned int)(unsigned char)qy[g * 16 + 1 * 4 + p] << 8) |
                        ((int)(unsigned int)(unsigned char)qy[g * 16 + 2 * 4 + p] << 16) |
                        ((int)(unsigned int)(unsigned char)qy[g * 16 + 3 * 4 + p] << 24);
                    act_t[g][p] = packed;
                    sum_qy = grim_sdot4(packed, 0x01010101, sum_qy);
                }
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const unsigned char* qh =
                    b_col[j] + blk * GRIM_Q2_0_BYTES + 2 + half * 8;  // 8 bytes = 32 codes
                // Byte assembly, not a dword cast: the 18-byte block stride
                // leaves qh only 2-byte aligned.
                const unsigned int w0 = (unsigned int)qh[0]
                    | ((unsigned int)qh[1] << 8)
                    | ((unsigned int)qh[2] << 16)
                    | ((unsigned int)qh[3] << 24);
                const unsigned int w1 = (unsigned int)qh[4]
                    | ((unsigned int)qh[5] << 8)
                    | ((unsigned int)qh[6] << 16)
                    | ((unsigned int)qh[7] << 24);
                int dot_u = 0;
                #pragma unroll
                for (int p = 0; p < 4; p++) {
                    dot_u = grim_sdot4(act_t[0][p], (int)((w0 >> (2 * p)) & 0x03030303u), dot_u);
                    dot_u = grim_sdot4(act_t[1][p], (int)((w1 >> (2 * p)) & 0x03030303u), dot_u);
                }
                half_acc[j] += d1 * (float)(dot_u - sum_qy);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            facc[j] += d0[j] * half_acc[j];
        }
    }

    // Strata s26_tsum<4>: transposed butterfly, bit-identical to 4 x 5-step
    // __shfl_xor (proved by tests/tsum_and_barrier_oracle.rs).
    grim_tsum4_wave32(facc[0], facc[1], facc[2], facc[3]);

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

#endif // RDNA3/RDNA4

// SPEED-DOT Phase 2 (9B perf plan Step 2): word-wide-mask variant of
// grim_dot4_q4k_q81_gemv. The floor probe (tests/dot4_gemv_floor_probe.rs)
// measured the stock kernel at ~23 GB/s vs ~304 GB/s for the q8_0 kernel
// with the SAME sdot4 loop and grid mapping: the per-byte
// select/shift/pack nibble unpack is an instruction-throughput bottleneck,
// not DRAM. Here one 32-bit load of the packed nibbles yields BOTH
// sub-block dot operands of a group via two masks
//   lo = w & 0x0F0F0F0F   (sub-block 2g, low nibbles)
//   hi = (w >> 4) & 0x0F0F0F0F (sub-block 2g+1, high nibbles)
// fed straight to sdot4: ~10x fewer integer ops per element. Grid mapping,
// block size and accumulation order per sub-block are identical to the
// stock kernel; parity is gated in tests/dot_gemv_parity.rs
// (dot4_q4k_gemv_fast_parity).
__launch_bounds__(32, 4)
extern "C" __global__ void grim_dot4_q4k_q81_gemv_fast(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    // Register-pressure variant: 2 columns per workgroup, pair-wise nibble
    // masks, bounded unroll. The stock 4-col kernel compiles to 192 VGPRs +
    // 560 B scratch (rocprof kernel-symbol dump) -> 1 wave/SIMD plus
    // local-memory spills; the 88-VGPR q8_0 sibling sustains 300 GB/s.
    // Grid mapping changes (N/2 blocks), accumulation order per column does
    // not. Parity: tests/dot_gemv_parity.rs dot4_q4k_gemv_fast_parity.
    const int col_base = blockIdx.x * 2;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    if (row >= M || col_base >= N) return;

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q4k_superblocks = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    const unsigned char* b_col[2];
    const int active_cols = (col_base + 2 <= N) ? 2 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q4k + (long long)(col_base + j) * n_q4k_superblocks * GRIM_Q4K_BYTES
                 : nullptr;
    }

    float facc[2] = {0.0f, 0.0f};

    for (int sb = lane; sb < n_q4k_superblocks; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;

        #pragma unroll
        for (int j = 0; j < 2; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * GRIM_Q4K_BYTES;

            const unsigned short* h_ptr = (const unsigned short*)b_sb;
            float d    = fp16_to_float_device(h_ptr[0]);
            float dmin = fp16_to_float_device(h_ptr[1]);

            const unsigned char* scales = b_sb + 4;
            const unsigned char* qs     = b_sb + 16;

            // Pairs of sub-blocks (2g, 2g+1) share the same 32 packed bytes:
            // low nibbles of word w are sub-block 2g's codes, high nibbles
            // are 2g+1's. Two masks per word replace the stock kernel's
            // per-byte select/shift/pack chain. Unroll by 2: full unroll
            // bloated live ranges past the wave-residency cliff.
            #pragma unroll 2
            for (int g = 0; g < 4; ++g) {
                int is0 = 2 * g;
                int is1 = 2 * g + 1;
                unsigned char sc0, m0, sc1, m1;
                if (is0 < 4) {
                    sc0 = scales[is0] & 63;
                    m0  = scales[is0 + 4] & 63;
                    sc1 = scales[is1] & 63;
                    m1  = scales[is1 + 4] & 63;
                } else {
                    sc0 = (scales[is0 + 4] & 0x0F) | ((scales[is0 - 4] >> 6) << 4);
                    m0  = (scales[is0 + 4] >> 4)  | ((scales[is0] >> 6) << 4);
                    sc1 = (scales[is1 + 4] & 0x0F) | ((scales[is1 - 4] >> 6) << 4);
                    m1  = (scales[is1 + 4] >> 4)  | ((scales[is1] >> 6) << 4);
                }

                const unsigned char* a_blk0 = a_sb + is0 * GRIM_Q8_1_BYTES;
                const unsigned char* a_blk1 = a_sb + is1 * GRIM_Q8_1_BYTES;
                float d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
                float sum_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[1]);
                float d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                float sum_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[1]);
                const signed char* a_codes0 = (const signed char*)(a_blk0 + 4);
                const signed char* a_codes1 = (const signed char*)(a_blk1 + 4);

                const unsigned char* qs_sub = qs + g * 32;

                int pos_lo = 0;
                int pos_hi = 0;
                #pragma unroll
                for (int w8 = 0; w8 < 8; ++w8) {
                    unsigned int word;
                    __builtin_memcpy(&word, qs_sub + w8 * 4, 4);
                    unsigned int lo = word & 0x0F0F0F0Fu;
                    unsigned int hi = (word >> 4) & 0x0F0F0F0Fu;

                    int a4lo, a4hi;
                    __builtin_memcpy(&a4lo, a_codes0 + w8 * 4, 4);
                    __builtin_memcpy(&a4hi, a_codes1 + w8 * 4, 4);

                    pos_lo = grim_sdot4(a4lo, (int)lo, pos_lo);
                    pos_hi = grim_sdot4(a4hi, (int)hi, pos_hi);
                }

                facc[j] += d * (float)sc0 * ((float)pos_lo * d_a0) - dmin * (float)m0 * sum_a0;
                facc[j] += d * (float)sc1 * ((float)pos_hi * d_a1) - dmin * (float)m1 * sum_a1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 2; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


// ─── Phase res0-T1-4: Q4_K DMMV (num_rows batching, zolotukhin lever) ─────
// The chunked-prefill lever from the RDNA4 DMMV work (zolotukhin 2026-04-22,
// "why RDNA4 prefill wants a 32-column DMMV before a GEMM"): at M rows of
// 2..8, the single-row dot4 kernel re-reads each weight byte M times (grid.y
// = M). This variant assigns ONE workgroup to 2 weight columns x ALL M rows
// (caller guarantees M <= 8, launcher-enforced): the Q4_K super-block
// header, the scale shuffle and the packed code words are read/decoded ONCE
// and reused across the row loop. Weight traffic divides by M.
//
// Byte-identity: row r's accumulation order (sb lane stride, g loop, w8
// loop, the two-dot terms) is IDENTICAL to grim_dot4_q4k_q81_gemv_fast for
// that row, so dmmv(M=8) must equal 8 single-row launches bit for bit —
// gate: tests/dot_gemv_parity.rs dot4_q4k_dmmv_parity.
extern "C" __global__ void grim_dot4_q4k_q81_gemv_dmmv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 2;
    const int lane     = threadIdx.x;
    if (col_base >= N) return;
    if (M > 8) return; // launcher contract; refuse silently-wrong shapes

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q4k_superblocks = K / GRIM_Q4K_SUPERBLOCK_SIZE;

    const unsigned char* b_col[2];
    const int active_cols = (col_base + 2 <= N) ? 2 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q4k + (long long)(col_base + j) * n_q4k_superblocks * GRIM_Q4K_BYTES
                 : nullptr;
    }

    float facc[8][2];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        facc[r][0] = 0.0f;
        facc[r][1] = 0.0f;
    }

    for (int sb = lane; sb < n_q4k_superblocks; sb += 32) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * GRIM_Q4K_BYTES;

            const unsigned short* h_ptr = (const unsigned short*)b_sb;
            float d    = fp16_to_float_device(h_ptr[0]);
            float dmin = fp16_to_float_device(h_ptr[1]);

            const unsigned char* scales = b_sb + 4;
            const unsigned char* qs     = b_sb + 16;

            #pragma unroll 2
            for (int g = 0; g < 4; ++g) {
                int is0 = 2 * g;
                int is1 = 2 * g + 1;
                unsigned char sc0, m0, sc1, m1;
                if (is0 < 4) {
                    sc0 = scales[is0] & 63;
                    m0  = scales[is0 + 4] & 63;
                    sc1 = scales[is1] & 63;
                    m1  = scales[is1 + 4] & 63;
                } else {
                    sc0 = (scales[is0 + 4] & 0x0F) | ((scales[is0 - 4] >> 6) << 4);
                    m0  = (scales[is0 + 4] >> 4)  | ((scales[is0] >> 6) << 4);
                    sc1 = (scales[is1 + 4] & 0x0F) | ((scales[is1 - 4] >> 6) << 4);
                    m1  = (scales[is1 + 4] >> 4)  | ((scales[is1] >> 6) << 4);
                }

                const unsigned char* qs_sub = qs + g * 32;

                // The packed code words are row-INDEPENDENT: decode once.
                unsigned int words[8];
                #pragma unroll
                for (int w8 = 0; w8 < 8; ++w8) {
                    unsigned int word;
                    __builtin_memcpy(&word, qs_sub + w8 * 4, 4);
                    words[w8] = word;
                }
                unsigned int lo[8];
                unsigned int hi[8];
                #pragma unroll
                for (int w8 = 0; w8 < 8; ++w8) {
                    lo[w8] = words[w8] & 0x0F0F0F0Fu;
                    hi[w8] = (words[w8] >> 4) & 0x0F0F0F0Fu;
                }

                for (int r = 0; r < M; ++r) {
                    // Row pointer computed inline (a prebuilt a_row[8] array
                    // under `#pragma unroll` miscompiled on gfx1200: the
                    // dmmv gate measured facc[r] == row r-1's data).
                    const unsigned char* a_sb =
                        A_q81 + (long long)r * n_q81_blocks * GRIM_Q8_1_BYTES
                              + sb * 8 * GRIM_Q8_1_BYTES;
                    const unsigned char* a_blk0 = a_sb + is0 * GRIM_Q8_1_BYTES;
                    const unsigned char* a_blk1 = a_sb + is1 * GRIM_Q8_1_BYTES;
                    float d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
                    float sum_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[1]);
                    float d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                    float sum_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[1]);
                    const signed char* a_codes0 = (const signed char*)(a_blk0 + 4);
                    const signed char* a_codes1 = (const signed char*)(a_blk1 + 4);

                    int pos_lo = 0;
                    int pos_hi = 0;
                    #pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) {
                        int a4lo, a4hi;
                        __builtin_memcpy(&a4lo, a_codes0 + w8 * 4, 4);
                        __builtin_memcpy(&a4hi, a_codes1 + w8 * 4, 4);
                        pos_lo = grim_sdot4(a4lo, (int)lo[w8], pos_lo);
                        pos_hi = grim_sdot4(a4hi, (int)hi[w8], pos_hi);
                    }

                    facc[r][j] += d * (float)sc0 * ((float)pos_lo * d_a0) - dmin * (float)m0 * sum_a0;
                    facc[r][j] += d * (float)sc1 * ((float)pos_hi * d_a1) - dmin * (float)m1 * sum_a1;
                }
            }
        }
    }

    for (int r = 0; r < M; ++r) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                facc[r][j] += __shfl_xor(facc[r][j], off);
        }
    }

    if (lane == 0) {
        for (int r = 0; r < M; ++r) {
            for (int j = 0; j < 2; j++) {
                if (j < active_cols) {
                    C[(long long)r * N + col_base + j] = facc[r][j];
                }
            }
        }
    }
}

// ─── Phase res8-T2: IQ4_XS dot4 GEMV pair (stock + word-nibble fast) ──────
// IQ4_XS layout (matches grim_quant::dequant_iq4xs): 136 bytes per
// 256-weight super-block — f16 d @0, scales_h[2] @2, scales_l[8] @4,
// qs[128] @8. Eight 32-weight groups; group ib has
//   ls = ((sc_l[ib>>1] >> (4*(ib&1))) & 0xF) | (((scales_h >> (2*ib)) & 3) << 4)
//   dl = d * (ls - 32)
// and its 32 codes are NIBBLES of qs[0..15]: weights 0..15 take the LOW
// nibble of bytes 0..15, weights 16..31 the HIGH nibble of the SAME bytes.
// Values go through kvalues_iq4nl (an arbitrary i8 table, NOT linear in the
// code), so unlike Q2_K/Q3_K the dot4 operand is kvalues[code] packed into
// an i8x4 word — a 16-entry LDS table, not a mask-and-dot of the raw codes.
// One 32-weight group spans exactly one q8_1 activation block, so the
// per-group accumulation is pos = Σ sdot4(a4, kv4) over the group's 32
// codes (low half then high half) and facc += dl * pos * d_a.
//
// STOCK: one 1-byte load per qs byte, nibble picked per weight.
// FAST: one 32-bit load per 4 qs bytes, `& 0x0F0F0F0F` / `>>4 & 0x0F0F0F0F`
// — the nibble selector is fixed per half and the byte index is carried by
// the byte lanes of the word, so the extracted codes are identical. The two
// kernels share the grid mapping (4 output columns per 32-lane block,
// lanes striding super-blocks), the accumulation order and the arithmetic,
// so they are byte-identical by construction; parity:
// tests/dot4_kquant_grouped_parity.rs (iq4xs row).
__device__ __forceinline__ int grim_kv4_iq4xs(const int* tbl, unsigned int q4) {
    return (tbl[q4 & 0xFF] & 0xFF)
         | ((tbl[(q4 >> 8) & 0xFF] & 0xFF) << 8)
         | ((tbl[(q4 >> 16) & 0xFF] & 0xFF) << 16)
         | ((tbl[(q4 >> 24) & 0xFF] & 0xFF) << 24);
}

__device__ __forceinline__ void grim_iq4xs_dot4_body(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K,
    int col_base, int row, int lane, int word_unpack)
{
    if (row >= M || col_base >= N) return;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * n_q81_blocks * GRIM_Q8_1_BYTES;

    __shared__ int kv_tbl[16];
    if (lane < 16) {
        kv_tbl[lane] = (lane == 0) ? -127 : (lane == 1) ? -104 : (lane == 2) ? -83
                     : (lane == 3) ? -65  : (lane == 4) ? -49  : (lane == 5) ? -35
                     : (lane == 6) ? -22  : (lane == 7) ? -10  : (lane == 8) ? 1
                     : (lane == 9) ? 13   : (lane == 10) ? 25  : (lane == 11) ? 38
                     : (lane == 12) ? 53  : (lane == 13) ? 69  : (lane == 14) ? 89 : 113;
    }
    __syncthreads();

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_iq4xs + (long long)(col_base + j) * n_sb * 136
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = lane; sb < n_sb; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * 136;
            const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
            const unsigned int scales_h =
                (unsigned int)b_sb[2] | ((unsigned int)b_sb[3] << 8);
            const unsigned char* sc_l = b_sb + 4;
            const unsigned char* qs = b_sb + 8;

            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (int)((sc_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                             | (((int)((scales_h >> (2 * ib)) & 3)) << 4);
                const float dl = d * (float)(ls - 32);
                const unsigned char* a_blk = a_sb + ib * GRIM_Q8_1_BYTES;
                const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);
                // group ib owns qs[ib*16 .. ib*16+16]; both nibble halves
                // live in these same 16 bytes.
                const unsigned char* qs_g = qs + ib * 16;

                int pos = 0;
                if (word_unpack) {
                    #pragma unroll
                    for (int w8 = 0; w8 < 4; ++w8) {
                        unsigned int word;
                        __builtin_memcpy(&word, qs_g + w8 * 4, 4);
                        int a4;
                        __builtin_memcpy(&a4, a_codes + w8 * 4, 4);
                        pos = grim_sdot4(a4, grim_kv4_iq4xs(kv_tbl, word & 0x0F0F0F0Fu), pos);
                    }
                    #pragma unroll
                    for (int w8 = 0; w8 < 4; ++w8) {
                        unsigned int word;
                        __builtin_memcpy(&word, qs_g + w8 * 4, 4);
                        int a4;
                        __builtin_memcpy(&a4, a_codes + 16 + w8 * 4, 4);
                        pos = grim_sdot4(a4, grim_kv4_iq4xs(kv_tbl, (word >> 4) & 0x0F0F0F0Fu), pos);
                    }
                } else {
                    #pragma unroll
                    for (int w8 = 0; w8 < 4; ++w8) {
                        unsigned int q4 = (unsigned int)(qs_g[w8 * 4] & 0x0F)
                                        | ((unsigned int)(qs_g[w8 * 4 + 1] & 0x0F) << 8)
                                        | ((unsigned int)(qs_g[w8 * 4 + 2] & 0x0F) << 16)
                                        | ((unsigned int)(qs_g[w8 * 4 + 3] & 0x0F) << 24);
                        int a4;
                        __builtin_memcpy(&a4, a_codes + w8 * 4, 4);
                        pos = grim_sdot4(a4, grim_kv4_iq4xs(kv_tbl, q4), pos);
                    }
                    #pragma unroll
                    for (int w8 = 0; w8 < 4; ++w8) {
                        unsigned int q4 = (unsigned int)(qs_g[w8 * 4] >> 4)
                                        | ((unsigned int)(qs_g[w8 * 4 + 1] >> 4) << 8)
                                        | ((unsigned int)(qs_g[w8 * 4 + 2] >> 4) << 16)
                                        | ((unsigned int)(qs_g[w8 * 4 + 3] >> 4) << 24);
                        int a4;
                        __builtin_memcpy(&a4, a_codes + 16 + w8 * 4, 4);
                        pos = grim_sdot4(a4, grim_kv4_iq4xs(kv_tbl, q4), pos);
                    }
                }
                facc[j] += dl * ((float)pos * d_a);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row * N + col_base + j] = facc[j];
        }
    }
}


extern "C" __global__ void __launch_bounds__(32, 4) grim_dot4_iq4xs_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_iq4xs_dot4_body(A_q81, B_iq4xs, C, M, N, K,
                         blockIdx.x * 4, blockIdx.y, threadIdx.x, 0);
}

extern "C" __global__ void __launch_bounds__(32, 4) grim_dot4_iq4xs_q81_gemv_fast(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    grim_iq4xs_dot4_body(A_q81, B_iq4xs, C, M, N, K,
                         blockIdx.x * 4, blockIdx.y, threadIdx.x, 1);
}

// Step 2.1: IQ4_XS sub-block-per-lane GEMV (lane>>3 = super-block slot,
// lane&7 = 32-weight sub-block). 136 B super-block stride, qs at +8 + sub*16
// -> 8-byte aligned (`uint2` load). Uses wave-wide `__shfl` over the 16-entry
// `kvalues_iq4nl` register table (in lanes 0..15) so zero LDS bank conflicts
// occur. Tolerance-gated vs the stock kernel.
__device__ __forceinline__ int grim_kv4_iq4xs_shfl(int my_kv, unsigned int q4) {
    int c0 = __shfl(my_kv, q4 & 0xFFu);
    int c1 = __shfl(my_kv, (q4 >> 8) & 0xFFu);
    int c2 = __shfl(my_kv, (q4 >> 16) & 0xFFu);
    int c3 = __shfl(my_kv, (q4 >> 24) & 0xFFu);
    return (c0 & 0xFF) | ((c1 & 0xFF) << 8) | ((c2 & 0xFF) << 16) | ((c3 & 0xFF) << 24);
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4xs_q81_gemv_sub(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int kidx = lane & 15;
    const int my_kv = (kidx == 0) ? -127 : (kidx == 1) ? -104 : (kidx == 2) ? -83
                    : (kidx == 3) ? -65  : (kidx == 4) ? -49  : (kidx == 5) ? -35
                    : (kidx == 6) ? -22  : (kidx == 7) ? -10  : (kidx == 8) ? 1
                    : (kidx == 9) ? 13   : (kidx == 10) ? 25  : (kidx == 11) ? 38
                    : (kidx == 12) ? 53  : (kidx == 13) ? 69  : (kidx == 14) ? 89 : 113;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        // Preload active_cols headers + 16B qs per column into registers so
        // the wave-wide __shfl LUT below runs under a uniform 32-lane exec mask.
        float dl_col[4];
        uint2 qv0_col[4];
        uint2 qv1_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                const unsigned hdr = ((const unsigned*)b_sb)[0];
                const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
                const unsigned scales_h = hdr >> 16;
                const unsigned sc_l4 = ((const unsigned*)b_sb)[1];
                const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                             | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
                dl_col[j] = d * (float)(ls - 32);
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                qv0_col[j] = qs2[0];
                qv1_col[j] = qs2[1];
            } else {
                dl_col[j] = 0.0f;
                qv0_col[j] = make_uint2(0u, 0u);
                qv1_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_shfl(my_kv, qw[w] & 0x0F0F0F0Fu),        pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_shfl(my_kv, (qw[w] >> 4) & 0x0F0F0F0Fu), pos);
            }
            facc[j] += dl_col[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Step 2.2 (#1 + #2): IQ4_XS sub-block-per-lane GEMV v2:
//   (#1) 4-column batched 64-bit `uint2` header+scale loads (`((const uint2*)b_sb)[0]`)
//        and 128-bit `qs` loads before the sudot4 loop.
//   (#2) Pure VALU register lookup for `kvalues_iq4nl` via `__builtin_amdgcn_perm`,
//        replacing 128 `ds_bpermute_b32` (`__shfl`) instructions per super-block
//        with single-cycle VALU byte permutes so the DS unit is zero-contended.
__device__ __forceinline__ unsigned grim_kv1_iq4xs_valu(unsigned c) {
    const unsigned lo8 = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, c & 7u);
    const unsigned hi8 = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, c & 7u);
    return ((c & 8u) ? hi8 : lo8) & 0xFFu;
}

__device__ __forceinline__ int grim_kv4_iq4xs_valu(unsigned int q4) {
    const unsigned b0 = grim_kv1_iq4xs_valu(q4 & 0xFFu);
    const unsigned b1 = grim_kv1_iq4xs_valu((q4 >> 8) & 0xFFu);
    const unsigned b2 = grim_kv1_iq4xs_valu((q4 >> 16) & 0xFFu);
    const unsigned b3 = grim_kv1_iq4xs_valu((q4 >> 24) & 0xFFu);
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Word-wide variant of grim_kv4_iq4xs_valu: decodes all FOUR bytes of the
// word with ONE v_perm_b32 per codebook half, instead of one v_perm_b32 per
// BYTE.
//
// Why this is possible: the v_perm_b32 selector is PER BYTE, but
// grim_kv1_iq4xs_valu replicates a single byte's index across all four
// selector bytes (`c & 7` / `c & 7`), so it computes four identical lookups
// and throws three away -- 8 v_perm per 32-bit word.
//
// Here the word's own per-byte indices go straight into the perm:
//   idx = q & 0x07070707              low 3 bits of each byte's 4-bit code
//   lo  = perm(LO0, LO1, idx)         all 4 bytes decoded in one instruction
//   hi  = perm(HI0, HI1, idx)         all 4 bytes decoded in one instruction
//   msk = ((q & 0x08080808) >> 3)*255 0x00 / 0xFF per byte (code < 8 ?)
//   out = (lo & ~msk) | (hi & msk)    per-byte half select
//
// The per-byte half pick is a byte mask-select, so it stays per-byte and the
// result is byte-for-byte identical to grim_kv4_iq4xs_valu. Verified on-device
// over all 2^16 four-code words: 0 mismatches. (Only bits 0..3 of each input
// byte are consumed, exactly as the old helper does.)
//
// SASS cost per (word, low+high nibble) pair: 30 instructions / 4 v_perm
// (old: 80 / 16), 7 VGPR (old: 23).
__device__ __forceinline__ int grim_kv4_iq4xs_valu_fast(unsigned int q4) {
    const unsigned idx = q4 & 0x07070707u;
    const unsigned lo  = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, idx);
    const unsigned hi  = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, idx);
    const unsigned msk = ((q4 & 0x08080808u) >> 3) * 0xFFu;
    return (int)((lo & ~msk) | (hi & msk));
}

// ─────────────────────────────────────────────────────────────────────────────
// IQ4_NL dot4 GEMV (block_iq4_nl: 18 bytes / 32 weights, QK4_NL = 32).
// Each 32-weight block maps 1:1 to one 32-weight Q8_1 activation block (36 B).
//
// 32 threads per wavefront (sub-warp/warp size on RDNA3/4).
// In each loop iteration, lane `sub` processes one 32-weight block:
//   sb = sb_base + sub (0..31), covering 32 blocks = 1024 weights per step.
//
// Within each 32-weight block:
//   qs[16]: byte j feeds weight j (low nibble) and weight j + 16 (high nibble).
//   We load 16 bytes as four 32-bit words qw[0..3].
//   Low nibbles qw[w] & 0x0F0F0F0F map to weights [0..15] via grim_kv4_iq4xs_valu
//   and are dotted against a4[0..3] (activation elements 0..15).
//   High nibbles (qw[w] >> 4) & 0x0F0F0F0F map to weights [16..31]
//   and are dotted against a4[4..7] (activation elements 16..31).
//
// Batches 4 columns per workgroup for maximum memory coalescing and bandwidth.
// ─────────────────────────────────────────────────────────────────────────────
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4nl_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4nl,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int n_blocks = K / 32;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const unsigned char* b0 = B_iq4nl + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8];
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[4];
        uint2 qv0_col[4];
        uint2 qv1_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                // Read 16 bytes of qs (aligned to 2 bytes from d)
                const uint2* qs2 = (const uint2*)(b_blk + 2);
                qv0_col[j] = qs2[0];
                qv1_col[j] = qs2[1];
            } else {
                d_w[j] = 0.0f;
                qv0_col[j] = make_uint2(0u, 0u);
                qv1_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu(qw[w] & 0x0F0F0F0Fu),        pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu((qw[w] >> 4) & 0x0F0F0F0Fu), pos);
            }
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// IQ4_NL Variation 1: Fast Word-Wide Dequant (`grim_dot4_iq4nl_q81_gemv_fast`)
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4nl_q81_gemv_fast(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4nl,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int n_blocks = K / 32;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const unsigned char* b0 = B_iq4nl + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8];
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[4];
        grim_u128_a2 qv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Grouped MoE IQ4_NL x Q8_1 GEMV for single-token decode (`seq == 1`, zero host sync):
// - grid = (ceil(N / 4), k_top, 1), block = (32, 1, 1)
// - `expert_ids[k_idx]` selects global expert `e`; `expert_map[e]` maps to local bank slot (or -1 if on peer GPU).
// - When `input_per_expert == 0` (w13): all `k_top` experts read `A_q81[0]`, writing `C[k_idx * N + col]`.
// - When `input_per_expert != 0` (w2): expert `k_idx` reads `A_q81[k_idx]`, and if `scatter_add != 0`
//   atomically accumulates `facc * expert_weights[k_idx] * s2` into `C[col]`.
// GhostRaven IQ4_NL-weight routed MoE GEMV (exact ABI drop-in for grim_dot4_iq4nl_q81_moe_grouped).
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_iq4nl_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int n_blocks = K / 32;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8];
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[4];
        grim_u128_a2 qv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq4nl_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int n_blocks = K / 32;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8];
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[4];
        grim_u128_a2 qv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// IQ4_NL Variation 2: Software Prefetching + Fast Dequant (`grim_dot4_iq4nl_q81_gemv_prefetch`)
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4nl_q81_gemv_prefetch(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4nl,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int n_blocks = K / 32;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const unsigned char* b0 = B_iq4nl + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Prologue
    int blk_curr = lane;
    bool blk_curr_valid = (blk_curr < n_blocks);
    float d_a_curr = 0.0f;
    int a4_curr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (blk_curr_valid) {
        const unsigned char* a_blk = a_row + (long long)blk_curr * GRIM_Q8_1_BYTES;
        d_a_curr = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        __builtin_memcpy(a4_curr, a_blk + 4, 32);
    }

    float d_w_curr[4];
    grim_u128_a2 qv_curr[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        if (blk_curr_valid && j < active_cols) {
            const unsigned char* b_blk = b0 + j * col_stride + (long long)blk_curr * 18;
            d_w_curr[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            qv_curr[j] = *(const grim_u128_a2*)(b_blk + 2);
        } else {
            d_w_curr[j] = 0.0f;
            qv_curr[j] = (grim_u128_a2){0, 0, 0, 0};
        }
    }

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk_next = blk_base + 32 + lane;
        const bool blk_next_valid = (blk_next < n_blocks);

        float d_a_next = 0.0f;
        int a4_next[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (blk_next_valid) {
            const unsigned char* a_blk = a_row + (long long)blk_next * GRIM_Q8_1_BYTES;
            d_a_next = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4_next, a_blk + 4, 32);
        }

        float d_w_next[4];
        grim_u128_a2 qv_next[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_next_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk_next * 18;
                d_w_next[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv_next[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w_next[j] = 0.0f;
                qv_next[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv_curr[j].x, qv_curr[j].y, qv_curr[j].z, qv_curr[j].w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4_curr[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                pos = grim_sdot4(a4_curr[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            if (blk_curr_valid) {
                facc[j] += d_w_curr[j] * d_a_curr * (float)pos;
            }
        }

        // Advance pipeline
        blk_curr_valid = blk_next_valid;
        d_a_curr = d_a_next;
        #pragma unroll
        for (int w = 0; w < 8; w++) a4_curr[w] = a4_next[w];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            d_w_curr[j] = d_w_next[j];
            qv_curr[j] = qv_next[j];
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// IQ4_NL Variation 3: 8-Column Wave Tile (`grim_dot4_iq4nl_q81_gemv_col8`)
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4nl_q81_gemv_col8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4nl,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 8;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int n_blocks = K / 32;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 8 <= N) ? 8 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const unsigned char* b0 = B_iq4nl + (long long)col_base * col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8];
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[8];
        grim_u128_a2 qv[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// IQ4_NL Variation 4: Dual-Row Weight Reuse (`grim_dot4_iq4nl_q81_gemv_rows_r2`) for M=2
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4nl_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4nl,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);

    const int n_blocks = K / 32;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const unsigned char* b0 = B_iq4nl + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a0 = 0.0f;
        float d_a1 = 0.0f;
        int a4_0[8];
        int a4_1[8];
        if (blk_valid) {
            const unsigned char* a_blk0 = a_row0 + (long long)blk * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (long long)blk * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        float d_w[4];
        grim_u128_a2 qv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
            int pos0 = 0;
            int pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                const int q_lo = grim_kv4_iq4xs_valu_fast(qw[w]);
                const int q_hi = grim_kv4_iq4xs_valu_fast(qw[w] >> 4);
                pos0 = grim_sdot4(a4_0[w],     q_lo, pos0);
                pos0 = grim_sdot4(a4_0[w + 4], q_hi, pos0);
                if (r1_valid) {
                    pos1 = grim_sdot4(a4_1[w],     q_lo, pos1);
                    pos1 = grim_sdot4(a4_1[w + 4], q_hi, pos1);
                }
            }
            facc0[j] += d_w[j] * d_a0 * (float)pos0;
            if (r1_valid) {
                facc1[j] += d_w[j] * d_a1 * (float)pos1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid) C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4xs_q81_gemv_sub_v2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);

        uint2 hdr_col[4];
        uint2 qv0_col[4];
        uint2 qv1_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                hdr_col[j] = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                qv0_col[j] = qs2[0];
                qv1_col[j] = qs2[1];
            } else {
                hdr_col[j] = make_uint2(0u, 0u);
                qv0_col[j] = make_uint2(0u, 0u);
                qv1_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned hdr = hdr_col[j].x;
            const unsigned sc_l4 = hdr_col[j].y;
            const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
            const unsigned scales_h = hdr >> 16;
            const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                         | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
            const float dl = d * (float)(ls - 32);

            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu(qw[w] & 0x0F0F0F0Fu),        pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu((qw[w] >> 4) & 0x0F0F0F0Fu), pos);
            }
            facc[j] += dl * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// Task 2.2 (fast decode): IQ4_XS sub-block-per-lane GEMV v7.
//
// v7 is v2 with EXACTLY ONE change: the IQ4_XS nibble -> codebook decode is
// done WORD-WIDE (grim_kv4_iq4xs_valu_fast) instead of BYTE-WIDE
// (grim_kv4_iq4xs_valu). Geometry, load pattern, arithmetic order and the
// per-lane superblock walk are untouched, so v7 is bit-exact vs v2.
//
// Why it matters: the load probes (grim_iq4xs_q81_gemv_load_probe) show v2's
// A+B access pattern already runs at 97-99% of the measured DRAM stream
// ceiling. The 20-25% shortfall is a COMPUTE bubble: the wave issues its
// A+B loads, waits, then runs ~810 VALU decode instructions per superblock
// iteration with no memory request in flight.
//
// SASS of the per-column decode block in v2:
//   303 instructions, 72 v_perm_b32, 34 s_wait_alu
// The 72 v_perm are 8 per 32-bit word (2 per byte -- see the helper comment):
// the old helper computes 4 identical lookups per v_perm and discards 3.
//
// v7's block: ~120 instructions, 16 v_perm. That is a 2.5x cut of the only
// phase that keeps DRAM idle, which is the whole gap to the ceiling.
//
// Same trick applies to the low/high nibble pair: the high path is
// `qw >> 4` because only bits 0..3 of each byte are consumed, so the
// contamination from the next byte's low nibble cannot reach the decode.
// ─────────────────────────────────────────────────────────────────────────────
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4xs_q81_gemv_sub_v7(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);

        uint2 hdr_col[4];
        uint2 qv0_col[4];
        uint2 qv1_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                hdr_col[j] = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                qv0_col[j] = qs2[0];
                qv1_col[j] = qs2[1];
            } else {
                hdr_col[j] = make_uint2(0u, 0u);
                qv0_col[j] = make_uint2(0u, 0u);
                qv1_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned hdr = hdr_col[j].x;
            const unsigned sc_l4 = hdr_col[j].y;
            const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
            const unsigned scales_h = hdr >> 16;
            const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                         | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
            const float dl = d * (float)(ls - 32);

            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),       pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += dl * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// Task 2.2 (fast decode + early B issue): IQ4_XS sub-block-per-lane GEMV v8.
//
// v8 == v7 (word-wide nibble decode) with ONE more change: the B loads are
// issued BEFORE the A row is touched.
//
// Why: in v2/v7 the source computes `d_a` (the fp16 activation scale)
// immediately after the A load, and `fp16_to_float_device` is a branchy
// software conversion (~25 instructions + 3 branches). The compiler emits it
// BEFORE the B loads, so the 8 DRAM-bound B requests are not even issued
// until the A conversion has finished. The SASS of v7 shows exactly that:
//
//   raw 178  global_load_d16_b16   (A scale)
//   raw 192..231                   fp16 -> f32 conversion (stalls on A)
//   raw 234,235                    global_load_b128 x2 (A activations)
//   raw 249..309                   global_load_b64/b128 x8 (B, DRAM)
//   raw 366  s_wait_loadcnt 0x0    <-- all DRAM latency exposed here
//
// Issuing the B loads first means the DRAM requests are in flight while the
// A conversion runs, and the final wait retires ~60 instructions earlier.
//
// Everything else is untouched: same decode, same arithmetic order, same
// per-lane superblock walk => bit-exact vs v2 (and vs v7).
// ─────────────────────────────────────────────────────────────────────────────
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4xs_q81_gemv_sub_v8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        // (1) Issue the DRAM-bound B requests FIRST: 4 columns x (8 B header
        //     + 16 B quants). They are the long-latency loads, so they get the
        //     most issue-to-use distance.
        uint2 hdr_col[4];
        uint2 qv0_col[4];
        uint2 qv1_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                hdr_col[j] = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                qv0_col[j] = qs2[0];
                qv1_col[j] = qs2[1];
            } else {
                hdr_col[j] = make_uint2(0u, 0u);
                qv0_col[j] = make_uint2(0u, 0u);
                qv1_col[j] = make_uint2(0u, 0u);
            }
        }

        // (2) Then the A row (L2-resident, short latency). Both the scale and
        //     the activation bytes are requested BEFORE the fp16 scale
        //     conversion, so the conversion's stall delays neither the B
        //     requests nor the A activation requests.
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const unsigned short a_scale = ((const unsigned short*)a_blk)[0];
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);
        const float d_a = fp16_to_float_device(a_scale);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned hdr = hdr_col[j].x;
            const unsigned sc_l4 = hdr_col[j].y;
            const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
            const unsigned scales_h = hdr >> 16;
            const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                         | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
            const float dl = d * (float)(ls - 32);

            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),       pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += dl * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// Task 2.3 diagnostics: decompose the v2 -> measured-stream-ceiling gap.
//
// Measured facts (Dev0/gfx1201, k=5120 n=17408, 8 rotating cold weight blobs):
//   stream ceiling 612.5 GB/s, v2 490.8 GB/s (80.1% of ceiling).
// The additive model (DRAM time + decode-VALU time) reproduces v2's runtime to
// within 1%, which says v2 exposes ~25 us of DRAM-idle "compute bubble" per
// launch: the wave issues its 12 B loads + 3 A loads, WAITS, then runs ~810
// VALU instructions with no memory request in flight.
//
// These probes isolate the two halves:
//   P1 load_probe : v2's EXACT A+B access pattern, ZERO decode compute.
//   P2 loadb_probe: v2's EXACT B access pattern, ZERO A load, ZERO decode.
//
//   P1 ~= stream ceiling  => load path is fine; the bubble is compute exposure.
//   P1 <  stream ceiling  => the access pattern itself is the limiter.
//   P2 >> P1              => the (tiny, L2-hot) A row costs real bandwidth.
//
// Both probes keep the loads live by folding them into an accumulator whose
// publish branch can never fire (same trick as grim_stream_read_probe).
// ─────────────────────────────────────────────────────────────────────────────
extern "C" __global__ void __launch_bounds__(32) grim_iq4xs_q81_gemv_load_probe(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    unsigned acc = 0u;
    for (int sb = slot; sb < n_sb; sb += 4) {
        // --- A row: identical to v2 (fp16 scale + 32 B of int8 codes) ---
        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const unsigned da = ((const unsigned short*)a_blk)[0];
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);
        acc ^= da ^ (unsigned)a4[0] ^ (unsigned)a4[1] ^ (unsigned)a4[2]
                   ^ (unsigned)a4[3] ^ (unsigned)a4[4] ^ (unsigned)a4[5]
                   ^ (unsigned)a4[6] ^ (unsigned)a4[7];

        // --- B row: identical to v2 (uint2 header + two uint2 quants) ---
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                const uint2 hdr = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                const uint2 q0 = qs2[0];
                const uint2 q1 = qs2[1];
                acc ^= hdr.x ^ hdr.y ^ q0.x ^ q0.y ^ q1.x ^ q1.y;
            }
        }
    }
    if (acc == 0xDEADBEEFu) C[(long long)row * N + col_base] = (float)acc;
}

// B-only twin of grim_iq4xs_q81_gemv_load_probe (no A row traffic).
extern "C" __global__ void __launch_bounds__(32) grim_iq4xs_q81_gemv_loadb_probe(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    unsigned acc = 0u;
    for (int sb = slot; sb < n_sb; sb += 4) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                const uint2 hdr = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                const uint2 q0 = qs2[0];
                const uint2 q1 = qs2[1];
                acc ^= hdr.x ^ hdr.y ^ q0.x ^ q0.y ^ q1.x ^ q1.y;
            }
        }
    }
    if (acc == 0xDEADBEEFu) C[(long long)row * N + col_base] = (float)acc;
}


// ─────────────────────────────────────────────────────────────────────────────
// Task 2.3 v5: v2 with MANUAL software pipelining.
//
// v2's inner loop is strictly serialised per wave:
//     issue 12 B loads + 3 A loads  ->  WAIT for all of them  ->  ~810 VALU
//     instructions of IQ4XS decode with NOTHING in flight.
// Because every resident wave runs the same code, they stay in phase, so the
// whole GPU alternates between "DRAM saturated" and "DRAM idle". Measured:
// 80% of the stream ceiling on both real 27B shapes.
//
// v5 issues the NEXT superblock's loads at the TOP of the current iteration,
// so the decode VALU work runs while the next iteration's data streams in.
// Same 32-thread CTA, same 4-column geometry, same arithmetic order (and the
// same per-lane superblock order) => bit-exact vs v2.
//
// Cost: one extra B buffer (4 cols x (uint2 hdr + uint2 q0 + uint2 q1) = 24
// VGPR) plus one extra A buffer (8 int + 1 float = 9 VGPR). Occupancy drops
// from ~8 to ~5 waves/SIMD, which the A/B harness measures directly.
// ─────────────────────────────────────────────────────────────────────────────
struct GrimIq4xsSb {
    uint2 hdr[4];
    uint2 qv0[4];
    uint2 qv1[4];
    int   a4[8];
    float da;
};

__device__ __forceinline__ void grim_iq4xs_load_sb(
    const unsigned char* a_row,
    const unsigned char* b0,
    long long col_stride,
    int active_cols,
    int sb,
    int sub,
    GrimIq4xsSb& s)
{
    const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
    s.da = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
    __builtin_memcpy(s.a4, a_blk + 4, 32);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j < active_cols) {
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
            s.hdr[j] = ((const uint2*)b_sb)[0];
            const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
            s.qv0[j] = qs2[0];
            s.qv1[j] = qs2[1];
        } else {
            s.hdr[j] = make_uint2(0u, 0u);
            s.qv0[j] = make_uint2(0u, 0u);
            s.qv1[j] = make_uint2(0u, 0u);
        }
    }
}

__device__ __forceinline__ void grim_iq4xs_compute_sb(
    const GrimIq4xsSb& s,
    int active_cols,
    int sub,
    float* facc)
{
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j >= active_cols) break;
        const unsigned hdr = s.hdr[j].x;
        const unsigned sc_l4 = s.hdr[j].y;
        const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
        const unsigned scales_h = hdr >> 16;
        const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                     | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
        const float dl = d * (float)(ls - 32);

        const unsigned qw[4] = {s.qv0[j].x, s.qv0[j].y, s.qv1[j].x, s.qv1[j].y};
        int pos = 0;
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            pos = grim_sdot4(s.a4[w],     grim_kv4_iq4xs_valu(qw[w] & 0x0F0F0F0Fu),        pos);
            pos = grim_sdot4(s.a4[w + 4], grim_kv4_iq4xs_valu((qw[w] >> 4) & 0x0F0F0F0Fu), pos);
        }
        facc[j] += dl * s.da * (float)pos;
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4xs_q81_gemv_sub_v5(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    GrimIq4xsSb cur;
    GrimIq4xsSb nxt;

    // Prologue: fetch the first superblock this lane owns.
    grim_iq4xs_load_sb(a_row, b0, col_stride, active_cols, slot, sub, cur);

    for (int sb = slot; sb < n_sb; sb += 4) {
        const int sb_n = sb + 4;
        const bool has_next = (sb_n < n_sb);
        // ISSUE NEXT: the loads for sb+4 go out before this iteration's VALU.
        if (has_next) {
            grim_iq4xs_load_sb(a_row, b0, col_stride, active_cols, sb_n, sub, nxt);
        }
        // CONSUME CURRENT: ~810 VALU instructions, overlapped with the loads
        // issued above.
        grim_iq4xs_compute_sb(cur, active_cols, sub, facc);
        if (has_next) {
            cur = nxt;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// Task 2.3 v5b: pipelined v2 that REUSES the consumed column registers
// instead of allocating a second buffer.
//
// v5 (above) allocates a full second B+A buffer: 57 -> 94 VGPR, which drops
// occupancy from 8 waves/SIMD to 5 (512 VGPR file / 94) and loses more than
// the overlap wins. v5b keeps v2's 57-VGPR footprint:
//
//   cur[j] holds the B data for (superblock sb, column j). Column j is
//   consumed at the top of the column loop; the register set is then
//   REFILLED with the B data for (sb+4, column j) -- i.e. the next
//   superblock's column. The refill loads are issued spread across the
//   ~810 VALU instructions of the decode, so the memory system always has
//   requests in flight instead of idling for the whole compute phase.
//
// The A row keeps v2's behaviour (loaded at the top of the iteration): A is
// L2-resident and tiny, and the outstanding B refill requests cover its
// latency.
//
// Same arithmetic, same per-lane superblock order => bit-exact vs v2.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4xs_q81_gemv_sub_v5b(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint2 hdr[4];
    uint2 qv0[4];
    uint2 qv1[4];
    int   a4[8];
    float da;

    // Prologue: the first superblock this lane owns (sb = slot).
    {
        const unsigned char* a_blk = a_row + (slot * 8 + sub) * GRIM_Q8_1_BYTES;
        da = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        __builtin_memcpy(a4, a_blk + 4, 32);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned char* b_sb = b0 + j * col_stride + (long long)slot * 136;
        hdr[j] = ((const uint2*)b_sb)[0];
        const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
        qv0[j] = qs2[0];
        qv1[j] = qs2[1];
    }

    for (int sb = slot; sb < n_sb; sb += 4) {
        const int sb_n = sb + 4;
        const bool has_next = (sb_n < n_sb);

        const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        da = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        __builtin_memcpy(a4, a_blk + 4, 32);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned hdr_v = hdr[j].x;
            const unsigned sc_l4 = hdr[j].y;
            const float d = fp16_to_float_device((unsigned short)(hdr_v & 0xFFFFu));
            const unsigned scales_h = hdr_v >> 16;
            const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                         | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
            const float dl = d * (float)(ls - 32);

            const unsigned qw[4] = {qv0[j].x, qv0[j].y, qv1[j].x, qv1[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu(qw[w] & 0x0F0F0F0Fu),        pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu((qw[w] >> 4) & 0x0F0F0F0Fu), pos);
            }
            facc[j] += dl * da * (float)pos;

            // Refill this column's registers with the NEXT superblock's data.
            // The store depends on the load, but nothing else in this
            // iteration reads these registers, so the load issues without
            // stalling the decode.
            if (has_next) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb_n * 136;
                hdr[j] = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                qv0[j] = qs2[0];
                qv1[j] = qs2[1];
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// Task 2.2 v4: WhiteCrow v5-style 4-wave CTA (128 threads) with 4-superblock
// unroll stride and ZERO LDS / zero __syncthreads.
//
// Key architecture:
//   - blockDim.x = 128 (4 waves).
//   - col_base = blockIdx.x * 16 + wave * 4.
//   - Each wave processes 4 output columns completely independently.
//   - __shfl_xor default width 32 stays wave-local, matching v2 accumulation.
//   - Loop: outer stride 16, unroll 4 superblocks strictly ascending per lane:
//       s0 = 0..n_sb step 16, sb = s0 + slot + u * 4 (break if sb >= n_sb).
//   - Bit-identical to v2 by construction.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq4xs_q81_gemv_sub_v4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s0 = 0; s0 < n_sb; s0 += 16) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const int sb = s0 + slot + u * 4;
            if (sb >= n_sb) break;

            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            int a4[8];
            __builtin_memcpy(a4, a_blk + 4, 32);

            uint2 hdr_col[4];
            uint2 qv0_col[4];
            uint2 qv1_col[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                    hdr_col[j] = ((const uint2*)b_sb)[0];
                    const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                    qv0_col[j] = qs2[0];
                    qv1_col[j] = qs2[1];
                } else {
                    hdr_col[j] = make_uint2(0u, 0u);
                    qv0_col[j] = make_uint2(0u, 0u);
                    qv1_col[j] = make_uint2(0u, 0u);
                }
            }

            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                const unsigned hdr = hdr_col[j].x;
                const unsigned sc_l4 = hdr_col[j].y;
                const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
                const unsigned scales_h = hdr >> 16;
                const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                             | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
                const float dl = d * (float)(ls - 32);

                const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
                int pos = 0;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu(qw[w] & 0x0F0F0F0Fu),        pos);
                    pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu((qw[w] >> 4) & 0x0F0F0F0Fu), pos);
                }
                facc[j] += dl * d_a * (float)pos;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// Task 2.2 v3: the v2 wave (32 threads, 4 columns, slot-strided super-blocks,
// identical accumulation order) with TWO changes only:
//   1. block 256 = 8 waves per CTA -> 32 output columns per CTA;
//   2. the q8_1 activation row is staged in STATIC LDS once per CTA by a
//      cooperative load, so the row is read from GLOBAL memory once instead
//      of once per 4-column block (v2 re-read it n/4 times; v3 reads it
//      n/32 times — 8x less activation traffic; B streams once either way).
// The per-lane FP32 accumulation order is byte-for-byte the v2 loop, so the
// outputs are BIT-IDENTICAL to v2 (pinned by iq4xs_gemv_sub_v3_parity).
// Static LDS sized for the largest production K (down-proj 17408 ->
// 68 super-blocks x 8 q8_1 blocks x 36 B = 19584 B, rounded to 20480); the
// launcher refuses K above that and falls back to v2.
extern "C" __global__ void __launch_bounds__(256) grim_dot4_iq4xs_q81_gemv_sub_v3(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq4xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned char s_act[20480];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.y;
    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const int row_bytes = n_sb * 8 * GRIM_Q8_1_BYTES;

    // Cooperative row load BEFORE any per-wave early-out: every thread must
    // reach the __syncthreads or the CTA deadlocks.
    if (row < M && row_bytes <= (int)sizeof(s_act)) {
        const unsigned char* a_row_g = A_q81 + (long long)row * row_bytes;
        for (int i = tid; i < row_bytes; i += 256) s_act[i] = a_row_g[i];
    }
    __syncthreads();

    const int col_base = blockIdx.x * 32 + wave * 4;
    if (row >= M || col_base >= N || row_bytes > (int)sizeof(s_act)) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = slot; sb < n_sb; sb += 4) {
        const unsigned char* a_blk = s_act + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4[8];
        __builtin_memcpy(a4, a_blk + 4, 32);

        uint2 hdr_col[4];
        uint2 qv0_col[4];
        uint2 qv1_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                hdr_col[j] = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                qv0_col[j] = qs2[0];
                qv1_col[j] = qs2[1];
            } else {
                hdr_col[j] = make_uint2(0u, 0u);
                qv0_col[j] = make_uint2(0u, 0u);
                qv1_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned hdr = hdr_col[j].x;
            const unsigned sc_l4 = hdr_col[j].y;
            const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
            const unsigned scales_h = hdr >> 16;
            const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                         | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
            const float dl = d * (float)(ls - 32);

            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu(qw[w] & 0x0F0F0F0Fu),        pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu((qw[w] >> 4) & 0x0F0F0F0Fu), pos);
            }
            facc[j] += dl * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// PLAN-iq4xs-multirow: IQ4_XS multi-row GEMV v9. Separate arm; the M=1
// production dispatch (v8, commit 97738ef2) and the host dequant oracle are
// untouched by this kernel.
//
// One CTA decodes B (v8's B-first load order + grim_kv4_iq4xs_valu_fast
// word-wide decode) ONCE and dots it against R activation rows, amortizing
// the decode exposure (v8: 293.3 GB/s at gate/up, 94.1% of 311.6 ceiling;
// load-only probe: 99.6% of ceiling). Grid: blockIdx.x = ceil(N/4),
// blockIdx.y = ceil(M/R); blockDim (32,1,1). R is a compile-time macro;
// R=2 = speculative decode, R=8 = prefill. Rows past M are skipped
// per-row (no early-return — the CTA must stay alive for the valid rows).
// ─────────────────────────────────────────────────────────────────────────────
#define GRIM_ROWS_KERNEL(R, SFX)                                          \
extern "C" __global__ void __launch_bounds__(32)                          \
grim_dot4_iq4xs_q81_gemv_rows##SFX(                                       \
    const unsigned char* __restrict__ A_q81,                              \
    const unsigned char* __restrict__ B_iq4xs,                            \
    float* __restrict__ C, int M, int N, int K)                           \
{                                                                           \
    const int lane = threadIdx.x;                                           \
    const int col_base = blockIdx.x * 4;                                    \
    const int row_base = blockIdx.y * R;                                    \
    if (col_base >= N) return;                                              \
    if (row_base >= M) return;\
    const int sub  = lane & 7;                                              \
    const int slot = lane >> 3;                                             \
    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;                          \
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);       \
    const long long col_stride = (long long)n_sb * 136;                     \
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;   \
    float facc[R][4];                                                       \
    _Pragma("unroll")                                                       \
    for (int r = 0; r < R; r++)                                             \
        _Pragma("unroll")                                                   \
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;                      \
    for (int sb = slot; sb < n_sb; sb += 4) {                               \
        uint2 hdr_col[4];                                                   \
        uint2 qv0_col[4];                                                   \
        uint2 qv1_col[4];                                                   \
        _Pragma("unroll")                                                   \
        for (int j = 0; j < 4; j++) {                                       \
            if (j < active_cols) {                                          \
                const unsigned char* b_sb = b0 + j * col_stride +           \
                    (long long)sb * 136;                                    \
                hdr_col[j] = ((const uint2*)b_sb)[0];                       \
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);     \
                qv0_col[j] = qs2[0];                                        \
                qv1_col[j] = qs2[1];                                        \
            } else {                                                        \
                hdr_col[j] = make_uint2(0u, 0u);                            \
                qv0_col[j] = make_uint2(0u, 0u);                            \
                qv1_col[j] = make_uint2(0u, 0u);                            \
            }                                                               \
        }                                                                   \
        _Pragma("unroll")                                                   \
        for (int r = 0; r < R; r++) {                                       \
            const int row = row_base + r;\
            if (row < M) {\
            const unsigned char* a_row = A_q81 +                            \
                (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES; \
            const unsigned char* a_blk = a_row +                            \
                (sb * 8 + sub) * GRIM_Q8_1_BYTES;                           \
            const unsigned short a_scale =                                  \
                ((const unsigned short*)a_blk)[0];                          \
            int a4[8];                                                      \
            __builtin_memcpy(a4, a_blk + 4, 32);                            \
            const float d_a = fp16_to_float_device(a_scale);                \
            _Pragma("unroll")                                               \
            for (int j = 0; j < 4; j++) {                                   \
                const unsigned hdr = hdr_col[j].x;                          \
                const unsigned sc_l4 = hdr_col[j].y;                        \
                const float d = fp16_to_float_device(                       \
                    (unsigned short)(hdr & 0xFFFFu));                       \
                const unsigned scales_h = hdr >> 16;                        \
                const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)         \
                    | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);        \
                const float dl = d * (float)(ls - 32);                     \
                const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y,         \
                                        qv1_col[j].x, qv1_col[j].y};        \
                int pos = 0;                                                \
                _Pragma("unroll")                                           \
                for (int w = 0; w < 4; w++) {                               \
                    pos = grim_sdot4(a4[w],                                 \
                        grim_kv4_iq4xs_valu_fast(qw[w]), pos);              \
                    pos = grim_sdot4(a4[w + 4],                             \
                        grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);         \
                }                                                           \
                facc[r][j] += dl * d_a * (float)pos;                       \
            }                                                               \
            }\
        }                                                                   \
    }                                                                       \
    _Pragma("unroll")                                                       \
    for (int r = 0; r < R; r++) {                                           \
        _Pragma("unroll")                                                   \
        for (int j = 0; j < 4; j++) {                                       \
            _Pragma("unroll")                                               \
            for (int off = 16; off > 0; off >>= 1)                          \
                facc[r][j] += __shfl_xor(facc[r][j], off);                  \
        }                                                                   \
    }                                                                       \
    if (lane == 0) {                                                        \
        _Pragma("unroll")                                                   \
        for (int r = 0; r < R; r++) {                                       \
            const int row = row_base + r;                                   \
        _Pragma("unroll")\
        for (int j = 0; j < 4; j++)\
            if (j < active_cols && row < M)\
                C[(long long)row * N + col_base + j] = facc[r][j];          \
        }                                                                   \
    }                                                                       \
}

GRIM_ROWS_KERNEL(2, _r2)
GRIM_ROWS_KERNEL(8, _r8)
#undef GRIM_ROWS_KERNEL

// ─────────────────────────────────────────────────────────────────────────────
// PLAN-iq4xs-multirow follow-up: hoisted-kv multi-row GEMV (hv). The r2/r8
// bodies above recompute grim_kv4_iq4xs_valu_fast inside the per-row loop,
// so the compiler duplicates the nibble decode 2x/8x (SASS: r8 = 512
// v_perm / 256 v_dot4 per iteration vs v8's 64/32; 84 VGPR). hv decodes
// each (j,w) word-pair ONCE per superblock into lo/hi int kvalues and
// reuses them across R rows; only the A-side (a4, d_a) is per-row.
// Grid: blockIdx.x = ceil(N/4), blockIdx.y = ceil(M/R); block (32,1,1).
// R is a runtime argument (hv_with). Rows past M are skipped per-row.
// ─────────────────────────────────────────────────────────────────────────────
#define GRIM_ROWS_HV_KERNEL(FNAME, R)                                     \
extern "C" __global__ void __launch_bounds__(128)                         \
FNAME(                                                                       \
    const unsigned char* __restrict__ A_q81,                              \
    const unsigned char* __restrict__ B_iq4xs,                            \
    float* __restrict__ C, int M, int N, int K)                           \
{                                                                           \
    const int wave = threadIdx.x >> 5;                                      \
    const int lane = threadIdx.x & 31;                                      \
    const int col_base = blockIdx.x * 16 + wave * 4;                        \
    const int row_base = blockIdx.y * R;                                    \
    if (col_base >= N) return;                                              \
    if (row_base >= M) return;\
    const int sub  = lane & 7;                                              \
    const int slot = lane >> 3;                                             \
    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;                          \
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);       \
    const long long col_stride = (long long)n_sb * 136;                     \
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;   \
    float facc[R][4];                                                       \
    _Pragma("unroll")                                                       \
    for (int r = 0; r < R; r++)                                             \
        _Pragma("unroll")                                                   \
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;                      \
    for (int sb = slot; sb < n_sb; sb += 4) {                               \
        uint2 hdr_col[4];                                                   \
        uint2 qv0_col[4];                                                   \
        uint2 qv1_col[4];                                                   \
        _Pragma("unroll")                                                   \
        for (int j = 0; j < 4; j++) {                                       \
            if (j < active_cols) {                                          \
                const unsigned char* b_sb = b0 + j * col_stride +           \
                    (long long)sb * 136;                                    \
                hdr_col[j] = ((const uint2*)b_sb)[0];                       \
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);     \
                qv0_col[j] = qs2[0];                                        \
                qv1_col[j] = qs2[1];                                        \
            } else {                                                        \
                hdr_col[j] = make_uint2(0u, 0u);                            \
                qv0_col[j] = make_uint2(0u, 0u);                            \
                qv1_col[j] = make_uint2(0u, 0u);                            \
            }                                                               \
        }                                                                   \
        float dl_col[4];                                                    \
        int kv_lo[4][4];                                                    \
        int kv_hi[4][4];                                                    \
        _Pragma("unroll")                                                   \
        for (int j = 0; j < 4; j++) {                                       \
            if (j >= active_cols) { dl_col[j] = 0.0f; for (int w = 0; w < 4; w++) { kv_lo[j][w] = 0; kv_hi[j][w] = 0; } continue; }\
            const unsigned hdr = hdr_col[j].x;                              \
            const unsigned sc_l4 = hdr_col[j].y;                            \
            const float d = fp16_to_float_device(                           \
                (unsigned short)(hdr & 0xFFFFu));                           \
            const unsigned scales_h = hdr >> 16;                            \
            const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)             \
                | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);            \
            dl_col[j] = d * (float)(ls - 32);                               \
            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y,             \
                                    qv1_col[j].x, qv1_col[j].y};            \
            _Pragma("unroll")                                               \
            for (int w = 0; w < 4; w++) {                                   \
                kv_lo[j][w] = grim_kv4_iq4xs_valu_fast(qw[w]);              \
                kv_hi[j][w] = grim_kv4_iq4xs_valu_fast(qw[w] >> 4);         \
            }                                                               \
        }                                                                   \
        _Pragma("unroll")                                                   \
        for (int r = 0; r < R; r++) {                                       \
            const int row = row_base + r;\
            if (row < M) {\
            const unsigned char* a_row = A_q81 +                            \
                (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES; \
            const unsigned char* a_blk = a_row +                            \
                (sb * 8 + sub) * GRIM_Q8_1_BYTES;                           \
            const unsigned short a_scale =                                  \
                ((const unsigned short*)a_blk)[0];                          \
            int a4[8];                                                      \
            __builtin_memcpy(a4, a_blk + 4, 32);                            \
            const float d_a = fp16_to_float_device(a_scale);                \
            _Pragma("unroll")                                               \
            for (int j = 0; j < 4; j++) {                                   \
                int pos = 0;                                                \
                _Pragma("unroll")                                           \
                for (int w = 0; w < 4; w++) {                               \
                    pos = grim_sdot4(a4[w], kv_lo[j][w], pos);              \
                    pos = grim_sdot4(a4[w + 4], kv_hi[j][w], pos);          \
                }                                                           \
                facc[r][j] += dl_col[j] * d_a * (float)pos;                \
            }                                                               \
            }\
        }                                                                   \
    }                                                                       \
    _Pragma("unroll")                                                       \
    for (int r = 0; r < R; r++) {                                           \
        _Pragma("unroll")                                                   \
        for (int j = 0; j < 4; j++) {                                       \
            _Pragma("unroll")                                               \
            for (int off = 16; off > 0; off >>= 1)                          \
                facc[r][j] += __shfl_xor(facc[r][j], off);                  \
        }                                                                   \
    }                                                                       \
    if (lane == 0) {                                                        \
        _Pragma("unroll")                                                   \
        for (int r = 0; r < R; r++) {                                       \
            const int row = row_base + r;                                   \
        _Pragma("unroll")\
        for (int j = 0; j < 4; j++)\
            if (j < active_cols && row < M)\
                C[(long long)row * N + col_base + j] = facc[r][j];          \
        }                                                                   \
    }                                                                       \
}

GRIM_ROWS_HV_KERNEL(grim_dot4_iq4xs_q81_gemv_rows_hv2, 2)
GRIM_ROWS_HV_KERNEL(grim_dot4_iq4xs_q81_gemv_rows_hv4, 4)
GRIM_ROWS_HV_KERNEL(grim_dot4_iq4xs_q81_gemv_rows_hv8, 8)
#undef GRIM_ROWS_HV_KERNEL

// Quest Q11 (2026-12-13): the same hv row-sharing structure for IQ4_NL. Only
// the B decode differs - IQ4_NL is 18 B per 32 weights with ONE f16 scale per
// block (no per-sub 6-bit scale), and shares the IQ4 codebook helper. Lane
// `sub` still owns one 32-weight block and `slot` strides 256-weight
// super-blocks, so the A-side and reduction are identical to the IQ4_XS form.
#define GRIM_ROWS_HV_IQ4NL_KERNEL(FNAME, R, RED)                                    \
extern "C" __global__ void __launch_bounds__(128)                               \
FNAME(                                                                         \
    const unsigned char* __restrict__ A_q81,                                    \
    const unsigned char* __restrict__ B_iq4nl,                                  \
    float* __restrict__ C, int M, int N, int K)                                 \
{                                                                              \
    const int wave = threadIdx.x >> 5;                                          \
    const int lane = threadIdx.x & 31;                                          \
    const int col_base = blockIdx.x * 16 + wave * 4;                            \
    const int row_base = blockIdx.y * R;                                        \
    if (col_base >= N || row_base >= M) return;                                 \
    const int sub  = lane & 7;                                                  \
    const int slot = lane >> 3;                                                 \
    const int n_sb = K / 256;                                                   \
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);           \
    const long long col_stride = (long long)n_sb * 144;                         \
    const unsigned char* b0 = B_iq4nl + (long long)col_base * col_stride;       \
    float facc[R][4];                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++)                                                \
        _Pragma("unroll")                                                      \
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;                         \
    for (int sb = slot; sb < n_sb; sb += 4) {                                  \
        float dl_col[4];                                                       \
        int kv_lo[4][4];                                                       \
        int kv_hi[4][4];                                                       \
        _Pragma("unroll")                                                      \
        for (int j = 0; j < 4; j++) {                                          \
            if (j < active_cols) {                                             \
                const unsigned char* b_blk = b0 + j * col_stride              \
                    + (long long)sb * 144 + sub * 18;                          \
                dl_col[j] = fp16_to_float_device(                              \
                    *(const unsigned short*)b_blk);                           \
                const grim_u128_a2 qv = *(const grim_u128_a2*)(b_blk + 2);    \
                const unsigned qw[4] = {qv.x, qv.y, qv.z, qv.w};              \
                _Pragma("unroll")                                              \
                for (int w = 0; w < 4; w++) {                                  \
                    kv_lo[j][w] = grim_kv4_iq4xs_valu_fast(qw[w]);             \
                    kv_hi[j][w] = grim_kv4_iq4xs_valu_fast(qw[w] >> 4);        \
                }                                                              \
            } else {                                                          \
                dl_col[j] = 0.0f;                                             \
                _Pragma("unroll")                                              \
                for (int w = 0; w < 4; w++) { kv_lo[j][w] = 0; kv_hi[j][w] = 0; } \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                           \
            const int row = row_base + r;                                      \
            if (row < M) {                                                     \
                const unsigned char* a_row = A_q81                            \
                    + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES; \
                const unsigned char* a_blk = a_row                           \
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;                         \
                const float d_a = fp16_to_float_device(                        \
                    ((const unsigned short*)a_blk)[0]);                        \
                int a4[8];                                                     \
                __builtin_memcpy(a4, a_blk + 4, 32);                           \
                _Pragma("unroll")                                              \
                for (int j = 0; j < 4; j++) {                                  \
                    int pos = 0;                                               \
                    _Pragma("unroll")                                          \
                    for (int w = 0; w < 4; w++) {                              \
                        pos = grim_sdot4(a4[w], kv_lo[j][w], pos);             \
                        pos = grim_sdot4(a4[w + 4], kv_hi[j][w], pos);         \
                    }                                                          \
                    facc[r][j] += dl_col[j] * d_a * (float)pos;                \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    _Pragma("unroll") \
    for (int r = 0; r < R; r++) { \
        _Pragma("unroll") \
        for (int j = 0; j < 4; j++) facc[r][j] = RED(facc[r][j]); \
    } \
    if (lane == 0) {                                                           \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                           \
            const int row = row_base + r;                                      \
            _Pragma("unroll")                                                  \
            for (int j = 0; j < 4; j++)                                        \
                if (j < active_cols && row < M)                                \
                    C[(long long)row * N + col_base + j] = facc[r][j];         \
        }                                                                      \
    }                                                                          \
}
GRIM_ROWS_HV_IQ4NL_KERNEL(grim_dot4_iq4nl_q81_gemv_rows_hv2, 2, grim_wave_sum_shfl)
GRIM_ROWS_HV_IQ4NL_KERNEL(grim_dot4_iq4nl_q81_gemv_rows_hv4, 4, grim_wave_sum_shfl)
GRIM_ROWS_HV_IQ4NL_KERNEL(grim_dot4_iq4nl_q81_gemv_rows_hv8, 8, grim_wave_sum_shfl)
GRIM_ROWS_HV_IQ4NL_KERNEL(grim_dot4_iq4nl_q81_gemv_rows_hv4_dpp, 4, grim_wave_sum_dpp)
GRIM_ROWS_HV_IQ4NL_KERNEL(grim_dot4_iq4nl_q81_gemv_rows_hv8_dpp, 8, grim_wave_sum_dpp)
#undef GRIM_ROWS_HV_IQ4NL_KERNEL

// Quest Q11 (2026-12-13): the hv row-sharing structure for Q4_K. Lane `sub`
// owns one 32-weight sub-block (16 B of qs, low nibble for even sub, high for
// odd), and each sub-block has its own 6-bit scale and min, so the epilogue is
// facc += d_a * (d*sc*pos - dmin*min*sum_a) with sum_a the Q8_1 block sum.
#define GRIM_ROWS_HV_Q4K_KERNEL(FNAME, R)                                       \
extern "C" __global__ void __launch_bounds__(128)                               \
FNAME(                                                                         \
    const unsigned char* __restrict__ A_q81,                                    \
    const unsigned char* __restrict__ B_q4k,                                    \
    float* __restrict__ C, int M, int N, int K)                                 \
{                                                                              \
    const int wave = threadIdx.x >> 5;                                          \
    const int lane = threadIdx.x & 31;                                          \
    const int col_base = blockIdx.x * 16 + wave * 4;                            \
    const int row_base = blockIdx.y * R;                                        \
    if (col_base >= N || row_base >= M) return;                                 \
    const int sub  = lane & 7;                                                  \
    const int slot = lane >> 3;                                                 \
    const int n_sb = K / 256;                                                   \
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);           \
    const long long col_stride = (long long)n_sb * 144;                         \
    const unsigned char* b0 = B_q4k + (long long)col_base * col_stride;         \
    float facc[R][4];                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++)                                                \
        _Pragma("unroll")                                                      \
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;                         \
    for (int sb = slot; sb < n_sb; sb += 4) {                                  \
        float ds_col[4];                                                       \
        float dm_col[4];                                                       \
        int kw[4][8];                                                          \
        _Pragma("unroll")                                                      \
        for (int j = 0; j < 4; j++) {                                          \
            if (j < active_cols) {                                             \
                const unsigned char* b_sb = b0 + j * col_stride               \
                    + (long long)sb * 144;                                     \
                const float d = fp16_to_float_device(                          \
                    *(const unsigned short*)(b_sb));                           \
                const float dmin = fp16_to_float_device(                       \
                    *(const unsigned short*)(b_sb + 2));                       \
                const unsigned char* scales = b_sb + 4;                        \
                int sc, mn;                                                    \
                if (sub < 4) {                                                 \
                    sc = scales[sub] & 63;                                     \
                    mn = scales[sub + 4] & 63;                                 \
                } else {                                                       \
                    sc = (scales[sub + 4] & 0x0F) | ((scales[sub - 4] >> 6) << 4); \
                    mn = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);    \
                }                                                              \
                ds_col[j] = d * (float)sc;                                     \
                dm_col[j] = dmin * (float)mn;                                   \
                const unsigned int* qs = (const unsigned int*)(b_sb + 16 + (sub / 2) * 32); \
                _Pragma("unroll")                                              \
                for (int w = 0; w < 8; w++) {                                   \
                    const unsigned int qword = qs[w];                          \
                    kw[j][w] = (sub & 1) ? (int)((qword >> 4) & 0x0F0F0F0Fu)   \
                                        : (int)(qword & 0x0F0F0F0Fu);          \
                }                                                              \
            } else {                                                           \
                ds_col[j] = 0.0f;                                              \
                dm_col[j] = 0.0f;                                              \
                _Pragma("unroll")                                              \
                for (int w = 0; w < 8; w++) kw[j][w] = 0;                       \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                           \
            const int row = row_base + r;                                      \
            if (row < M) {                                                     \
                const unsigned char* a_row = A_q81                            \
                    + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES; \
                const unsigned char* a_blk = a_row                           \
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;                         \
                const float d_a = fp16_to_float_device(                        \
                    ((const unsigned short*)a_blk)[0]);                        \
                int a4[8];                                                     \
                __builtin_memcpy(a4, a_blk + 4, 32);                           \
                int sum_i = 0;                                                 \
                _Pragma("unroll") for (int w = 0; w < 8; w++)                   \
                    _Pragma("unroll") for (int t = 0; t < 4; t++)               \
                        sum_i += (int)(signed char)((a4[w] >> (8 * t)) & 0xFF); \
                const float sum_a = (float)sum_i;                               \
                _Pragma("unroll")                                              \
                for (int j = 0; j < 4; j++) {                                  \
                    int pos = 0;                                               \
                    _Pragma("unroll")                                          \
                    for (int w = 0; w < 8; w++) pos = grim_sdot4(a4[w], kw[j][w], pos); \
                    facc[r][j] += d_a * (ds_col[j] * (float)pos                  \
                                        - dm_col[j] * sum_a);                  \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                               \
        _Pragma("unroll")                                                      \
        for (int j = 0; j < 4; j++) {                                          \
            _Pragma("unroll")                                                  \
            for (int off = 16; off > 0; off >>= 1)                             \
                facc[r][j] += __shfl_xor(facc[r][j], off);                     \
        }                                                                      \
    }                                                                          \
    if (lane == 0) {                                                           \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                           \
            const int row = row_base + r;                                      \
            _Pragma("unroll")                                                  \
            for (int j = 0; j < 4; j++)                                        \
                if (j < active_cols && row < M)                                \
                    C[(long long)row * N + col_base + j] = facc[r][j];         \
        }                                                                      \
    }                                                                          \
}
GRIM_ROWS_HV_Q4K_KERNEL(grim_dot4_q4k_q81_gemv_rows_hv2, 2)
GRIM_ROWS_HV_Q4K_KERNEL(grim_dot4_q4k_q81_gemv_rows_hv4, 4)
GRIM_ROWS_HV_Q4K_KERNEL(grim_dot4_q4k_q81_gemv_rows_hv8, 8)
#undef GRIM_ROWS_HV_Q4K_KERNEL

// ============================================================================
// IQ3 Family dot4 INT8 GEMV (Wave32 sub-block-per-lane)
// ============================================================================

__device__ __forceinline__ uint32_t grim_iq_sign_bytes(uint32_t s4) {
    return ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
}

__device__ __forceinline__ int grim_iq_negate(uint32_t grid, uint32_t t) {
    return (int)((grid ^ (t * 0xFFu)) + t);
}

__device__ __forceinline__ uint32_t grim_unpack_ksigns(const uint8_t v) {
    const uint32_t p = (uint32_t)__builtin_popcount((unsigned int)v) & 1u;
    const uint32_t s = (uint32_t)v ^ (p << 7);
    return s * 0x01010101u;
}

// ----------------------------------------------------------------------------
// IQ3_XXS dot4 GEMV (98 bytes per 256 weights, 8 sub-blocks of 32 weights)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3xxs_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const unsigned char* b0 = B_iq3xxs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t aux_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* ss = b_sb + 66;
                const uint32_t aux = ((const uint32_t*)ss)[sub];
                db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                aux_col[j] = aux;
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db_col[j] = 0.0f;
                aux_col[j] = 0u;
                q_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t aux = aux_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g0 = IQ3XXS_GRID[q_sub[2 * l + 0]];
                const uint32_t g1 = IQ3XXS_GRID[q_sub[2 * l + 1]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// ----------------------------------------------------------------------------
// IQ3_XXS Dual-Row Weight Reuse dot4 GEMV (M=2)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3xxs_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ uint32_t s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_grid[i] = IQ3XXS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const unsigned char* b0 = B_iq3xxs + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f;
        int a4_0[8] = {0}, a4_1[8] = {0};
        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t aux_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* ss = b_sb + 66;
                const uint32_t aux = ((const uint32_t*)ss)[sub];
                db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                aux_col[j] = aux;
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db_col[j] = 0.0f;
                aux_col[j] = 0u;
                q_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t aux = aux_col[j];
            int sumi0 = 0, sumi1 = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g0 = s_grid[q_sub[2 * l + 0]];
                const uint32_t g1 = s_grid[q_sub[2 * l + 1]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi0 = grim_sdot4(a4_0[2 * l + 0], grid_l, sumi0);
                sumi0 = grim_sdot4(a4_0[2 * l + 1], grid_h, sumi0);
                if (r1_valid) {
                    sumi1 = grim_sdot4(a4_1[2 * l + 0], grid_l, sumi1);
                    sumi1 = grim_sdot4(a4_1[2 * l + 1], grid_h, sumi1);
                }
            }
            facc0[j] += db_col[j] * d_a0 * (float)sumi0;
            if (r1_valid) {
                facc1[j] += db_col[j] * d_a1 * (float)sumi1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid)
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}

// ----------------------------------------------------------------------------
// IQ3_XXS Quad-Row Weight Reuse dot4 GEMV (M >= 3)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3xxs_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ uint32_t s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_grid[i] = IQ3XXS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 4 <= M) ? 4 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const unsigned char* b0 = B_iq3xxs + (long long)col_base * col_stride;

    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int a4[4][8];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (sb_valid && r < active_rows) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + r) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t aux_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* ss = b_sb + 66;
                const uint32_t aux = ((const uint32_t*)ss)[sub];
                db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                aux_col[j] = aux;
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db_col[j] = 0.0f;
                aux_col[j] = 0u;
                q_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t aux = aux_col[j];
            int sumi[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g0 = s_grid[q_sub[2 * l + 0]];
                const uint32_t g1 = s_grid[q_sub[2 * l + 1]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    if (r < active_rows) {
                        sumi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi[r]);
                        sumi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                if (r < active_rows) {
                    facc[r][j] += db_col[j] * d_a[r] * (float)sumi[r];
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (r < active_rows) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j < active_cols) {
                        C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// IQ3_XXS 5-Row Weight Reuse dot4 GEMV (M == 5, depth=4 MTP verify in 1 pass)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3xxs_q81_gemv_rows_r5(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ uint32_t s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_grid[i] = IQ3XXS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 5;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 5 <= M) ? 5 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const unsigned char* b0 = B_iq3xxs + (long long)col_base * col_stride;

    float facc[5][4];
    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[5][8];
        #pragma unroll
        for (int r = 0; r < 5; r++) {
            if (sb_valid && r < active_rows) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + r) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t aux_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* ss = b_sb + 66;
                const uint32_t aux = ((const uint32_t*)ss)[sub];
                db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                aux_col[j] = aux;
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db_col[j] = 0.0f;
                aux_col[j] = 0u;
                q_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t aux = aux_col[j];
            int sumi[5] = {0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g0 = s_grid[q_sub[2 * l + 0]];
                const uint32_t g1 = s_grid[q_sub[2 * l + 1]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int r = 0; r < 5; r++) {
                    if (r < active_rows) {
                        sumi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi[r]);
                        sumi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 5; r++) {
                if (r < active_rows) {
                    facc[r][j] += db_col[j] * d_a[r] * (float)sumi[r];
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 5; r++) {
            if (r < active_rows) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j < active_cols) {
                        C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// IQ3_S dot4 GEMV (110 bytes per 256 weights, 8 sub-blocks of 32 weights)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3s_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3s,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t signs_col[4];
        uint8_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = qh[sub];
                
                const unsigned char* signs = b_sb + 74;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
            } else {
                db_col[j] = 0.0f;
                q_col[j] = make_uint2(0u, 0u);
                qh_col[j] = 0;
                signs_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t signs32 = signs_col[j];
            const uint32_t qh = qh_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = IQ3S_GRID[idx0];
                const uint32_t g1 = IQ3S_GRID[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// ----------------------------------------------------------------------------
// IQ3_S Dual-Row Weight Reuse dot4 GEMV (M=2)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3s_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3s,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int a4[4][8];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (sb_valid && (row_base + r < M)) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + r) * a_row_stride + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t signs_col[4];
        uint8_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = qh[sub];
                const unsigned char* signs = b_sb + 74;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
            } else {
                db_col[j] = 0.0f;
                q_col[j] = make_uint2(0u, 0u);
                qh_col[j] = 0;
                signs_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t signs32 = signs_col[j];
            const uint32_t qh = qh_col[j];
            int sumi[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = IQ3S_GRID[idx0];
                const uint32_t g1 = IQ3S_GRID[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    if (row_base + r < M) {
                        sumi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi[r]);
                        sumi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                if (row_base + r < M) {
                    facc[r][j] += db_col[j] * d_a[r] * (float)sumi[r];
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        if (row_base + r >= M) break;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3s_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3s,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f;
        int a4_0[8] = {0}, a4_1[8] = {0};
        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t signs_col[4];
        uint8_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = qh[sub];
                
                const unsigned char* signs = b_sb + 74;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
            } else {
                db_col[j] = 0.0f;
                q_col[j] = make_uint2(0u, 0u);
                qh_col[j] = 0;
                signs_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t signs32 = signs_col[j];
            const uint32_t qh = qh_col[j];
            int sumi0 = 0, sumi1 = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = IQ3S_GRID[idx0];
                const uint32_t g1 = IQ3S_GRID[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi0 = grim_sdot4(a4_0[2 * l + 0], grid_l, sumi0);
                sumi0 = grim_sdot4(a4_0[2 * l + 1], grid_h, sumi0);
                if (r1_valid) {
                    sumi1 = grim_sdot4(a4_1[2 * l + 0], grid_l, sumi1);
                    sumi1 = grim_sdot4(a4_1[2 * l + 1], grid_h, sumi1);
                }
            }
            facc0[j] += db_col[j] * d_a0 * (float)sumi0;
            if (r1_valid) {
                facc1[j] += db_col[j] * d_a1 * (float)sumi1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid)
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}


// ----------------------------------------------------------------------------
// IQ3_XXS dot4 GEMV with LDS Codebook Preload (v2_lds)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3xxs_q81_gemv_v2_lds(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ uint32_t s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 32) {
        s_grid[i] = IQ3XXS_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const unsigned char* b0 = B_iq3xxs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t aux_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* ss = b_sb + 66;
                const uint32_t aux = ((const uint32_t*)ss)[sub];
                db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                aux_col[j] = aux;
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db_col[j] = 0.0f;
                aux_col[j] = 0u;
                q_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t aux = aux_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g0 = s_grid[q_sub[2 * l + 0]];
                const uint32_t g1 = s_grid[q_sub[2 * l + 1]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// ----------------------------------------------------------------------------
// IQ3_S dot4 GEMV with LDS Codebook Preload (v2_lds)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3s_q81_gemv_v2_lds(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3s,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ uint32_t s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 32) {
        s_grid[i] = IQ3S_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t signs_col[4];
        uint8_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = qh[sub];
                
                const unsigned char* signs = b_sb + 74;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
            } else {
                db_col[j] = 0.0f;
                q_col[j] = make_uint2(0u, 0u);
                qh_col[j] = 0;
                signs_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t signs32 = signs_col[j];
            const uint32_t qh = qh_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = s_grid[idx0];
                const uint32_t g1 = s_grid[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// IQ3_S x f32-activation GEMV: the v2_lds math with the activation read as raw
// f32 instead of Q8_1, so the separate grim_quantize_q8_1 launch disappears.
// The weight side (grid lookup, scales, signs) is identical to v2_lds.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3s_f32act_gemv(
    const float* __restrict__ A_f32,
    const unsigned char* __restrict__ B_iq3s,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ uint32_t s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 32) {
        s_grid[i] = IQ3S_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const float* a_row = A_f32 + (long long)row * K;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float a_sub[32];
        if (sb_valid) {
            const float* a_ptr = a_row + sb * 256 + sub * 32;
            #pragma unroll
            for (int e = 0; e < 32; e++) a_sub[e] = a_ptr[e];
        } else {
            #pragma unroll
            for (int e = 0; e < 32; e++) a_sub[e] = 0.0f;
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            float db = 0.0f;
            uint2 q = make_uint2(0u, 0u);
            uint8_t qh = 0, scb = 0;
            uint32_t signs32 = 0u;
            if (sb_valid) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                scb = (b_sb + 106)[sub / 2];
                const int sc_val = (sub & 1) ? (scb >> 4) : (scb & 0x0Fu);
                db = d * (1.0f + 2.0f * (float)sc_val);
                q = ((const uint2*)(b_sb + 2 + sub * 8))[0];
                qh = (b_sb + 66)[sub];
                signs32 = ((const uint32_t*)(b_sb + 74 + sub * 4))[0];
            }
            const uint8_t* q_sub = (const uint8_t*)&q;
            float dot = 0.0f;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = s_grid[idx0];
                const uint32_t g1 = s_grid[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int gl = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int gh = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int e = 0; e < 4; e++)
                    dot += a_sub[(2 * l) * 4 + e] * (float)(int)(signed char)((gl >> (8 * e)) & 0xFF);
                #pragma unroll
                for (int e = 0; e < 4; e++)
                    dot += a_sub[(2 * l + 1) * 4 + e] * (float)(int)(signed char)((gh >> (8 * e)) & 0xFF);
            }
            if (sb_valid) facc[j] += db * dot;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// ============================================================================
// IQ2_XXS, IQ2_XS, IQ2_S INT8 dot4 GEMV (RDNA3/4 Wave32)
// ============================================================================

// ----------------------------------------------------------------------------
// IQ2_XXS dot4 GEMV (66 bytes per 256 weights, 8 sub-blocks of 32 weights)
// ----------------------------------------------------------------------------
extern "C" __global__ void
__launch_bounds__(32, 4)
grim_dot4_iq2xxs_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 80;
    const unsigned char* b0 = B_iq2xxs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint4 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 80;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* qs = b_sb + 16;
                raw_col[j] = ((const uint4*)(qs + sub * 8))[0];
                const uint32_t aux32 = raw_col[j].y;
                db_col[j] = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
            } else {
                db_col[j] = 0.0f;
                raw_col[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint32_t aux8_u32 = raw_col[j].x;
            const uint32_t aux32    = raw_col[j].y;
            const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const unsigned long long gv = IQ2XXS_GRID[aux8[l]];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// IQ2_XXS Dual-Row Weight Reuse (M=2)
extern "C" __global__ void
__launch_bounds__(32, 4)
grim_dot4_iq2xxs_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 32) {
        s_grid[i] = IQ2XXS_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 80;
    const unsigned char* b0 = B_iq2xxs + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f;
        int a4_0[8] = {0}, a4_1[8] = {0};
        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        float db_col[4];
        uint4 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 80;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* qs = b_sb + 16;
                raw_col[j] = ((const uint4*)(qs + sub * 8))[0];
                const uint32_t aux32 = raw_col[j].y;
                db_col[j] = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
            } else {
                db_col[j] = 0.0f;
                raw_col[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint32_t aux8_u32 = raw_col[j].x;
            const uint32_t aux32    = raw_col[j].y;
            const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
            int sumi0 = 0, sumi1 = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const unsigned long long gv = s_grid[aux8[l]];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi0 = grim_sdot4(a4_0[2 * l + 0], grid_l, sumi0);
                sumi0 = grim_sdot4(a4_0[2 * l + 1], grid_h, sumi0);
                if (r1_valid) {
                    sumi1 = grim_sdot4(a4_1[2 * l + 0], grid_l, sumi1);
                    sumi1 = grim_sdot4(a4_1[2 * l + 1], grid_h, sumi1);
                }
            }
            facc0[j] += db_col[j] * d_a0 * (float)sumi0;
            if (r1_valid) {
                facc1[j] += db_col[j] * d_a1 * (float)sumi1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid)
                facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid)
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}



// ----------------------------------------------------------------------------
// IQ2_XS dot4 GEMV (74 bytes per 256 weights, 8 sub-blocks of 32 weights)
// ----------------------------------------------------------------------------
extern "C" __global__ void
__launch_bounds__(32, 4)
grim_dot4_iq2xs_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const unsigned char* b0 = B_iq2xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db0_col[4], db1_col[4];
        uint4 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 66;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                raw_col[j] = ((const uint4*)(qs + sub * 8))[0];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                raw_col[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint16_t* q16 = (const uint16_t*)&raw_col[j];
            int sumi_lo = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = IQ2XS_GRID[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_lo = grim_sdot4(a4[2 * l + 0], grid_l, sumi_lo);
                sumi_lo = grim_sdot4(a4[2 * l + 1], grid_h, sumi_lo);
            }
            int sumi_hi = 0;
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = IQ2XS_GRID[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_hi = grim_sdot4(a4[2 * l + 0], grid_l, sumi_hi);
                sumi_hi = grim_sdot4(a4[2 * l + 1], grid_h, sumi_hi);
            }
            facc[j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// IQ2_XS Dual-Row Weight Reuse (M=2)
extern "C" __global__ void
__launch_bounds__(128)
grim_dot4_iq2xs_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        s_grid[i] = IQ2XS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const unsigned char* b0 = B_iq2xs + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f;
        int a4_0[8] = {0}, a4_1[8] = {0};
        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        float db0_col[4], db1_col[4];
        uint4 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 66;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                raw_col[j] = ((const uint4*)(qs + sub * 8))[0];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                raw_col[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint16_t* q16 = (const uint16_t*)&raw_col[j];
            int sumi0_lo = 0, sumi1_lo = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = s_grid[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi0_lo = grim_sdot4(a4_0[2 * l + 0], grid_l, sumi0_lo);
                sumi0_lo = grim_sdot4(a4_0[2 * l + 1], grid_h, sumi0_lo);
                if (r1_valid) {
                    sumi1_lo = grim_sdot4(a4_1[2 * l + 0], grid_l, sumi1_lo);
                    sumi1_lo = grim_sdot4(a4_1[2 * l + 1], grid_h, sumi1_lo);
                }
            }
            int sumi0_hi = 0, sumi1_hi = 0;
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = s_grid[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi0_hi = grim_sdot4(a4_0[2 * l + 0], grid_l, sumi0_hi);
                sumi0_hi = grim_sdot4(a4_0[2 * l + 1], grid_h, sumi0_hi);
                if (r1_valid) {
                    sumi1_hi = grim_sdot4(a4_1[2 * l + 0], grid_l, sumi1_hi);
                    sumi1_hi = grim_sdot4(a4_1[2 * l + 1], grid_h, sumi1_hi);
                }
            }
            facc0[j] += (db0_col[j] * (float)sumi0_lo + db1_col[j] * (float)sumi0_hi) * d_a0;
            if (r1_valid) {
                facc1[j] += (db0_col[j] * (float)sumi1_lo + db1_col[j] * (float)sumi1_hi) * d_a1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid)
                facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid)
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}



// ----------------------------------------------------------------------------
// IQ2_S dot4 GEMV (82 bytes per 256 weights, 8 sub-blocks of 32 weights)
// ----------------------------------------------------------------------------
extern "C" __global__ void
__launch_bounds__(32, 4)
grim_dot4_iq2s_q81_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2s,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db0_col[4], db1_col[4];
        uint32_t qs_col[4];
        uint32_t signs_col[4];
        uint32_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 74;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                const unsigned char* signs = b_sb + 34;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = (uint32_t)qh[sub];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                qs_col[j] = 0u;
                signs_col[j] = 0u;
                qh_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi_lo = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = IQ2S_GRID[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_lo = grim_sdot4(a4[2 * l + 0], grid_l, sumi_lo);
                sumi_lo = grim_sdot4(a4[2 * l + 1], grid_h, sumi_lo);
            }
            int sumi_hi = 0;
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = IQ2S_GRID[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_hi = grim_sdot4(a4[2 * l + 0], grid_l, sumi_hi);
                sumi_hi = grim_sdot4(a4[2 * l + 1], grid_h, sumi_hi);
            }
            facc[j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq2s_q81_gemv_v2_lds(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2s,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[1024];
    const int lane = threadIdx.x;
    for (int i = lane; i < 1024; i += 32) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const unsigned char* a_row = A_q81 + (long long)row * (K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db0_col[4], db1_col[4];
        uint32_t qs_col[4];
        uint32_t signs_col[4];
        uint32_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 74;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                const unsigned char* signs = b_sb + 34;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = (uint32_t)qh[sub];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                qs_col[j] = 0u;
                signs_col[j] = 0u;
                qh_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi_lo = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_lo = grim_sdot4(a4[2 * l + 0], grid_l, sumi_lo);
                sumi_lo = grim_sdot4(a4[2 * l + 1], grid_h, sumi_lo);
            }
            int sumi_hi = 0;
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_hi = grim_sdot4(a4[2 * l + 0], grid_l, sumi_hi);
                sumi_hi = grim_sdot4(a4[2 * l + 1], grid_h, sumi_hi);
            }
            facc[j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// ----------------------------------------------------------------------------
// IQ2_S Dual-Row Weight Reuse dot4 GEMV (M=2)
// ----------------------------------------------------------------------------
extern "C" __global__ void
__launch_bounds__(128)
grim_dot4_iq2s_q81_gemv_rows_r2(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2s,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 128) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 2;
    if (row_base >= M || col_base >= N) return;

    const bool r1_valid = (row_base + 1 < M);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row0 = A_q81 + (long long)row_base * a_row_stride;
    const unsigned char* a_row1 = A_q81 + (long long)(r1_valid ? (row_base + 1) : row_base) * a_row_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a0 = 0.0f, d_a1 = 0.0f;
        int a4_0[8] = {0}, a4_1[8] = {0};
        if (sb_valid) {
            const unsigned char* a_blk0 = a_row0 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
            __builtin_memcpy(a4_0, a_blk0 + 4, 32);

            if (r1_valid) {
                const unsigned char* a_blk1 = a_row1 + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
                __builtin_memcpy(a4_1, a_blk1 + 4, 32);
            }
        }

        float db0_col[4], db1_col[4];
        uint32_t qs_col[4];
        uint32_t signs_col[4];
        uint32_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 74;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                const unsigned char* signs = b_sb + 34;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = (uint32_t)qh[sub];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                qs_col[j] = 0u;
                signs_col[j] = 0u;
                qh_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi0_lo = 0, sumi1_lo = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi0_lo = grim_sdot4(a4_0[2 * l + 0], grid_l, sumi0_lo);
                sumi0_lo = grim_sdot4(a4_0[2 * l + 1], grid_h, sumi0_lo);
                if (r1_valid) {
                    sumi1_lo = grim_sdot4(a4_1[2 * l + 0], grid_l, sumi1_lo);
                    sumi1_lo = grim_sdot4(a4_1[2 * l + 1], grid_h, sumi1_lo);
                }
            }
            int sumi0_hi = 0, sumi1_hi = 0;
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi0_hi = grim_sdot4(a4_0[2 * l + 0], grid_l, sumi0_hi);
                sumi0_hi = grim_sdot4(a4_0[2 * l + 1], grid_h, sumi0_hi);
                if (r1_valid) {
                    sumi1_hi = grim_sdot4(a4_1[2 * l + 0], grid_l, sumi1_hi);
                    sumi1_hi = grim_sdot4(a4_1[2 * l + 1], grid_h, sumi1_hi);
                }
            }
            facc0[j] += (db0_col[j] * (float)sumi0_lo + db1_col[j] * (float)sumi0_hi) * d_a0;
            if (r1_valid) {
                facc1[j] += (db0_col[j] * (float)sumi1_lo + db1_col[j] * (float)sumi1_hi) * d_a1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc0[j] += __shfl_xor(facc0[j], off);
            if (r1_valid) facc1[j] += __shfl_xor(facc1[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C[(long long)row_base * N + col_base + j] = facc0[j];
            if (r1_valid)
                C[(long long)(row_base + 1) * N + col_base + j] = facc1[j];
        }
    }
}

// ----------------------------------------------------------------------------
// IQ2_XXS Quad-Row Weight Reuse dot4 GEMV (M >= 3)
// One warp per 4 columns; each B block is read once and applied to 4 rows.
// 128 threads = 4 warps per block so the 256-entry codebook is staged in LDS
// once per block instead of once per warp.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2xxs_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_grid[i] = IQ2XXS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 4 <= M) ? 4 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 80;
    const unsigned char* b0 = B_iq2xxs + (long long)col_base * col_stride;

    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int a4[4][8];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            // Rows past the group are clamped to row 0: the work is discarded
            // at write-back, and the inner loop stays branch-free for every M.
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db_col[4];
        uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 80;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* qs = b_sb + 16;
                raw_col[j] = ((const uint2*)(qs + sub * 8))[0];
                const uint32_t aux32 = raw_col[j].y;
                db_col[j] = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
            } else {
                db_col[j] = 0.0f;
                raw_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint32_t aux8_u32 = raw_col[j].x;
            const uint32_t aux32    = raw_col[j].y;
            const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
            int sumi[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const unsigned long long gv = s_grid[aux8[l]];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    sumi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi[r]);
                    sumi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                facc[r][j] += db_col[j] * d_a[r] * (float)sumi[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2xxs_q81_gemv_rows_r5(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_grid[i] = IQ2XXS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 5;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 5 <= M) ? 5 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 80;
    const unsigned char* b0 = B_iq2xxs + (long long)col_base * col_stride;

    float facc[5][4];
    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[5][8];
        #pragma unroll
        for (int r = 0; r < 5; r++) {
            // Rows past the group are clamped to row 0: the work is discarded
            // at write-back, and the inner loop stays branch-free for every M.
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db_col[4];
        uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 80;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* qs = b_sb + 16;
                raw_col[j] = ((const uint2*)(qs + sub * 8))[0];
                const uint32_t aux32 = raw_col[j].y;
                db_col[j] = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
            } else {
                db_col[j] = 0.0f;
                raw_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint32_t aux8_u32 = raw_col[j].x;
            const uint32_t aux32    = raw_col[j].y;
            const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
            int sumi[5] = {0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const unsigned long long gv = s_grid[aux8[l]];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int r = 0; r < 5; r++) {
                    sumi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi[r]);
                    sumi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 5; r++) {
                facc[r][j] += db_col[j] * d_a[r] * (float)sumi[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}


extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2xxs_q81_gemv_rows_r8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xxs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_grid[i] = IQ2XXS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 8;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 8 <= M) ? 8 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 80;
    const unsigned char* b0 = B_iq2xxs + (long long)col_base * col_stride;

    float facc[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[8][8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            // Rows past the group are clamped to row 0: the work is discarded
            // at write-back, and the inner loop stays branch-free for every M.
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db_col[4];
        uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 80;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* qs = b_sb + 16;
                raw_col[j] = ((const uint2*)(qs + sub * 8))[0];
                const uint32_t aux32 = raw_col[j].y;
                db_col[j] = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
            } else {
                db_col[j] = 0.0f;
                raw_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint32_t aux8_u32 = raw_col[j].x;
            const uint32_t aux32    = raw_col[j].y;
            const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
            int sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const unsigned long long gv = s_grid[aux8[l]];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    sumi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi[r]);
                    sumi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                facc[r][j] += db_col[j] * d_a[r] * (float)sumi[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// IQ2_XS Quad-Row Weight Reuse dot4 GEMV (M >= 3)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2xs_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        s_grid[i] = IQ2XS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 4 <= M) ? 4 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const unsigned char* b0 = B_iq2xs + (long long)col_base * col_stride;

    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int a4[4][8];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db0_col[4], db1_col[4];
        uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 66;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                raw_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                raw_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint16_t* q16 = (const uint16_t*)&raw_col[j];
            int sumi_lo[4] = {0, 0, 0, 0};
            int sumi_hi[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = s_grid[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                if (l < 2) {
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_lo[r]);
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_lo[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_hi[r]);
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_hi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                facc[r][j] += (db0_col[j] * (float)sumi_lo[r] + db1_col[j] * (float)sumi_hi[r]) * d_a[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2xs_q81_gemv_rows_r5(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        s_grid[i] = IQ2XS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 5;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 5 <= M) ? 5 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const unsigned char* b0 = B_iq2xs + (long long)col_base * col_stride;

    float facc[5][4];
    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[5][8];
        #pragma unroll
        for (int r = 0; r < 5; r++) {
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db0_col[4], db1_col[4];
        uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 66;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                raw_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                raw_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint16_t* q16 = (const uint16_t*)&raw_col[j];
            int sumi_lo[5] = {0, 0, 0, 0, 0};
            int sumi_hi[5] = {0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = s_grid[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                if (l < 2) {
                    #pragma unroll
                    for (int r = 0; r < 5; r++) {
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_lo[r]);
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_lo[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 5; r++) {
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_hi[r]);
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_hi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 5; r++) {
                facc[r][j] += (db0_col[j] * (float)sumi_lo[r] + db1_col[j] * (float)sumi_hi[r]) * d_a[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2xs_q81_gemv_rows_r8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2xs,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        s_grid[i] = IQ2XS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 8;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 8 <= M) ? 8 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const unsigned char* b0 = B_iq2xs + (long long)col_base * col_stride;

    float facc[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[8][8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db0_col[4], db1_col[4];
        uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 66;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                raw_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                raw_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint16_t* q16 = (const uint16_t*)&raw_col[j];
            int sumi_lo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int sumi_hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = s_grid[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                if (l < 2) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_lo[r]);
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_lo[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_hi[r]);
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_hi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                facc[r][j] += (db0_col[j] * (float)sumi_lo[r] + db1_col[j] * (float)sumi_hi[r]) * d_a[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// IQ2_S Quad-Row Weight Reuse dot4 GEMV (M >= 3)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2s_q81_gemv_rows_r4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2s,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 128) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 4;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 4 <= M) ? 4 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int a4[4][8];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db0_col[4], db1_col[4];
        uint32_t qs_col[4];
        uint32_t signs_col[4];
        uint32_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 74;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                const unsigned char* signs = b_sb + 34;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = (uint32_t)qh[sub];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                qs_col[j] = 0u;
                signs_col[j] = 0u;
                qh_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi_lo[4] = {0, 0, 0, 0};
            int sumi_hi[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                if (l < 2) {
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_lo[r]);
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_lo[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_hi[r]);
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_hi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                facc[r][j] += (db0_col[j] * (float)sumi_lo[r] + db1_col[j] * (float)sumi_hi[r]) * d_a[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2s_q81_gemv_rows_r5(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2s,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 128) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 5;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 5 <= M) ? 5 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    float facc[5][4];
    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[5][8];
        #pragma unroll
        for (int r = 0; r < 5; r++) {
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db0_col[4], db1_col[4];
        uint32_t qs_col[4];
        uint32_t signs_col[4];
        uint32_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 74;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                const unsigned char* signs = b_sb + 34;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = (uint32_t)qh[sub];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                qs_col[j] = 0u;
                signs_col[j] = 0u;
                qh_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi_lo[5] = {0, 0, 0, 0, 0};
            int sumi_hi[5] = {0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                if (l < 2) {
                    #pragma unroll
                    for (int r = 0; r < 5; r++) {
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_lo[r]);
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_lo[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 5; r++) {
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_hi[r]);
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_hi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 5; r++) {
                facc[r][j] += (db0_col[j] * (float)sumi_lo[r] + db1_col[j] * (float)sumi_hi[r]) * d_a[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 5; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
grim_dot4_iq2s_q81_gemv_rows_r8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq2s,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ unsigned long long s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 128) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 8;
    if (row_base >= M || col_base >= N) return;

    const int active_rows = (row_base + 8 <= M) ? 8 : (M - row_base);
    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    float facc[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[8][8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int rr = (r < active_rows) ? r : 0;
            if (sb_valid) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + rr) * a_row_stride
                    + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db0_col[4], db1_col[4];
        uint32_t qs_col[4];
        uint32_t signs_col[4];
        uint32_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 74;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                const unsigned char* signs = b_sb + 34;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = (uint32_t)qh[sub];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                qs_col[j] = 0u;
                signs_col[j] = 0u;
                qh_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi_lo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int sumi_hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                if (l < 2) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_lo[r]);
                        sumi_lo[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_lo[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi_hi[r]);
                        sumi_hi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi_hi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                facc[r][j] += (db0_col[j] * (float)sumi_lo[r] + db1_col[j] * (float)sumi_hi[r]) * d_a[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        for (int r = 0; r < active_rows; r++) {
            for (int j = 0; j < active_cols; j++) {
                C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// Grouped Q8_0-weight MoE GEMV (MXFP8-repacked banks): same contract as
// grim_dot4_iq4nl_q81_moe_grouped but B blocks are GGML Q8_0
// ([f16 d][32 x i8], 34 bytes) and A is the shared q8_1 activation layout.
// All second-level scaling is already folded into the Q8_0 repack.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q80_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int n_blocks = K / GRIM_Q8_0_BLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * GRIM_Q8_0_BYTES;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8];
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[4];
        int b4[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q8_0_BYTES;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                #pragma unroll
                for (int p = 0; p < 8; p++) __builtin_memcpy(&b4[j][p], b_blk + 2 + p * 4, 4);
            } else {
                d_w[j] = 0.0f;
                #pragma unroll
                for (int p = 0; p < 8; p++) b4[j][p] = 0;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            int pos = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) pos = grim_sdot4(a4[p], b4[j][p], pos);
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// Grouped Q3_K-weight MoE GEMV (110 B / 256 weights, 128-bit vectorized loads).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q3k_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub   = lane & 7;
    const int s_id  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + s_id;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        unsigned short d_v[4], sc_lo_v[4], sc_hi_v[4];
        grim_u128_a2 q_own_v[4], h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                h_own_v[j] = *(const grim_u128_a2*)(b_sb + odd * 16);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 32 + half * 32 + odd * 16);
            } else {
                d_v[j] = 0u; sc_lo_v[j] = 0u; sc_hi_v[j] = 0u;
                h_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            const grim_u128_a2 q_own = q_own_v[j];
            const grim_u128_a2 h_own = h_own_v[j];
            grim_u128_a2 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const unsigned qw[8] = {
                odd ? q_part.x : q_own.x, odd ? q_part.y : q_own.y,
                odd ? q_part.z : q_own.z, odd ? q_part.w : q_own.w,
                odd ? q_own.x : q_part.x, odd ? q_own.y : q_part.y,
                odd ? q_own.z : q_part.z, odd ? q_own.w : q_part.w
            };
            const unsigned hw[8] = {
                odd ? h_part.x : h_own.x, odd ? h_part.y : h_own.y,
                odd ? h_part.z : h_own.z, odd ? h_part.w : h_own.w,
                odd ? h_own.x : h_part.x, odd ? h_own.y : h_part.y,
                odd ? h_own.z : h_part.z, odd ? h_own.w : h_part.w
            };

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// GhostRaven Q3_K-weight routed MoE GEMV (exact ABI drop-in for grim_dot4_q3k_q81_moe_grouped).
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_q3k_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub   = lane & 7;
    const int s_id  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + s_id;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        unsigned short d_v[4], sc_lo_v[4], sc_hi_v[4];
        grim_u128_a2 q_own_v[4], h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                h_own_v[j] = *(const grim_u128_a2*)(b_sb + odd * 16);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 32 + half * 32 + odd * 16);
            } else {
                d_v[j] = 0u; sc_lo_v[j] = 0u; sc_hi_v[j] = 0u;
                h_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            const grim_u128_a2 q_own = q_own_v[j];
            const grim_u128_a2 h_own = h_own_v[j];
            grim_u128_a2 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const unsigned qw[8] = {
                odd ? q_part.x : q_own.x, odd ? q_part.y : q_own.y,
                odd ? q_part.z : q_own.z, odd ? q_part.w : q_own.w,
                odd ? q_own.x : q_part.x, odd ? q_own.y : q_part.y,
                odd ? q_own.z : q_part.z, odd ? q_own.w : q_part.w
            };
            const unsigned hw[8] = {
                odd ? h_part.x : h_own.x, odd ? h_part.y : h_own.y,
                odd ? h_part.z : h_own.z, odd ? h_part.w : h_own.w,
                odd ? h_own.x : h_part.x, odd ? h_own.y : h_part.y,
                odd ? h_own.z : h_part.z, odd ? h_own.w : h_part.w
            };

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// Grouped Q4_K-weight MoE GEMV (144 B / 256 weights).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q4k_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int s_id = lane >> 3;
    const int g    = sub >> 1;
    const int hi   = sub & 1;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * GRIM_Q4K_BYTES;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + s_id;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f, s_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            s_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (!sb_valid || j >= active_cols) continue;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * GRIM_Q4K_BYTES;
            const float d    = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
            const float dmin = fp16_to_float_device(((const unsigned short*)b_sb)[1]);
            const unsigned char* sc = b_sb + 4;
            unsigned char sc_val, m_val;
            if (sub < 4) {
                sc_val = sc[sub] & 63;
                m_val  = sc[sub + 4] & 63;
            } else {
                sc_val = (sc[sub + 4] & 0x0F) | ((sc[sub - 4] >> 6) << 4);
                m_val  = (sc[sub + 4] >> 4)   | ((sc[sub]     >> 6) << 4);
            }
            const unsigned char* qs = b_sb + 16 + g * 32;
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                unsigned qpack;
                __builtin_memcpy(&qpack, qs + w * 4, 4);
                const int q4 = (int)((hi ? (qpack >> 4) : qpack) & 0x0F0F0F0Fu);
                pos = grim_sdot4(a4[w], q4, pos);
            }
            facc[j] += d * (float)sc_val * d_a * (float)pos - dmin * (float)m_val * s_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// Grouped Q5_K-weight MoE GEMV (176 B / 256 weights).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q5k_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int s_id = lane >> 3;
    const int g    = sub >> 1;
    const int hi   = sub & 1;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 176;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + s_id;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f, s_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            s_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (!sb_valid || j >= active_cols) continue;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 176;
            const float d    = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
            const float dmin = fp16_to_float_device(((const unsigned short*)b_sb)[1]);
            const unsigned char* sc = b_sb + 4;
            unsigned char sc_val, m_val;
            if (sub < 4) {
                sc_val = sc[sub] & 63;
                m_val  = sc[sub + 4] & 63;
            } else {
                sc_val = (sc[sub + 4] & 0x0F) | ((sc[sub - 4] >> 6) << 4);
                m_val  = (sc[sub + 4] >> 4)   | ((sc[sub]     >> 6) << 4);
            }
            const unsigned char* qh = b_sb + 16;
            const unsigned char* qs = b_sb + 48 + g * 32;
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                unsigned qpack, hpack;
                __builtin_memcpy(&qpack, qs + w * 4, 4);
                __builtin_memcpy(&hpack, qh + w * 4, 4);
                const unsigned lo4 = (hi ? (qpack >> 4) : qpack) & 0x0F0F0F0Fu;
                const unsigned hb  = ((hpack >> sub) & 0x01010101u) << 4;
                const int q5 = (int)(lo4 | hb);
                pos = grim_sdot4(a4[w], q5, pos);
            }
            facc[j] += d * (float)sc_val * d_a * (float)pos - dmin * (float)m_val * s_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// Grouped Q6_K-weight MoE GEMV (210 B / 256 weights).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q6k_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub   = lane & 7;
    const int s_id  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int q_hi  = (j4 >> 1);
    const int q_off = (j4 & 1) * 32;
    const int h_sh  = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 210;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + s_id;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (!sb_valid || j >= active_cols) continue;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 210;
            const float d = fp16_to_float_device(((const unsigned short*)b_sb)[104]);
            const signed char sc0 = (signed char)b_sb[192 + is0];
            const signed char sc1 = (signed char)b_sb[192 + is0 + 1];
            const unsigned char* ql = b_sb + half * 64 + q_off;
            const unsigned char* qh = b_sb + 128 + half * 32;
            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                unsigned lp, hp;
                __builtin_memcpy(&lp, ql + w * 4, 4);
                __builtin_memcpy(&hp, qh + w * 4, 4);
                const unsigned lo4 = (q_hi ? (lp >> 4) : lp) & 0x0F0F0F0Fu;
                const unsigned hi2 = ((hp >> h_sh) & 0x03030303u) << 4;
                const int q6 = (int)((lo4 | hi2) - 0x20202020u);
                if (w < 4) pos0 = grim_sdot4(a4[w], q6, pos0);
                else       pos1 = grim_sdot4(a4[w], q6, pos1);
            }
            facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// 2-row specialization of grim_dot4_q4k_q81_gemv_4row_u4_multi for the MTP
// verify geometry: the same single weight read per super-block, but two
// accumulators instead of eight (register pressure, not a different
// algorithm). The per-row arithmetic and the shfl reduction order are the
// multi kernel's, so each row is bitwise equal to a standalone m=1 call.
extern "C" __global__ void __launch_bounds__(128) grim_dot4_q4k_q81_gemv_2row_u4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q4k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N) return;

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_q4k + (long long)col * n_sb * 144;

    const int sb_g   = lane >> 3;
    const int sb_idx = lane & 7;
    const int ch     = sb_idx >> 1;
    const int hi     = sb_idx & 1;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 144;
        const float d_b    = fp16_to_float_device(*(const unsigned short*)(b_sb + 0));
        const float dmin_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 2));
        const unsigned char* sc_ptr = b_sb + 4;
        const unsigned char* qs_ptr = b_sb + 16;

        int sc_i, m_i;
        if (sb_idx < 4) {
            sc_i = sc_ptr[sb_idx] & 63;
            m_i  = sc_ptr[sb_idx + 4] & 63;
        } else {
            sc_i = (sc_ptr[sb_idx + 4] & 0x0F) | ((sc_ptr[sb_idx - 4] >> 6) << 4);
            m_i  = (sc_ptr[sb_idx + 4] >> 4)   | ((sc_ptr[sb_idx]     >> 6) << 4);
        }
        const float d_sc   = d_b * (float)sc_i;
        const float dmin_m = dmin_b * (float)m_i;

        const unsigned char* b_qs = qs_ptr + ch * 32;
        const uint4 w_lo = *(const uint4*)(b_qs);
        const uint4 w_hi = *(const uint4*)(b_qs + 16);
        int q[8];
        if (hi == 0) {
            q[0] = (int)(w_lo.x & 0x0F0F0F0Fu); q[1] = (int)(w_lo.y & 0x0F0F0F0Fu);
            q[2] = (int)(w_lo.z & 0x0F0F0F0Fu); q[3] = (int)(w_lo.w & 0x0F0F0F0Fu);
            q[4] = (int)(w_hi.x & 0x0F0F0F0Fu); q[5] = (int)(w_hi.y & 0x0F0F0F0Fu);
            q[6] = (int)(w_hi.z & 0x0F0F0F0Fu); q[7] = (int)(w_hi.w & 0x0F0F0F0Fu);
        } else {
            q[0] = (int)((w_lo.x >> 4) & 0x0F0F0F0Fu); q[1] = (int)((w_lo.y >> 4) & 0x0F0F0F0Fu);
            q[2] = (int)((w_lo.z >> 4) & 0x0F0F0F0Fu); q[3] = (int)((w_lo.w >> 4) & 0x0F0F0F0Fu);
            q[4] = (int)((w_hi.x >> 4) & 0x0F0F0F0Fu); q[5] = (int)((w_hi.y >> 4) & 0x0F0F0F0Fu);
            q[6] = (int)((w_hi.z >> 4) & 0x0F0F0F0Fu); q[7] = (int)((w_hi.w >> 4) & 0x0F0F0F0Fu);
        }

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        {
            const unsigned char* a_blk = A_q81 + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot = 0;
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q[0], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q[1], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q[2], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q[3], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q[4], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q[5], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q[6], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q[7], dot, false);
            sum0 += d_a * d_sc * (float)dot - s_a * dmin_m;
        }
        {
            const unsigned char* a_blk = A_q81 + a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const float s_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 2));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot = 0;
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q[0], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q[1], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q[2], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q[3], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q[4], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q[5], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q[6], dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q[7], dot, false);
            sum1 += d_a * d_sc * (float)dot - s_a * dmin_m;
        }
    }
    {
        float s = sum0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[col] = s;
    }
    {
        float s = sum1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[(long long)N + col] = s;
    }
}

// ---- Head emission chain (Path A of docs/mtp_head_kernel_paths_2026-12-10.md) ----
// Shared-read Q6_K head with a fused per-(row, CTA) candidate. Same per-row
// arithmetic as grim_dot4_q6k_q81_gemv_4row_u4_multi - each row keeps its own
// accumulator and reduction - and additionally the CTA's best (value, token)
// per row goes to CAND[r * n_blocks + blockIdx.x]. grim_head_argmax_merge
// reduces those, so a greedy verify can get token ids without a
// vocabulary-wide D2H. Ties keep the LOWER token id.
extern "C" __global__ void __launch_bounds__(128) grim_q6k_head_shared_argmax(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    float2* __restrict__ CAND,
    int M, int N, int K, int n_blocks)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    // Inactive waves (N not a multiple of 4) duplicate the last column so the
    // CTA max staging below is always defined; they never write C.
    const int ccol   = (col < N) ? col : (N - 1);

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_q6k + (long long)ccol * n_sb * 210;

    const int sb_g     = lane >> 3;
    const int sb_idx   = lane & 7;
    const int half     = sb_idx >> 2;
    const int quad     = sb_idx & 3;
    const int ql_off   = half * 64 + ((quad & 1) ? 32 : 0);
    const int hi_nib   = (quad >= 2) ? 1 : 0;
    const int qh_shift = quad * 2;
    const int sc_base  = half * 8 + quad * 2;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 210;
        const unsigned char* ql_p = b_sb + ql_off;
        const unsigned char* qh_p = b_sb + 128 + half * 32;
        const signed char*   sc_p = (const signed char*)(b_sb + 192);
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
        const float sc0 = (float)sc_p[sc_base];
        const float sc1 = (float)sc_p[sc_base + 1];

        int q0[4], q1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* p0 = ql_p + i * 4;
            const unsigned char* p1 = ql_p + 16 + i * 4;
            const unsigned char* h0 = qh_p + i * 4;
            const unsigned char* h1 = qh_p + 16 + i * 4;
            unsigned int ql0 = (unsigned int)p0[0] | ((unsigned int)p0[1] << 8) | ((unsigned int)p0[2] << 16) | ((unsigned int)p0[3] << 24);
            unsigned int ql1 = (unsigned int)p1[0] | ((unsigned int)p1[1] << 8) | ((unsigned int)p1[2] << 16) | ((unsigned int)p1[3] << 24);
            unsigned int qh0 = (unsigned int)h0[0] | ((unsigned int)h0[1] << 8) | ((unsigned int)h0[2] << 16) | ((unsigned int)h0[3] << 24);
            unsigned int qh1 = (unsigned int)h1[0] | ((unsigned int)h1[1] << 8) | ((unsigned int)h1[2] << 16) | ((unsigned int)h1[3] << 24);
            unsigned int u6_0 = (hi_nib ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu)) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
            unsigned int u6_1 = (hi_nib ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu)) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
            q0[i] = (int)(((u6_0 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            q1[i] = (int)(((u6_1 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        for (int r = 0; r < M; ++r) {
            const unsigned char* a_blk = A_q81 + (long long)r * a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot0 = 0;
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q0[0], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q0[1], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q0[2], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q0[3], dot0, false);
            int dot1 = 0;
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q1[0], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q1[1], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q1[2], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q1[3], dot1, false);
            sum[r] += d_a * d_b * (sc0 * (float)dot0 + sc1 * (float)dot1);
        }
    }
    __shared__ float s_val[8][4];
    __shared__ int   s_tok[8][4];
    for (int r = 0; r < M; ++r) {
        float s = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) {
            if (col < N) C[(long long)r * N + col] = s;
            s_val[r][wave] = s;
            s_tok[r][wave] = ccol;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int r = 0; r < M; ++r) {
            float bv = s_val[r][0];
            int bt = s_tok[r][0];
            for (int w = 1; w < 4; ++w) {
                float v = s_val[r][w];
                int t = s_tok[r][w];
                if (v > bv || (v == bv && t < bt)) { bv = v; bt = t; }
            }
            CAND[(long long)r * n_blocks + blockIdx.x] = make_float2(bv, (float)bt);
        }
    }
}

// Reduce the per-CTA candidates of grim_q6k_head_shared_argmax to one
// (value, token) per row. One block per row, 256 threads. Ties keep the LOWER
// token id, matching the host argmax.
extern "C" __global__ void __launch_bounds__(256) grim_head_argmax_merge(
    const float2* __restrict__ CAND,
    float* __restrict__ BEST_VAL,
    unsigned int* __restrict__ BEST_TOK,
    int n_blocks)
{
    const int r = blockIdx.x;
    const float2* row = CAND + (long long)r * n_blocks;
    float best = -1e30f;
    unsigned int bt = 0xFFFFFFFFu;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        float2 c = row[i];
        unsigned int t = (unsigned int)c.y;
        if (c.x > best || (c.x == best && t < bt)) { best = c.x; bt = t; }
    }
    int lane = threadIdx.x & 31;
    int w = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best, off);
        unsigned int ot = __shfl_xor(bt, off);
        if (ov > best || (ov == best && ot < bt)) { best = ov; bt = ot; }
    }
    __shared__ float sv[8];
    __shared__ unsigned int st[8];
    if (lane == 0) { sv[w] = best; st[w] = bt; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0];
        unsigned int t = st[0];
        for (int i = 1; i < 8; ++i) {
            if (sv[i] > b || (sv[i] == b && st[i] < t)) { b = sv[i]; t = st[i]; }
        }
        BEST_VAL[r] = b;
        BEST_TOK[r] = t;
    }
}


// Q6_K head PROXY pass (Path B/D stage 1): scores every (row, column) from the
// 2-bit high plane only - qh, the sub-block scales and the super-block scale -
// so it reads 82 of the 210 bytes per super-block. The weight estimate uses
// the expectation of the 4-bit low plane (8): w_hat = 16*h2 + 8 - 32. Same
// per-row expression and reduction as the exact kernel, so a proxy row is a
// lower-fidelity version of the same quantity. Never used for emitted logits:
// a shortlist from here is reranked exactly by grim_q6k_rerank_candidates.
extern "C" __global__ void __launch_bounds__(128) grim_q6k_head_proxy(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N) return;

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_q6k + (long long)col * n_sb * 210;

    const int sb_g     = lane >> 3;
    const int sb_idx   = lane & 7;
    const int half     = sb_idx >> 2;
    const int quad     = sb_idx & 3;
    const int hi_nib   = (quad >= 2) ? 1 : 0;
    const int qh_shift = quad * 2;
    const int sc_base  = half * 8 + quad * 2;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 210;
        const unsigned char* qh_p = b_sb + 128 + half * 32;
        const signed char*   sc_p = (const signed char*)(b_sb + 192);
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
        const float sc0 = (float)sc_p[sc_base];
        const float sc1 = (float)sc_p[sc_base + 1];

        int q0[4], q1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* h0 = qh_p + i * 4;
            const unsigned char* h1 = qh_p + 16 + i * 4;
            unsigned int qh0 = (unsigned int)h0[0] | ((unsigned int)h0[1] << 8) | ((unsigned int)h0[2] << 16) | ((unsigned int)h0[3] << 24);
            unsigned int qh1 = (unsigned int)h1[0] | ((unsigned int)h1[1] << 8) | ((unsigned int)h1[2] << 16) | ((unsigned int)h1[3] << 24);
            unsigned int u6_0 = (((qh0 >> qh_shift) & 0x03030303u) << 4) | 0x08080808u;
            unsigned int u6_1 = (((qh1 >> qh_shift) & 0x03030303u) << 4) | 0x08080808u;
            q0[i] = (int)(((u6_0 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            q1[i] = (int)(((u6_1 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        for (int r = 0; r < M; ++r) {
            const unsigned char* a_blk = A_q81 + (long long)r * a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            int dot0 = 0;
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, q0[0], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, q0[1], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, q0[2], dot0, false);
            dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, q0[3], dot0, false);
            int dot1 = 0;
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, q1[0], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, q1[1], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, q1[2], dot1, false);
            dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, q1[3], dot1, false);
            sum[r] += d_a * d_b * (sc0 * (float)dot0 + sc1 * (float)dot1);
        }
        (void)hi_nib;
    }
    for (int r = 0; r < M; ++r) {
        float s = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0) C[(long long)r * N + col] = s;
    }
}

// Q6_K head MONOTONE-BOUND pass (bakeoff T2, 2026-12-14). Reads only the 2-bit
// high plane (82 of 210 bytes per super-block, the same bytes as the proxy) and
// emits a GUARANTEED interval per (row, column) instead of a point estimate:
//   w = sc*d_b*(16*qh2 + ql4 - 32), ql4 in [0,15]
//   dot_h = sum (16*qh2 - 32)*a, sum_pos_a = sum max(a,0), sum_neg_a = sum min(a,0)
//   block term interval = [sc*dot_h + 15*min(sc*sum_neg, sc*sum_pos),
//                          sc*dot_h + 15*max(sc*sum_neg, sc*sum_pos)]
// The exact dot lies inside [lower, upper] for every token, so a shortlist of
// all tokens with upper >= (k-th best lower) has ZERO false negatives.
// C is [M][N][2] as (lower, upper).
extern "C" __global__ void __launch_bounds__(128) grim_q6k_head_bounds(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    float* __restrict__ C,
    int M, int N, int K, int mut)
{
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int col    = blockIdx.x * 4 + wave;
    if (col >= N || M > 8) return;
    // Mutation control (bakeoff gate only): mut=1 drops the lower bound's
    // min term, mut=2 shrinks the upper bound's coefficient. Both must break
    // the lower <= exact <= upper invariant.
    const float q15 = (mut == 2) ? 14.0f : 15.0f;
    const float mul_lo = (mut == 1) ? 0.0f : 1.0f;

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* b_col = B_q6k + (long long)col * n_sb * 210;

    const int sb_g     = lane >> 3;
    const int sb_idx   = lane & 7;
    const int half     = sb_idx >> 2;
    const int quad     = sb_idx & 3;
    const int qh_shift = quad * 2;
    const int sc_base  = half * 8 + quad * 2;

    float lo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 210;
        const unsigned char* qh_p = b_sb + 128 + half * 32;
        const signed char*   sc_p = (const signed char*)(b_sb + 192);
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
        const float sc0 = (float)sc_p[sc_base];
        const float sc1 = (float)sc_p[sc_base + 1];

        int q0[4], q1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* h0 = qh_p + i * 4;
            const unsigned char* h1 = qh_p + 16 + i * 4;
            unsigned int qh0 = (unsigned int)h0[0] | ((unsigned int)h0[1] << 8) | ((unsigned int)h0[2] << 16) | ((unsigned int)h0[3] << 24);
            unsigned int qh1 = (unsigned int)h1[0] | ((unsigned int)h1[1] << 8) | ((unsigned int)h1[2] << 16) | ((unsigned int)h1[3] << 24);
            unsigned int u0 = ((qh0 >> qh_shift) & 0x03030303u) << 4;
            unsigned int u1 = ((qh1 >> qh_shift) & 0x03030303u) << 4;
            q0[i] = (int)(((u0 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            q1[i] = (int)(((u1 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }

        const long long blk_off = (long long)(sb * 8 + sb_idx) * 36;
        for (int r = 0; r < M; ++r) {
            const unsigned char* a_blk = A_q81 + (long long)r * a_stride + blk_off;
            const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
            const uint4 a_lo = *(const uint4*)(a_blk + 4);
            const uint4 a_hi = *(const uint4*)(a_blk + 20);
            const int aw[8] = {(int)a_lo.x, (int)a_lo.y, (int)a_lo.z, (int)a_lo.w,
                               (int)a_hi.x, (int)a_hi.y, (int)a_hi.z, (int)a_hi.w};
            // The ql4 range applies per dot half: dot0 covers aw[0..4],
            // dot1 covers aw[4..8], so each half needs its own sum.
            int sum_pos0 = 0, sum_neg0 = 0, sum_pos1 = 0, sum_neg1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const signed char ab = (signed char)((aw[w] >> (8 * t)) & 0xFF);
                    if (w < 4) { if (ab > 0) sum_pos0 += (int)ab; else sum_neg0 += (int)ab; }
                    else       { if (ab > 0) sum_pos1 += (int)ab; else sum_neg1 += (int)ab; }
                }
            }
            int dot0 = 0, dot1 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot0 = __builtin_amdgcn_sudot4(true, aw[i], true, q0[i], dot0, false);
                dot1 = __builtin_amdgcn_sudot4(true, aw[i + 4], true, q1[i], dot1, false);
            }
            const float fbase = d_a * d_b;
            const float c0 = sc0 * (float)dot0;
            const float c1 = sc1 * (float)dot1;
            const float l0 = mul_lo * q15 * fminf(sc0 * (float)sum_neg0, sc0 * (float)sum_pos0);
            const float h0 = q15 * fmaxf(sc0 * (float)sum_neg0, sc0 * (float)sum_pos0);
            const float l1 = mul_lo * q15 * fminf(sc1 * (float)sum_neg1, sc1 * (float)sum_pos1);
            const float h1 = q15 * fmaxf(sc1 * (float)sum_neg1, sc1 * (float)sum_pos1);
            lo[r] += fbase * (c0 + c1 + l0 + l1);
            hi[r] += fbase * (c0 + c1 + h0 + h1);
        }
    }
    for (int r = 0; r < M; ++r) {
        float a = lo[r];
        float b = hi[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_xor(a, off);
            b += __shfl_xor(b, off);
        }
        if (lane == 0) {
            C[((long long)r * N + col) * 2] = a;
            C[((long long)r * N + col) * 2 + 1] = b;
        }
    }
}

// Exact rescoring of a candidate list (Path B/D stage 2). One warp per
// (row, candidate): the lane mapping, the super-block split and the per-row
// expression are exactly the m=1 kernel's, so a reranked value is BITWISE the
// m=1 GEMV's value for that (row, token) - no bound or proxy math survives.
extern "C" __global__ void __launch_bounds__(32) grim_q6k_rerank_candidates(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q6k,
    const unsigned int* __restrict__ CAND_TOK,
    float* __restrict__ CAND_VAL,
    int M, int N, int K, int n_cand)
{
    const int idx  = blockIdx.x;          // one warp per (row, candidate)
    const int lane = threadIdx.x & 31;
    const int r    = idx / n_cand;
    const int c    = idx % n_cand;
    if (r >= M) return;
    const unsigned int tok = CAND_TOK[(long long)r * n_cand + c];
    if (tok >= (unsigned int)N) { CAND_VAL[(long long)r * n_cand + c] = -1e30f; return; }

    const int n_sb   = K / 256;
    const long long a_stride = (long long)(K / 32) * 36;
    const unsigned char* a_row = A_q81 + (long long)r * a_stride;
    const unsigned char* b_col = B_q6k + (long long)tok * n_sb * 210;

    const int sb_g     = lane >> 3;
    const int sb_idx   = lane & 7;
    const int half     = sb_idx >> 2;
    const int quad     = sb_idx & 3;
    const int ql_off   = half * 64 + ((quad & 1) ? 32 : 0);
    const int hi_nib   = (quad >= 2) ? 1 : 0;
    const int qh_shift = quad * 2;
    const int sc_base  = half * 8 + quad * 2;

    float sum = 0.0f;
    for (int sb = sb_g; sb < n_sb; sb += 4) {
        const unsigned char* b_sb = b_col + (long long)sb * 210;
        const unsigned char* ql_p = b_sb + ql_off;
        const unsigned char* qh_p = b_sb + 128 + half * 32;
        const signed char*   sc_p = (const signed char*)(b_sb + 192);
        const float d_b = fp16_to_float_device(*(const unsigned short*)(b_sb + 208));
        const unsigned char* a_blk = a_row + (long long)(sb * 8 + sb_idx) * 36;
        const float d_a = fp16_to_float_device(*(const unsigned short*)(a_blk + 0));
        const uint4 a_lo = *(const uint4*)(a_blk + 4);
        const uint4 a_hi = *(const uint4*)(a_blk + 20);
        int w0[4], w1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* p0 = ql_p + i * 4;
            const unsigned char* p1 = ql_p + 16 + i * 4;
            const unsigned char* h0 = qh_p + i * 4;
            const unsigned char* h1 = qh_p + 16 + i * 4;
            unsigned int ql0 = (unsigned int)p0[0] | ((unsigned int)p0[1] << 8) | ((unsigned int)p0[2] << 16) | ((unsigned int)p0[3] << 24);
            unsigned int ql1 = (unsigned int)p1[0] | ((unsigned int)p1[1] << 8) | ((unsigned int)p1[2] << 16) | ((unsigned int)p1[3] << 24);
            unsigned int qh0 = (unsigned int)h0[0] | ((unsigned int)h0[1] << 8) | ((unsigned int)h0[2] << 16) | ((unsigned int)h0[3] << 24);
            unsigned int qh1 = (unsigned int)h1[0] | ((unsigned int)h1[1] << 8) | ((unsigned int)h1[2] << 16) | ((unsigned int)h1[3] << 24);
            unsigned int u6_0 = (hi_nib ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu)) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
            unsigned int u6_1 = (hi_nib ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu)) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
            w0[i] = (int)(((u6_0 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w1[i] = (int)(((u6_1 ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        int dot0 = 0, dot1 = 0;
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.x, true, w0[0], dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.y, true, w0[1], dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.z, true, w0[2], dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)a_lo.w, true, w0[3], dot0, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.x, true, w1[0], dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.y, true, w1[1], dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.z, true, w1[2], dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)a_hi.w, true, w1[3], dot1, false);
        sum += d_a * d_b * ((float)sc_p[sc_base] * (float)dot0 + (float)sc_p[sc_base + 1] * (float)dot1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
    if (lane == 0) CAND_VAL[(long long)r * n_cand + c] = sum;
}


// Appended from the MTP branch (absent on main):
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3s_q81_gemv_rows_r8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_iq3s,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 16 + wave * 4;
    const int row_base = blockIdx.y * 8;
    if (row_base >= M || col_base >= N) return;

    const int sub  = lane & 7;
    const int slot = lane >> 3;
    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    float facc[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int a4[8][8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            if (sb_valid && (row_base + r < M)) {
                const unsigned char* a_blk = A_q81 + (long long)(row_base + r) * a_row_stride + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                d_a[r] = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4[r], a_blk + 4, 32);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; w++) a4[r][w] = 0;
            }
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t signs_col[4];
        uint8_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = qh[sub];
                const unsigned char* signs = b_sb + 74;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
            } else {
                db_col[j] = 0.0f;
                q_col[j] = make_uint2(0u, 0u);
                qh_col[j] = 0;
                signs_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t signs32 = signs_col[j];
            const uint32_t qh = qh_col[j];
            int sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = IQ3S_GRID[idx0];
                const uint32_t g1 = IQ3S_GRID[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    if (row_base + r < M) {
                        sumi[r] = grim_sdot4(a4[r][2 * l + 0], grid_l, sumi[r]);
                        sumi[r] = grim_sdot4(a4[r][2 * l + 1], grid_h, sumi[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                if (row_base + r < M) {
                    facc[r][j] += db_col[j] * d_a[r] * (float)sumi[r];
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                facc[r][j] += __shfl_xor(facc[r][j], off);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            if (row_base + r < M) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j < active_cols) {
                        C[(long long)(row_base + r) * N + col_base + j] = facc[r][j];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3s_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int top_k, int N, int K, int shared_a)
{
    __shared__ uint32_t s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 32) {
        s_grid[i] = IQ3S_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= top_k || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_iq3s = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t signs_col[4];
        uint8_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = qh[sub];
                const unsigned char* signs = b_sb + 74;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
            } else {
                db_col[j] = 0.0f;
                q_col[j] = make_uint2(0u, 0u);
                qh_col[j] = 0;
                signs_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t signs32 = signs_col[j];
            const uint32_t qh = qh_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = s_grid[idx0];
                const uint32_t g1 = s_grid[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Contiguous-bank ABI matching `grim_dot4_iq4nl_q81_moe_grouped`
// (`__launch_bounds__(128)`, 4 waves/block, 16 output cols/block).
extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3s_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    __shared__ uint32_t s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        s_grid[i] = IQ3S_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int sb_slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + sb_slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t signs_col[4];
        uint8_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = qh[sub];
                const unsigned char* signs = b_sb + 74;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
            } else {
                db_col[j] = 0.0f;
                q_col[j] = make_uint2(0u, 0u);
                qh_col[j] = 0;
                signs_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t signs32 = signs_col[j];
            const uint32_t qh = qh_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = s_grid[idx0];
                const uint32_t g1 = s_grid[idx1];
                const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

// ─── IQ4_XS grouped MoE decode GEMV ─────────────────────────────────────────
// Same ABI, lane walk and pair-major C as grim_dot4_iq3s_q81_moe_grouped:
// one 32-lane wave per (pair, 4-column) tile, expert selected through
// B_ptrs[router_experts[row]], sb walked 4 at a time (slot = lane >> 3),
// sub = lane & 7. The decode body is grim_dot4_iq4xs_q81_gemv_sub_v8's:
//   - sub is the 32-weight group inside a 256-weight super-block; its scales
//     are ls = (scales_l nibble) | ((scales_h >> 2*sub) & 3) << 4, dl = d*(ls-32);
//   - its 16 qs bytes are two uint2 loads, dotted as 8 words through the
//     word-wide kvalues codebook (grim_kv4_iq4xs_valu_fast - v_perm_b32, so
//     NO LDS codebook table is needed);
//   - B loads are issued before the A block (v8 ordering), so the DRAM
//     requests are in flight while the fp16 A scale converts.
// K % 256 == 0 is required (n_sb = K/256); the Rust registration refuses
// other K.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq4xs_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int top_k, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= top_k || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_iq4xs = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 136;
    const unsigned char* b0 = B_iq4xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);

        // (1) B first: 4 columns x (8 B header + 16 B quants), the long-latency loads.
        uint2 hdr_col[4];
        uint2 qv0_col[4];
        uint2 qv1_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 136;
                hdr_col[j] = ((const uint2*)b_sb)[0];
                const uint2* qs2 = (const uint2*)(b_sb + 8 + sub * 16);
                qv0_col[j] = qs2[0];
                qv1_col[j] = qs2[1];
            } else {
                hdr_col[j] = make_uint2(0u, 0u);
                qv0_col[j] = make_uint2(0u, 0u);
                qv1_col[j] = make_uint2(0u, 0u);
            }
        }

        // (2) Then the A scale + activation bytes for this sub's group.
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            const unsigned short a_scale = ((const unsigned short*)a_blk)[0];
            __builtin_memcpy(a4, a_blk + 4, 32);
            d_a = fp16_to_float_device(a_scale);
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned hdr = hdr_col[j].x;
            const unsigned sc_l4 = hdr_col[j].y;
            const float d = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
            const unsigned scales_h = hdr >> 16;
            const int ls = (int)((sc_l4 >> (4 * sub)) & 0x0Fu)
                         | (((int)((scales_h >> (2 * sub)) & 3u)) << 4);
            const float dl = d * (float)(ls - 32);

            const unsigned qw[4] = {qv0_col[j].x, qv0_col[j].y, qv1_col[j].x, qv1_col[j].y};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),       pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += dl * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

// Fused gate + up grouped MoE decode GEMV for IQ3_S: shares s_grid[512] LDS load
// and x_q81 register load across both gate and up projections.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3s_q81_moe_gate_up(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_gate_ptrs,
    const unsigned long long* __restrict__ B_up_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C_gate,
    float* __restrict__ C_up,
    int top_k, int N, int K)
{
    __shared__ uint32_t s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 32) {
        s_grid[i] = IQ3S_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int tok_row = blockIdx.z;
    const int k_slot = blockIdx.y;
    if (k_slot >= top_k || col_base >= N) return;
    const int row = tok_row * top_k + k_slot;

    const int exp = (int)router_experts[row];
    const unsigned char* Bg = (const unsigned char*)B_gate_ptrs[exp];
    const unsigned char* Bu = (const unsigned char*)B_up_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (long long)tok_row * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* bg0 = Bg + (long long)col_base * col_stride;
    const unsigned char* bu0 = Bu + (long long)col_base * col_stride;

    float facc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        #pragma unroll
        for (int which = 0; which < 2; which++) {
            const unsigned char* b0 = (which == 0) ? bg0 : bu0;
            float* facc = (which == 0) ? facc_g : facc_u;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (!sb_valid || j >= active_cols) continue;
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 106;
                const uint8_t sc = scales[sub / 2];
                const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                const float db = d * (1.0f + 2.0f * (float)sc_val);
                const uint2 qv = ((const uint2*)(b_sb + 2 + sub * 8))[0];
                const uint8_t* q_sub = (const uint8_t*)&qv;
                const uint32_t qh = b_sb[66 + sub];
                const uint32_t signs32 = ((const uint32_t*)(b_sb + 74 + sub * 4))[0];
                int sumi = 0;
                #pragma unroll
                for (int l = 0; l < 4; l++) {
                    const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                    const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                    const uint32_t g0 = s_grid[idx0];
                    const uint32_t g1 = s_grid[idx1];
                    const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                    const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                    const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                    sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                    sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
                }
                facc[j] += db * d_a * (float)sumi;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc_g[j] += __shfl_xor(facc_g[j], off);
            facc_u[j] += __shfl_xor(facc_u[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C_gate[(long long)row * N + col_base + j] = facc_g[j];
            C_up[(long long)row * N + col_base + j] = facc_u[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq3xxs_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int top_k, int N, int K, int shared_a)
{
    __shared__ uint32_t s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 32) {
        s_grid[i] = IQ3XXS_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= top_k || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_iq3xxs = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const unsigned char* b0 = B_iq3xxs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 q_col[4];
        uint32_t aux_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* ss = b_sb + 66;
                const uint32_t aux = ((const uint32_t*)ss)[sub];
                db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                aux_col[j] = aux;
                const unsigned char* qs = b_sb + 2;
                q_col[j] = ((const uint2*)(qs + sub * 8))[0];
            } else {
                db_col[j] = 0.0f;
                aux_col[j] = 0u;
                q_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t aux = aux_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g0 = s_grid[q_sub[2 * l + 0]];
                const uint32_t g1 = s_grid[q_sub[2 * l + 1]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq2s_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int top_k, int N, int K, int shared_a)
{
    __shared__ unsigned long long s_grid[1024];
    const int lane = threadIdx.x;
    for (int i = lane; i < 1024; i += 32) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= top_k || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_iq2s = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db0_col[4], db1_col[4];
        uint32_t qs_col[4];
        uint32_t signs_col[4];
        uint32_t qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 74;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                const unsigned char* signs = b_sb + 34;
                signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                const unsigned char* qh = b_sb + 66;
                qh_col[j] = (uint32_t)qh[sub];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                qs_col[j] = 0u;
                signs_col[j] = 0u;
                qh_col[j] = 0u;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi_lo = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_lo = grim_sdot4(a4[2 * l + 0], grid_l, sumi_lo);
                sumi_lo = grim_sdot4(a4[2 * l + 1], grid_h, sumi_lo);
            }
            int sumi_hi = 0;
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[grid_idx];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = (uint32_t)s_bytes[l];
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_hi = grim_sdot4(a4[2 * l + 0], grid_l, sumi_hi);
                sumi_hi = grim_sdot4(a4[2 * l + 1], grid_h, sumi_hi);
            }
            facc[j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq2xs_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int top_k, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= top_k || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_iq2xs = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const unsigned char* b0 = B_iq2xs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db0_col[4], db1_col[4];
        uint4 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* scales = b_sb + 66;
                const uint8_t sc = scales[sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const unsigned char* qs = b_sb + 2;
                raw_col[j] = ((const uint4*)(qs + sub * 8))[0];
            } else {
                db0_col[j] = 0.0f;
                db1_col[j] = 0.0f;
                raw_col[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint16_t* q16 = (const uint16_t*)&raw_col[j];
            int sumi_lo = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = IQ2XS_GRID[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_lo = grim_sdot4(a4[2 * l + 0], grid_l, sumi_lo);
                sumi_lo = grim_sdot4(a4[2 * l + 1], grid_h, sumi_lo);
            }
            int sumi_hi = 0;
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const uint16_t q_val = q16[l];
                const unsigned long long gv = IQ2XS_GRID[q_val & 511u];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi_hi = grim_sdot4(a4[2 * l + 0], grid_l, sumi_hi);
                sumi_hi = grim_sdot4(a4[2 * l + 1], grid_h, sumi_hi);
            }
            facc[j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_iq2xxs_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int top_k, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= top_k || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_iq2xxs = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    // RocmStorage repacks IQ2_XXS to 80-byte super-blocks at upload (2-byte f16 d @0, 14B pad, 64B qs @16).
    const long long col_stride = (long long)n_sb * 80;
    const unsigned char* b0 = B_iq2xxs + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float db_col[4];
        uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 80;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const unsigned char* qs = b_sb + 16 + sub * 8;
                uint2 q2;
                __builtin_memcpy(&q2, qs, 8);
                raw_col[j] = q2;
                const uint32_t aux32 = q2.y;
                db_col[j] = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
            } else {
                db_col[j] = 0.0f;
                raw_col[j] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint32_t aux8_u32 = raw_col[j].x;
            const uint32_t aux32    = raw_col[j].y;
            const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const unsigned long long gv = IQ2XXS_GRID[aux8[l]];
                const uint32_t g0 = (uint32_t)gv;
                const uint32_t g1 = (uint32_t)(gv >> 32);
                const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq3xxs_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    __shared__ uint32_t s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_grid[i] = IQ3XXS_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int sb_slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + sb_slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }
        float db_col[4]; uint2 q_col[4]; uint32_t aux_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const uint32_t aux = ((const uint32_t*)(b_sb + 66))[sub];
                db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                aux_col[j] = aux;
                q_col[j] = ((const uint2*)(b_sb + 2 + sub * 8))[0];
            } else { db_col[j] = 0.0f; aux_col[j] = 0u; q_col[j] = make_uint2(0u, 0u); }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* q_sub = (const uint8_t*)&q_col[j];
            const uint32_t aux = aux_col[j];
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g0 = s_grid[q_sub[2 * l + 0]];
                const uint32_t g1 = s_grid[q_sub[2 * l + 1]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                sumi = grim_sdot4(a4[2 * l + 0], grim_iq_negate(g0, grim_iq_sign_bytes(s)), sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4)), sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++) atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++) C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq2s_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    __shared__ unsigned long long s_grid[1024];
    for (int i = threadIdx.x; i < 1024; i += 128) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int sb_slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + sb_slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }
        float db0_col[4], db1_col[4]; uint32_t qs_col[4], signs_col[4], qh_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const uint8_t sc = b_sb[74 + sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                qs_col[j] = ((const uint32_t*)(b_sb + 2 + sub * 4))[0];
                signs_col[j] = ((const uint32_t*)(b_sb + 34 + sub * 4))[0];
                qh_col[j] = (uint32_t)b_sb[66 + sub];
            } else { db0_col[j] = 0.0f; db1_col[j] = 0.0f; qs_col[j] = 0u; signs_col[j] = 0u; qh_col[j] = 0u; }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
            const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
            const uint32_t qh_val   = qh_col[j];
            int sumi_lo = 0, sumi_hi = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const int gi = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[gi];
                const uint32_t s = (uint32_t)s_bytes[l];
                sumi_lo = grim_sdot4(a4[2 * l + 0], grim_iq_negate((uint32_t)gv, grim_iq_sign_bytes(s)), sumi_lo);
                sumi_lo = grim_sdot4(a4[2 * l + 1], grim_iq_negate((uint32_t)(gv >> 32), grim_iq_sign_bytes(s >> 4)), sumi_lo);
            }
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const int gi = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                const unsigned long long gv = s_grid[gi];
                const uint32_t s = (uint32_t)s_bytes[l];
                sumi_hi = grim_sdot4(a4[2 * l + 0], grim_iq_negate((uint32_t)gv, grim_iq_sign_bytes(s)), sumi_hi);
                sumi_hi = grim_sdot4(a4[2 * l + 1], grim_iq_negate((uint32_t)(gv >> 32), grim_iq_sign_bytes(s >> 4)), sumi_hi);
            }
            facc[j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++) atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++) C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq2xs_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int sb_slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + sb_slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }
        float db0_col[4], db1_col[4]; uint4 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                const uint8_t sc = b_sb[66 + sub];
                db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                raw_col[j] = ((const uint4*)(b_sb + 2 + sub * 8))[0];
            } else { db0_col[j] = 0.0f; db1_col[j] = 0.0f; raw_col[j] = make_uint4(0u, 0u, 0u, 0u); }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint16_t* q16 = (const uint16_t*)&raw_col[j];
            int sumi_lo = 0, sumi_hi = 0;
            #pragma unroll
            for (int l = 0; l < 2; l++) {
                const uint16_t qv = q16[l];
                const unsigned long long gv = IQ2XS_GRID[qv & 511u];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(qv >> 9)) & 0xFFu;
                sumi_lo = grim_sdot4(a4[2 * l + 0], grim_iq_negate((uint32_t)gv, grim_iq_sign_bytes(s)), sumi_lo);
                sumi_lo = grim_sdot4(a4[2 * l + 1], grim_iq_negate((uint32_t)(gv >> 32), grim_iq_sign_bytes(s >> 4)), sumi_lo);
            }
            #pragma unroll
            for (int l = 2; l < 4; l++) {
                const uint16_t qv = q16[l];
                const unsigned long long gv = IQ2XS_GRID[qv & 511u];
                const uint32_t s = grim_unpack_ksigns((uint8_t)(qv >> 9)) & 0xFFu;
                sumi_hi = grim_sdot4(a4[2 * l + 0], grim_iq_negate((uint32_t)gv, grim_iq_sign_bytes(s)), sumi_hi);
                sumi_hi = grim_sdot4(a4[2 * l + 1], grim_iq_negate((uint32_t)(gv >> 32), grim_iq_sign_bytes(s >> 4)), sumi_hi);
            }
            facc[j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++) atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++) C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq2xxs_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int sb_slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    // Raw U8 contiguous bank holds packed GGUF IQ2_XXS 66-byte super-blocks
    // (2-byte f16 d @0, 64-byte qs @2) — not repacked 80-byte RocmStorage blocks.
    const long long col_stride = (long long)n_sb * 66;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + sb_slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }
        float db_col[4]; uint2 raw_col[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 66;
                const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                uint2 q2;
                __builtin_memcpy(&q2, b_sb + 2 + sub * 8, 8);
                raw_col[j] = q2;
                db_col[j] = d * (0.5f + (float)(q2.y >> 28)) * 0.25f;
            } else { db_col[j] = 0.0f; raw_col[j] = make_uint2(0u, 0u); }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const uint32_t aux8_u32 = raw_col[j].x;
            const uint32_t aux32    = raw_col[j].y;
            const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const unsigned long long gv = IQ2XXS_GRID[aux8[l]];
                const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                sumi = grim_sdot4(a4[2 * l + 0], grim_iq_negate((uint32_t)gv, grim_iq_sign_bytes(s)), sumi);
                sumi = grim_sdot4(a4[2 * l + 1], grim_iq_negate((uint32_t)(gv >> 32), grim_iq_sign_bytes(s >> 4)), sumi);
            }
            facc[j] += db_col[j] * d_a * (float)sumi;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++) atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++) C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_q2_0_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int n_blocks = K / GRIM_Q2_0_BLOCK_SIZE; // 64-weight blocks
    const int n_a_blocks = K / GRIM_Q8_1_BLOCK_SIZE; // 32-weight blocks
    const long long a_row_stride = (long long)n_a_blocks * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * GRIM_Q2_0_BYTES;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const unsigned char* a_blk0 = a_row + (long long)(blk * 2) * GRIM_Q8_1_BYTES;
        const unsigned char* a_blk1 = a_row + (long long)(blk * 2 + 1) * GRIM_Q8_1_BYTES;
        const float da0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
        const float da1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
        const signed char* qy0 = (const signed char*)(a_blk0 + 4);
        const signed char* qy1 = (const signed char*)(a_blk1 + 4);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q2_0_BYTES;
            const float d0 = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const unsigned char* qs = b_blk + 2;
            int sum0 = 0, sum1 = 0;
            for (int b = 0; b < 8; ++b) {
                const unsigned char byte0 = qs[b];
                sum0 += ((int)((byte0 >> 0) & 3) - 1) * (int)qy0[b * 4 + 0];
                sum0 += ((int)((byte0 >> 2) & 3) - 1) * (int)qy0[b * 4 + 1];
                sum0 += ((int)((byte0 >> 4) & 3) - 1) * (int)qy0[b * 4 + 2];
                sum0 += ((int)((byte0 >> 6) & 3) - 1) * (int)qy0[b * 4 + 3];
                const unsigned char byte1 = qs[8 + b];
                sum1 += ((int)((byte1 >> 0) & 3) - 1) * (int)qy1[b * 4 + 0];
                sum1 += ((int)((byte1 >> 2) & 3) - 1) * (int)qy1[b * 4 + 1];
                sum1 += ((int)((byte1 >> 4) & 3) - 1) * (int)qy1[b * 4 + 2];
                sum1 += ((int)((byte1 >> 6) & 3) - 1) * (int)qy1[b * 4 + 3];
            }
            facc[j] += d0 * (da0 * (float)sum0 + da1 * (float)sum1);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++) atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++) C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_dot4_q2_0_bias2_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int n_blocks = K / GRIM_Q2_0_BLOCK_SIZE;
    const int n_a_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const long long a_row_stride = (long long)n_a_blocks * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * GRIM_Q2_0_BYTES;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const unsigned char* a_blk0 = a_row + (long long)(blk * 2) * GRIM_Q8_1_BYTES;
        const unsigned char* a_blk1 = a_row + (long long)(blk * 2 + 1) * GRIM_Q8_1_BYTES;
        const float da0 = fp16_to_float_device(((const unsigned short*)a_blk0)[0]);
        const float da1 = fp16_to_float_device(((const unsigned short*)a_blk1)[0]);
        const signed char* qy0 = (const signed char*)(a_blk0 + 4);
        const signed char* qy1 = (const signed char*)(a_blk1 + 4);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_Q2_0_BYTES;
            const float d0 = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
            const unsigned char* qs = b_blk + 2;
            int sum0 = 0, sum1 = 0;
            for (int b = 0; b < 8; ++b) {
                const unsigned char byte0 = qs[b];
                sum0 += ((int)((byte0 >> 0) & 3) - 2) * (int)qy0[b * 4 + 0];
                sum0 += ((int)((byte0 >> 2) & 3) - 2) * (int)qy0[b * 4 + 1];
                sum0 += ((int)((byte0 >> 4) & 3) - 2) * (int)qy0[b * 4 + 2];
                sum0 += ((int)((byte0 >> 6) & 3) - 2) * (int)qy0[b * 4 + 3];
                const unsigned char byte1 = qs[8 + b];
                sum1 += ((int)((byte1 >> 0) & 3) - 2) * (int)qy1[b * 4 + 0];
                sum1 += ((int)((byte1 >> 2) & 3) - 2) * (int)qy1[b * 4 + 1];
                sum1 += ((int)((byte1 >> 4) & 3) - 2) * (int)qy1[b * 4 + 2];
                sum1 += ((int)((byte1 >> 6) & 3) - 2) * (int)qy1[b * 4 + 3];
            }
            facc[j] += d0 * (da0 * (float)sum0 + da1 * (float)sum1);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++) atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++) C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

static const unsigned long long IQ1S_GRID_BANK[2048] = {
0xffffffffffffffff,0xffffffffffffff01,0xffffffffffff0000,0xffffffffffff01ff,0xffffffffffff0101,0xffffffffff00ff00,0xffffffffff000000,0xffffffffff01ffff,0xffffffffff01ff01,0xffffffffff0101ff,0xffffffffff010101,0xffffffff00ff0000,0xffffffff0000ff00,0xffffffff000000ff,0xffffffff00000001,0xffffffff00010000,0xffffffff01ffffff,0xffffffff01ffff01,0xffffffff01ff01ff,0xffffffff01ff0101,0xffffffff01000000,0xffffffff0101ffff,0xffffffff0101ff01,0xffffffff010101ff,0xffffffff01010101,0xffffff00ffff00ff,0xffffff00ffff0000,0xffffff00ff00ff00,0xffffff00ff0000ff,0xffffff00ff000001,0xffffff00ff000100,0xffffff00ff000101,0xffffff00ff010000,0xffffff0000ffff00,0xffffff0000ff0001,0xffffff0000ff0100,0xffffff000000ff01,0xffffff0000000000,0xffffff0000000101,0xffffff000001ff00,0xffffff00000100ff,0xffffff0000010001,0xffffff00000101ff,0xffffff0001ff0000,0xffffff000100ff00,0xffffff00010000ff,0xffffff0001000001,0xffffff0001010000,0xffffff01ffffffff,0xffffff01ffffff01,0xffffff01ffff01ff,0xffffff01ffff0101,0xffffff01ff000000,0xffffff01ff01ffff,0xffffff01ff01ff01,0xffffff01ff0101ff,0xffffff01ff010101,0xffffff0100ff0000,0xffffff010000ff00,0xffffff0100000100,0xffffff01000100ff,0xffffff0100010100,0xffffff0101ffffff,0xffffff0101ffff01,0xffffff0101ff01ff,0xffffff0101ff0101,0xffffff010100ff00,0xffffff0101000000,0xffffff0101000100,0xffffff010101ffff,0xffffff010101ff01,0xffffff01010101ff,0xffffff0101010101,0xffff00ffff00ff00,0xffff00ffff0000ff,0xffff00ffff000001,0xffff00ffff010000,0xffff00ff00ffff00,0xffff00ff00ff0100,0xffff00ff00000000,0xffff00ff00000101,0xffff00ff000100ff,0xffff00ff00010000,0xffff00ff0100ff00,0xffff00ff01000100,0xffff00ff01010000,0xffff0000ffffff00,0xffff0000ffff00ff,0xffff0000ffff0000,0xffff0000ffff0001,0xffff0000ff000000,0xffff0000ff0001ff,0xffff0000ff000101,0xffff0000ff010100,0xffff000000ffffff,0xffff000000ff0000,0xffff000000ff0101,0xffff00000000ffff,0xffff00000000ff00,0xffff0000000000ff,0xffff000000000000,0xffff000000000001,0xffff000000000100,0xffff00000001ffff,0xffff00000001ff01,0xffff000000010000,0xffff0000000101ff,0xffff000000010101,0xffff000001ffff00,0xffff00000100ff00,0xffff000001000000,0xffff0000010001ff,0xffff000001000101,0xffff00000101ff00,0xffff0000010100ff,0xffff000001010000,0xffff000001010001,0xffff000001010100,0xffff0001ff0000ff,0xffff0001ff000100,0xffff000100ffff00,0xffff000100ff00ff,0xffff00010000ffff,0xffff00010000ff01,0xffff000100000000,0xffff0001000001ff,0xffff00010001ffff,0xffff00010001ff00,0xffff000100010001,0xffff000100010100,0xffff000101ff0000,0xffff00010100ff00,0xffff0001010000ff,0xffff000101000100,0xffff01ffffffffff,0xffff01ffffffff01,0xffff01ffffff01ff,0xffff01ffffff0101,0xffff01ffff000000,0xffff01ffff01ffff,0xffff01ffff01ff01,0xffff01ffff0101ff,0xffff01ffff010101,0xffff01ff00ff0000,0xffff01ff0000ff00,0xffff01ff00000001,0xffff01ff00010000,0xffff01ff01ffffff,0xffff01ff01ffff01,0xffff01ff01ff01ff,0xffff01ff01ff0101,0xffff01ff01000000,0xffff01ff0101ffff,0xffff01ff0101ff01,0xffff01ff010101ff,0xffff01ff01010101,0xffff0100ffff0000,0xffff0100ff00ff00,0xffff0100ff0000ff,0xffff0100ff000100,0xffff0100ff0100ff,0xffff0100ff010000,0xffff010000ffff00,0xffff01000000ffff,0xffff01000000ff00,0xffff010000000000,0xffff01000001ff00,0xffff0100000100ff,0xffff010000010100,0xffff01000100ff00,0xffff0100010000ff,0xffff010001000001,0xffff010001000100,0xffff010001010000,0xffff0101ffffffff,0xffff0101ffffff01,0xffff0101ffff01ff,0xffff0101ffff0101,0xffff0101ff000000,0xffff0101ff01ffff,0xffff0101ff01ff01,0xffff0101ff0101ff,0xffff0101ff010101,0xffff010100ff0000,0xffff01010000ff00,0xffff010100000100,0xffff01010001ff00,0xffff010100010000,0xffff010101ffffff,0xffff010101ffff01,0xffff010101ff0000,0xffff010101ff01ff,0xffff010101ff0101,0xffff010101000000,0xffff01010101ffff,0xffff01010101ff01,0xffff0101010101ff,0xffff010101010101,0xff00ffffff00ffff,0xff00ffffff00ff00,0xff00ffffff0000ff,0xff00ffffff000100,0xff00ffffff0100ff,0xff00ffffff010000,0xff00ffff00ffff00,0xff00ffff00ff00ff,0xff00ffff0000ffff,0xff00ffff00000000,0xff00ffff000001ff,0xff00ffff0001ff00,0xff00ffff000100ff,0xff00ffff00010000,0xff00ffff00010100,0xff00ffff0100ff00,0xff00ffff010000ff,0xff00ffff01000001,0xff00ffff0101ff00,0xff00ffff01010000,0xff00ff00ffffff00,0xff00ff00ffff00ff,0xff00ff00ffff0001,0xff00ff00ffff0100,0xff00ff00ff00ffff,0xff00ff00ff00ff01,0xff00ff00ff000000,0xff00ff00ff0001ff,0xff00ff00ff01ff00,0xff00ff00ff0100ff,0xff00ff00ff010100,0xff00ff0000ff0000,0xff00ff0000ff0101,0xff00ff000000ffff,0xff00ff000000ff00,0xff00ff000000ff01,0xff00ff00000000ff,0xff00ff0000000000,0xff00ff0000000001,0xff00ff0000000100,0xff00ff000001ffff,0xff00ff0000010000,0xff00ff0001ff00ff,0xff00ff000100ff01,0xff00ff0001000000,0xff00ff000101ff00,0xff00ff00010100ff,0xff00ff01ff00ff00,0xff00ff01ff0000ff,0xff00ff01ff000001,0xff00ff01ff010000,0xff00ff0100ffffff,0xff00ff0100ff0001,0xff00ff0100ff0100,0xff00ff010000ff01,0xff00ff0100000000,0xff00ff01000001ff,0xff00ff0100000101,0xff00ff01000100ff,0xff00ff0100010001,0xff00ff0101ff0000,0xff00ff010100ff00,0xff00ff01010000ff,0xff00ff0101000001,0xff00ff0101010000,0xff0000ffffffff00,0xff0000ffffff0001,0xff0000ffffff0100,0xff0000ffff0000ff,0xff0000ffff000000,0xff0000ffff0001ff,0xff0000ffff000100,0xff0000ffff01ff00,0xff0000ffff010001,0xff0000ff00ffff00,0xff0000ff00ff0000,0xff0000ff00ff0001,0xff0000ff00ff01ff,0xff0000ff00ff0101,0xff0000ff0000ff00,0xff0000ff000000ff,0xff0000ff00000000,0xff0000ff00000001,0xff0000ff00000100,0xff0000ff0001ff01,0xff0000ff00010000,0xff0000ff000101ff,0xff0000ff01ff00ff,0xff0000ff01ff0100,0xff0000ff0100ffff,0xff0000ff010000ff,0xff0000ff01000000,0xff0000ff010001ff,0xff0000ff01000100,0xff0000ff01000101,0xff0000ff0101ff00,0xff0000ff010100ff,0xff0000ff01010000,0xff0000ff01010100,0xff000000ffffff01,0xff000000ffff0000,0xff000000ffff0101,0xff000000ff00ff00,0xff000000ff0000ff,0xff000000ff000000,0xff000000ff000001,0xff000000ff000100,0xff000000ff01ffff,0xff000000ff01ff01,0xff000000ff010000,0xff000000ff0101ff,0xff000000ff010101,0xff00000000ffff00,0xff00000000ff00ff,0xff00000000ff0000,0xff00000000ff0001,0xff0000000000ff00,0xff0000000000ff01,0xff000000000000ff,0xff00000000000000,0xff00000000000001,0xff00000000000100,0xff00000000000101,0xff0000000001ff00,0xff000000000100ff,0xff00000000010000,0xff00000000010001,0xff00000000010100,0xff00000001ffffff,0xff00000001ffff01,0xff00000001ff00ff,0xff00000001ff0000,0xff00000001ff01ff,0xff00000001ff0101,0xff0000000100ffff,0xff0000000100ff00,0xff000000010000ff,0xff00000001000000,0xff00000001000001,0xff00000001000100,0xff00000001000101,0xff0000000101ffff,0xff0000000101ff01,0xff00000001010000,0xff000001ffffff00,0xff000001ffff00ff,0xff000001ffff0000,0xff000001ffff0001,0xff000001ff000000,0xff000001ff000001,0xff000001ff0001ff,0xff000001ff000101,0xff000001ff01ff00,0xff000001ff010001,0xff00000100ffffff,0xff00000100ffff01,0xff00000100ff00ff,0xff00000100ff0000,0xff00000100ff01ff,0xff00000100ff0101,0xff0000010000ff00,0xff00000100000000,0xff00000100000001,0xff000001000001ff,0xff00000100000100,0xff0000010001ff00,0xff000001000100ff,0xff00000100010000,0xff000001000101ff,0xff00000100010100,0xff00000100010101,0xff00000101ff0001,0xff00000101ff0101,0xff0000010100ff01,0xff00000101000000,0xff000001010100ff,0xff00000101010100,0xff0001ffff00ff00,0xff0001ffff000001,0xff0001ffff010000,0xff0001ff00ffff00,0xff0001ff00ff00ff,0xff0001ff00ff0001,0xff0001ff00ff0100,0xff0001ff0000ffff,0xff0001ff00000000,0xff0001ff000001ff,0xff0001ff00000101,0xff0001ff0001ffff,0xff0001ff0001ff00,0xff0001ff000100ff,0xff0001ff00010001,0xff0001ff00010100,0xff0001ff01ff0000,0xff0001ff0100ff00,0xff0001ff010000ff,0xff0001ff01010000,0xff000100ff00ffff,0xff000100ff00ff01,0xff000100ff000000,0xff000100ff000101,0xff000100ff01ff00,0xff000100ff010000,0xff00010000ffff01,0xff00010000ff00ff,0xff00010000ff0000,0xff00010000ff01ff,0xff0001000000ff00,0xff000100000000ff,0xff00010000000000,0xff00010000000001,0xff00010000000100,0xff00010000000101,0xff0001000001ffff,0xff00010000010000,0xff00010000010101,0xff00010001ff0100,0xff0001000100ff00,0xff0001000100ff01,0xff00010001000000,0xff000100010001ff,0xff0001000101ff00,0xff00010001010001,0xff00010001010100,0xff000101ffff0100,0xff000101ff000001,0xff000101ff0100ff,0xff000101ff010001,0xff00010100ff00ff,0xff00010100ff0001,0xff00010100ff0100,0xff0001010000ffff,0xff0001010000ff01,0xff00010100000000,0xff000101000001ff,0xff0001010001ff00,0xff00010100010001,0xff00010100010100,0xff00010101ff0000,0xff0001010100ff00,0xff00010101000001,0xff00010101000101,0xff01ffffffffffff,0xff01ffffffffff01,0xff01ffffffff01ff,0xff01ffffffff0101,0xff01ffffff000000,0xff01ffffff01ffff,0xff01ffffff01ff01,0xff01ffffff010000,0xff01ffffff0101ff,0xff01ffffff010101,0xff01ffff00ff0000,0xff01ffff0000ff00,0xff01ffff00000100,0xff01ffff0001ff00,0xff01ffff00010000,0xff01ffff01ffffff,0xff01ffff01ffff01,0xff01ffff01ff01ff,0xff01ffff01ff0101,0xff01ffff01000000,0xff01ffff0101ffff,0xff01ffff0101ff01,0xff01ffff01010000,0xff01ffff010101ff,0xff01ffff01010101,0xff01ff00ffff0000,0xff01ff00ff00ff00,0xff01ff00ff0000ff,0xff01ff00ff000100,0xff01ff00ff010000,0xff01ff0000ffff01,0xff01ff0000ff00ff,0xff01ff0000ff0100,0xff01ff0000000000,0xff01ff00000001ff,0xff01ff0000000101,0xff01ff000001ff00,0xff01ff00000100ff,0xff01ff0000010000,0xff01ff0000010001,0xff01ff0001ff0000,0xff01ff000100ffff,0xff01ff0001000001,0xff01ff0001000100,0xff01ff0001010000,0xff01ff01ffffff00,0xff01ff01ffff01ff,0xff01ff01ffff0101,0xff01ff01ff00ff00,0xff01ff01ff000000,0xff01ff01ff01ffff,0xff01ff01ff01ff01,0xff01ff01ff0101ff,0xff01ff01ff010101,0xff01ff0100ff0000,0xff01ff010000ff00,0xff01ff0100000001,0xff01ff0100000100,0xff01ff0100010000,0xff01ff0101ffff00,0xff01ff0101ff01ff,0xff01ff0101ff0101,0xff01ff010100ff00,0xff01ff0101000000,0xff01ff010101ffff,0xff01ff010101ff01,0xff01ff01010101ff,0xff01ff0101010101,0xff0100ffffff0000,0xff0100ffff0000ff,0xff0100ffff000001,0xff0100ffff000100,0xff0100ffff010000,0xff0100ff00ff00ff,0xff0100ff00ff0000,0xff0100ff00ff0001,0xff0100ff00ff0100,0xff0100ff0000ff01,0xff0100ff00000000,0xff0100ff000001ff,0xff0100ff00000101,0xff0100ff00010001,0xff0100ff01ff0000,0xff0100ff0100ff00,0xff0100ff010000ff,0xff0100ff01000100,0xff0100ff0101ff00,0xff0100ff01010000,0xff010000ffff0100,0xff010000ff000000,0xff010000ff01ff00,0xff010000ff010100,0xff01000000ffffff,0xff01000000ff0000,0xff01000000ff01ff,0xff0100000000ff00,0xff010000000000ff,0xff01000000000000,0xff01000000000100,0xff0100000001ff01,0xff01000000010000,0xff010000000101ff,0xff01000001ff0100,0xff0100000100ffff,0xff010000010000ff,0xff01000001000000,0xff010000010001ff,0xff01000001000101,0xff0100000101ff00,0xff010000010100ff,0xff01000001010001,0xff01000001010100,0xff010001ffff0000,0xff010001ff00ffff,0xff010001ff00ff01,0xff010001ff000100,0xff010001ff010000,0xff01000100ffff00,0xff01000100ff0100,0xff01000100000000,0xff0100010001ffff,0xff0100010001ff00,0xff01000100010100,0xff01000101ff00ff,0xff01000101ff0001,0xff0100010100ffff,0xff01000101000101,0xff0101ffffffffff,0xff0101ffffffff01,0xff0101ffffff01ff,0xff0101ffffff0101,0xff0101ffff000000,0xff0101ffff01ffff,0xff0101ffff01ff01,0xff0101ffff0101ff,0xff0101ffff010101,0xff0101ff00ff0000,0xff0101ff0000ff00,0xff0101ff000000ff,0xff0101ff00010000,0xff0101ff01ffffff,0xff0101ff01ffff01,0xff0101ff01ff01ff,0xff0101ff01ff0101,0xff0101ff0101ffff,0xff0101ff0101ff01,0xff0101ff010101ff,0xff0101ff01010101,0xff010100ffff0100,0xff010100ff00ff00,0xff010100ff0000ff,0xff010100ff000100,0xff010100ff010000,0xff01010000ff0001,0xff01010000ff0100,0xff0101000000ff01,0xff01010000000000,0xff0101000001ff00,0xff010100000100ff,0xff01010000010001,0xff01010000010100,0xff01010001ff0000,0xff0101000100ffff,0xff01010001000001,0xff01010001000100,0xff010100010100ff,0xff01010001010000,0xff010101ffffffff,0xff010101ffffff01,0xff010101ffff01ff,0xff010101ffff0101,0xff010101ff01ffff,0xff010101ff01ff01,0xff010101ff0101ff,0xff010101ff010101,0xff01010100ff0000,0xff0101010000ff00,0xff01010100000001,0xff01010100000100,0xff01010100010000,0xff01010101ffffff,0xff01010101ffff01,0xff01010101ff01ff,0xff01010101ff0101,0xff01010101000000,0xff0101010101ffff,0xff0101010101ff01,0xff010101010101ff,0xff01010101010101,0x00ffffffffff0000,0x00ffffffff00ff00,0x00ffffffff000001,0x00ffffffff010000,0x00ffffff00ff0100,0x00ffffff0000ff01,0x00ffffff00000000,0x00ffffff000001ff,0x00ffffff00000101,0x00ffffff0001ff00,0x00ffffff000100ff,0x00ffffff00010001,0x00ffffff010000ff,0x00ffffff01000100,0x00ffffff0101ff00,0x00ffffff01010001,0x00ffff00ffffffff,0x00ffff00ffffff00,0x00ffff00ffff00ff,0x00ffff00ffff0001,0x00ffff00ffff0100,0x00ffff00ff00ff01,0x00ffff00ff000000,0x00ffff00ff000001,0x00ffff00ff0001ff,0x00ffff00ff000101,0x00ffff00ff01ff00,0x00ffff00ff010001,0x00ffff00ff010100,0x00ffff0000ff0000,0x00ffff0000ff01ff,0x00ffff0000ff0101,0x00ffff000000ff00,0x00ffff00000000ff,0x00ffff0000000000,0x00ffff0000000001,0x00ffff0000000100,0x00ffff0000000101,0x00ffff0000010000,0x00ffff00000101ff,0x00ffff0000010101,0x00ffff0001ffff00,0x00ffff0001ff00ff,0x00ffff0001ff0001,0x00ffff000100ffff,0x00ffff000100ff01,0x00ffff0001000000,0x00ffff000101ffff,0x00ffff000101ff00,0x00ffff000101ff01,0x00ffff01ffff0000,0x00ffff01ff00ff00,0x00ffff01ff0000ff,0x00ffff01ff000001,0x00ffff01ff010000,0x00ffff0100ffff00,0x00ffff010000ff01,0x00ffff0100000000,0x00ffff0100000101,0x00ffff01000100ff,0x00ffff0100010100,0x00ffff0101ff0100,0x00ffff01010000ff,0x00ffff0101010000,0x00ff00ffffffff00,0x00ff00ffff000000,0x00ff00ffff000100,0x00ff00ffff010100,0x00ff00ff00ff0000,0x00ff00ff00ff01ff,0x00ff00ff00ff0101,0x00ff00ff0000ff00,0x00ff00ff000000ff,0x00ff00ff00000000,0x00ff00ff00000001,0x00ff00ff0001ff00,0x00ff00ff0001ff01,0x00ff00ff00010000,0x00ff00ff000101ff,0x00ff00ff00010101,0x00ff00ff01ffff00,0x00ff00ff01ff0001,0x00ff00ff01ff0100,0x00ff00ff0100ffff,0x00ff00ff0100ff01,0x00ff00ff01000000,0x00ff00ff0101ffff,0x00ff00ff0101ff00,0x00ff00ff01010100,0x00ff0000ffffff00,0x00ff0000ffffff01,0x00ff0000ffff0000,0x00ff0000ffff0101,0x00ff0000ff00ff00,0x00ff0000ff0000ff,0x00ff0000ff000000,0x00ff0000ff000001,0x00ff0000ff000100,0x00ff0000ff01ffff,0x00ff0000ff010000,0x00ff0000ff010101,0x00ff000000ffff00,0x00ff000000ff00ff,0x00ff000000ff0000,0x00ff000000ff0001,0x00ff000000ff0100,0x00ff00000000ffff,0x00ff00000000ff00,0x00ff0000000000ff,0x00ff000000000000,0x00ff000000000001,0x00ff0000000001ff,0x00ff000000000100,0x00ff00000001ff00,0x00ff0000000100ff,0x00ff000000010000,0x00ff000000010001,0x00ff000000010100,0x00ff000001ffff01,0x00ff000001ff00ff,0x00ff000001ff0000,0x00ff000001ff01ff,0x00ff00000100ff00,0x00ff0000010000ff,0x00ff000001000000,0x00ff000001000001,0x00ff000001000100,0x00ff000001000101,0x00ff000001010000,0x00ff0000010101ff,0x00ff000001010101,0x00ff0001ffffff00,0x00ff0001ffff0000,0x00ff0001ffff0100,0x00ff0001ff0000ff,0x00ff0001ff000000,0x00ff0001ff0001ff,0x00ff0001ff000101,0x00ff0001ff01ff00,0x00ff0001ff0100ff,0x00ff0001ff010100,0x00ff000100ffffff,0x00ff000100ffff01,0x00ff000100ff0000,0x00ff000100ff01ff,0x00ff00010000ffff,0x00ff00010000ff00,0x00ff00010000ff01,0x00ff000100000000,0x00ff000100000001,0x00ff000100000100,0x00ff00010001ff01,0x00ff000100010000,0x00ff0001000101ff,0x00ff000101ffff00,0x00ff000101ff0000,0x00ff000101ff0101,0x00ff0001010000ff,0x00ff000101000000,0x00ff00010101ff00,0x00ff0001010100ff,0x00ff000101010001,0x00ff01ffffff0000,0x00ff01ffff00ff00,0x00ff01ffff000000,0x00ff01ffff000101,0x00ff01ffff010000,0x00ff01ff00ffff01,0x00ff01ff00ff0100,0x00ff01ff0000ffff,0x00ff01ff00000000,0x00ff01ff000001ff,0x00ff01ff0001ff00,0x00ff01ff000100ff,0x00ff01ff00010001,0x00ff01ff00010100,0x00ff01ff01ff0000,0x00ff01ff0100ff00,0x00ff01ff010000ff,0x00ff01ff01000001,0x00ff01ff01000100,0x00ff01ff01010000,0x00ff0100ffffff00,0x00ff0100ffff0000,0x00ff0100ffff0001,0x00ff0100ffff0101,0x00ff0100ff00ffff,0x00ff0100ff0000ff,0x00ff0100ff000000,0x00ff0100ff0001ff,0x00ff0100ff01ff00,0x00ff0100ff0100ff,0x00ff0100ff010001,0x00ff010000ffffff,0x00ff010000ff0000,0x00ff010000ff0101,0x00ff01000000ff00,0x00ff01000000ff01,0x00ff0100000000ff,0x00ff010000000000,0x00ff010000000001,0x00ff010000000100,0x00ff01000001ffff,0x00ff01000001ff01,0x00ff010000010000,0x00ff010000010001,0x00ff010000010101,0x00ff010001ff0001,0x00ff010001ff0100,0x00ff01000100ff01,0x00ff010001000000,0x00ff010001000001,0x00ff0100010001ff,0x00ff01000101ff00,0x00ff0100010100ff,0x00ff010001010001,0x00ff010001010100,0x00ff0101ff000001,0x00ff010100ff00ff,0x00ff010100ff0001,0x00ff010100ff0100,0x00ff010100000000,0x00ff0101000001ff,0x00ff010100000101,0x00ff0101000100ff,0x00ff010100010100,0x00ff0101010000ff,0x00ff010101010000,0x0000ffffffffff00,0x0000ffffffff00ff,0x0000ffffffff0000,0x0000ffffffff0001,0x0000ffffffff0100,0x0000ffffff00ff01,0x0000ffffff000000,0x0000ffffff000101,0x0000ffffff01ff00,0x0000ffffff0100ff,0x0000ffffff010100,0x0000ffff00ffffff,0x0000ffff00ff0000,0x0000ffff00ff01ff,0x0000ffff0000ff00,0x0000ffff000000ff,0x0000ffff00000000,0x0000ffff00000001,0x0000ffff00000100,0x0000ffff00010000,0x0000ffff000101ff,0x0000ffff01ff0001,0x0000ffff01ff0100,0x0000ffff01000000,0x0000ffff010001ff,0x0000ffff0101ffff,0x0000ffff0101ff00,0x0000ffff01010001,0x0000ffff01010100,0x0000ff00ffff0000,0x0000ff00ffff01ff,0x0000ff00ffff0100,0x0000ff00ffff0101,0x0000ff00ff00ff00,0x0000ff00ff0000ff,0x0000ff00ff000000,0x0000ff00ff000001,0x0000ff00ff0001ff,0x0000ff00ff000100,0x0000ff00ff01ffff,0x0000ff00ff010000,0x0000ff00ff010001,0x0000ff00ff0101ff,0x0000ff00ff010101,0x0000ff0000ffff00,0x0000ff0000ff00ff,0x0000ff0000ff0000,0x0000ff0000ff0001,0x0000ff0000ff0100,0x0000ff000000ffff,0x0000ff000000ff00,0x0000ff000000ff01,0x0000ff00000000ff,0x0000ff0000000000,0x0000ff0000000001,0x0000ff00000001ff,0x0000ff0000000100,0x0000ff0000000101,0x0000ff000001ff00,0x0000ff00000100ff,0x0000ff0000010000,0x0000ff0000010001,0x0000ff0000010100,0x0000ff0001ffff01,0x0000ff0001ff0000,0x0000ff000100ff00,0x0000ff00010000ff,0x0000ff0001000000,0x0000ff0001000001,0x0000ff0001000100,0x0000ff000101ffff,0x0000ff0001010000,0x0000ff0001010101,0x0000ff01ffffff00,0x0000ff01ffff0001,0x0000ff01ff00ff01,0x0000ff01ff000000,0x0000ff01ff000101,0x0000ff01ff01ff00,0x0000ff01ff0100ff,0x0000ff0100ffff01,0x0000ff0100ff0000,0x0000ff0100ff0101,0x0000ff010000ff00,0x0000ff01000000ff,0x0000ff0100000000,0x0000ff0100000001,0x0000ff0100000100,0x0000ff010001ff01,0x0000ff0100010000,0x0000ff0101ff0000,0x0000ff010100ffff,0x0000ff010100ff01,0x0000ff0101000000,0x0000ff0101000100,0x0000ff0101000101,0x0000ff01010100ff,0x000000ffffff00ff,0x000000ffffff0000,0x000000ffff00ff00,0x000000ffff0000ff,0x000000ffff000000,0x000000ffff000001,0x000000ffff0001ff,0x000000ffff000100,0x000000ffff01ff00,0x000000ffff010000,0x000000ffff0101ff,0x000000ffff010101,0x000000ff00ffff00,0x000000ff00ff00ff,0x000000ff00ff0000,0x000000ff00ff0001,0x000000ff00ff0100,0x000000ff00ff0101,0x000000ff0000ffff,0x000000ff0000ff00,0x000000ff000000ff,0x000000ff00000000,0x000000ff00000001,0x000000ff000001ff,0x000000ff00000100,0x000000ff00000101,0x000000ff0001ff00,0x000000ff0001ff01,0x000000ff000100ff,0x000000ff00010000,0x000000ff00010001,0x000000ff00010100,0x000000ff01ffffff,0x000000ff01ff01ff,0x000000ff01ff0101,0x000000ff0100ff00,0x000000ff010000ff,0x000000ff01000000,0x000000ff01000001,0x000000ff01000100,0x000000ff0101ff00,0x000000ff010100ff,0x000000ff01010000,0x000000ff01010101,0x00000000ffffff00,0x00000000ffffff01,0x00000000ffff00ff,0x00000000ffff0000,0x00000000ffff0001,0x00000000ffff0100,0x00000000ff00ffff,0x00000000ff00ff00,0x00000000ff00ff01,0x00000000ff0000ff,0x00000000ff000000,0x00000000ff000001,0x00000000ff000100,0x00000000ff000101,0x00000000ff01ff00,0x00000000ff0100ff,0x00000000ff010000,0x00000000ff010001,0x00000000ff010100,0x0000000000ffffff,0x0000000000ffff00,0x0000000000ffff01,0x0000000000ff00ff,0x0000000000ff0000,0x0000000000ff0001,0x0000000000ff01ff,0x0000000000ff0100,0x000000000000ffff,0x000000000000ff00,0x000000000000ff01,0x00000000000000ff,0x0000000000000000,0x0000000000000001,0x00000000000001ff,0x0000000000000100,0x0000000000000101,0x000000000001ffff,0x000000000001ff00,0x00000000000100ff,0x0000000000010000,0x0000000000010001,0x00000000000101ff,0x0000000000010100,0x0000000000010101,0x0000000001ffff00,0x0000000001ff00ff,0x0000000001ff0000,0x0000000001ff0100,0x0000000001ff0101,0x000000000100ffff,0x000000000100ff00,0x00000000010000ff,0x0000000001000000,0x0000000001000001,0x00000000010001ff,0x0000000001000100,0x000000000101ff00,0x00000000010100ff,0x0000000001010000,0x0000000001010001,0x0000000001010100,0x00000001ffffffff,0x00000001ffffff00,0x00000001ffffff01,0x00000001ffff00ff,0x00000001ffff0001,0x00000001ffff01ff,0x00000001ffff0100,0x00000001ff00ff00,0x00000001ff0000ff,0x00000001ff000000,0x00000001ff0001ff,0x00000001ff000100,0x00000001ff01ffff,0x00000001ff01ff00,0x00000001ff01ff01,0x00000001ff0100ff,0x00000001ff010000,0x00000001ff010001,0x00000001ff0101ff,0x00000001ff010100,0x0000000100ffff00,0x0000000100ff0000,0x0000000100ff0001,0x0000000100ff01ff,0x0000000100ff0100,0x0000000100ff0101,0x000000010000ffff,0x000000010000ff00,0x000000010000ff01,0x00000001000000ff,0x0000000100000000,0x0000000100000001,0x00000001000001ff,0x0000000100000100,0x0000000100000101,0x000000010001ff00,0x00000001000100ff,0x0000000100010000,0x0000000100010100,0x0000000101ffff01,0x0000000101ff0000,0x0000000101ff0001,0x0000000101ff01ff,0x0000000101ff0100,0x0000000101ff0101,0x000000010100ff00,0x0000000101000000,0x0000000101000101,0x000000010101ff01,0x0000000101010000,0x0000000101010001,0x00000001010101ff,0x0000000101010100,0x000001ffffff00ff,0x000001ffffff0000,0x000001ffffff0001,0x000001ffffff0100,0x000001ffff00ffff,0x000001ffff000000,0x000001ffff0001ff,0x000001ffff01ff00,0x000001ffff010101,0x000001ff00ff0000,0x000001ff00ff01ff,0x000001ff00ff0101,0x000001ff0000ff00,0x000001ff000000ff,0x000001ff00000000,0x000001ff00000001,0x000001ff000001ff,0x000001ff00000100,0x000001ff0001ffff,0x000001ff0001ff01,0x000001ff000100ff,0x000001ff00010000,0x000001ff01ffff01,0x000001ff01ff0100,0x000001ff0100ffff,0x000001ff0100ff01,0x000001ff01000000,0x000001ff010001ff,0x000001ff0101ff00,0x000001ff01010100,0x00000100ffffff00,0x00000100ffffff01,0x00000100ffff0000,0x00000100ffff0101,0x00000100ff00ff00,0x00000100ff0000ff,0x00000100ff000000,0x00000100ff000001,0x00000100ff000100,0x00000100ff010000,0x0000010000ffff00,0x0000010000ff00ff,0x0000010000ff0000,0x0000010000ff0001,0x0000010000ff0100,0x000001000000ffff,0x000001000000ff00,0x000001000000ff01,0x00000100000000ff,0x0000010000000000,0x0000010000000001,0x00000100000001ff,0x0000010000000100,0x0000010000000101,0x000001000001ff00,0x00000100000100ff,0x0000010000010000,0x0000010000010001,0x0000010000010100,0x0000010001ffff00,0x0000010001ff0000,0x0000010001ff0100,0x000001000100ff00,0x00000100010000ff,0x0000010001000000,0x0000010001000001,0x00000100010001ff,0x0000010001000100,0x0000010001010000,0x00000101ffff00ff,0x00000101ffff01ff,0x00000101ff000000,0x00000101ff000101,0x00000101ff01ffff,0x00000101ff010000,0x00000101ff010001,0x00000101ff010100,0x0000010100ff0000,0x0000010100ff01ff,0x0000010100ff0100,0x000001010000ff00,0x0000010100000000,0x0000010100000001,0x00000101000001ff,0x0000010100000100,0x000001010001ff01,0x0000010100010000,0x00000101000101ff,0x0000010100010101,0x0000010101ffff00,0x0000010101ff0101,0x000001010100ff01,0x0000010101000000,0x0000010101000001,0x00000101010001ff,0x0000010101000101,0x000001010101ff00,0x0001ffffffff0000,0x0001ffffff0000ff,0x0001ffffff000001,0x0001ffffff000100,0x0001ffffff010000,0x0001ffff00ff00ff,0x0001ffff0000ffff,0x0001ffff00000000,0x0001ffff00000001,0x0001ffff000001ff,0x0001ffff00000101,0x0001ffff0001ff00,0x0001ffff000100ff,0x0001ffff00010001,0x0001ffff00010100,0x0001ffff01ffff00,0x0001ffff01000001,0x0001ffff01010000,0x0001ff00ffffff00,0x0001ff00ffff00ff,0x0001ff00ffff0001,0x0001ff00ffff0100,0x0001ff00ff00ff01,0x0001ff00ff000000,0x0001ff00ff01ff00,0x0001ff00ff01ff01,0x0001ff00ff010001,0x0001ff00ff010100,0x0001ff0000ff0000,0x0001ff0000ff0100,0x0001ff000000ff00,0x0001ff0000000000,0x0001ff0000000001,0x0001ff0000000100,0x0001ff0000010000,0x0001ff0000010001,0x0001ff0000010101,0x0001ff0001ff00ff,0x0001ff0001ff0101,0x0001ff000100ff01,0x0001ff0001000000,0x0001ff000101ff00,0x0001ff0001010001,0x0001ff0001010100,0x0001ff01ff00ff00,0x0001ff01ff000001,0x0001ff01ff000100,0x0001ff0100ffffff,0x0001ff0100ffff00,0x0001ff0100ff0001,0x0001ff0100000000,0x0001ff0100000001,0x0001ff01000001ff,0x0001ff010001ffff,0x0001ff0101ff0000,0x0001ff010100ff00,0x0001ff0101000001,0x0001ff0101010000,0x000100ffff00ff00,0x000100ffff00ff01,0x000100ffff000000,0x000100ffff000001,0x000100ffff000101,0x000100ffff01ff00,0x000100ffff010001,0x000100ffff010100,0x000100ff00ffffff,0x000100ff00ffff01,0x000100ff00ff0000,0x000100ff00ff01ff,0x000100ff00ff0101,0x000100ff0000ff00,0x000100ff000000ff,0x000100ff00000000,0x000100ff00000001,0x000100ff00000100,0x000100ff00000101,0x000100ff0001ffff,0x000100ff0001ff01,0x000100ff00010000,0x000100ff01ff00ff,0x000100ff01ff0000,0x000100ff01ff0100,0x000100ff0100ffff,0x000100ff0100ff01,0x000100ff010000ff,0x000100ff01000000,0x000100ff01000001,0x000100ff010001ff,0x000100ff01000101,0x000100ff0101ff00,0x000100ff010100ff,0x000100ff01010100,0x00010000ffff0000,0x00010000ffff01ff,0x00010000ffff0101,0x00010000ff00ff00,0x00010000ff000000,0x00010000ff000001,0x00010000ff000100,0x0001000000ff00ff,0x0001000000ff0000,0x0001000000ff0001,0x0001000000ff0100,0x000100000000ffff,0x000100000000ff00,0x00010000000000ff,0x0001000000000000,0x0001000000000001,0x0001000000000100,0x000100000001ff00,0x00010000000100ff,0x0001000000010000,0x0001000000010001,0x0001000000010100,0x0001000001ff0001,0x0001000001ff0100,0x0001000001ff0101,0x000100000100ff00,0x0001000001000000,0x0001000001000001,0x0001000001000100,0x0001000001000101,0x000100000101ff01,0x0001000001010000,0x0001000001010001,0x00010000010101ff,0x00010001ffffff01,0x00010001ffff0100,0x00010001ff000000,0x00010001ff01ffff,0x00010001ff010001,0x00010001ff0101ff,0x00010001ff010100,0x0001000100ffffff,0x0001000100ff0000,0x0001000100ff01ff,0x0001000100ff0101,0x000100010000ff00,0x00010001000000ff,0x0001000100000000,0x0001000100000001,0x00010001000001ff,0x0001000100000101,0x000100010001ffff,0x0001000100010000,0x00010001000101ff,0x0001000101ffffff,0x0001000101ffff01,0x0001000101ff0000,0x0001000101ff0101,0x00010001010000ff,0x0001000101000001,0x00010001010001ff,0x0001000101000100,0x000100010101ffff,0x00010001010100ff,0x0001000101010001,0x0001000101010101,0x000101ffff000001,0x000101ffff000100,0x000101ffff010000,0x000101ff00ffff00,0x000101ff0000ff01,0x000101ff00000000,0x000101ff00000101,0x000101ff0001ff00,0x000101ff00010100,0x000101ff01ff0000,0x000101ff0100ff00,0x000101ff010001ff,0x000101ff01010001,0x00010100ffffff00,0x00010100ffff00ff,0x00010100ff00ffff,0x00010100ff000000,0x00010100ff01ff00,0x00010100ff0100ff,0x00010100ff010001,0x00010100ff010100,0x0001010000ffffff,0x0001010000ffff00,0x0001010000ff0000,0x0001010000ff0001,0x0001010000ff01ff,0x000101000000ff00,0x00010100000000ff,0x0001010000000000,0x0001010000000001,0x0001010000000100,0x000101000001ffff,0x0001010000010000,0x0001010000010101,0x0001010001ffff01,0x0001010001ff00ff,0x0001010001ff0101,0x0001010001000000,0x000101000101ff00,0x00010100010100ff,0x0001010001010000,0x0001010001010100,0x00010101ff00ff00,0x00010101ff000001,0x00010101ff0001ff,0x0001010100ffff00,0x0001010100ff00ff,0x0001010100ff0100,0x000101010000ffff,0x0001010100000000,0x00010101000001ff,0x0001010100000101,0x00010101000100ff,0x0001010100010000,0x0001010100010100,0x0001010101ff0001,0x00010101010000ff,0x00010101010001ff,0x0001010101000101,0x0001010101010001,0x01ffffffffffffff,0x01ffffffffffff01,0x01ffffffffff01ff,0x01ffffffffff0101,0x01ffffffff01ffff,0x01ffffffff01ff01,0x01ffffffff0101ff,0x01ffffffff010101,0x01ffffff00ff0000,0x01ffffff0000ffff,0x01ffffff0000ff00,0x01ffffff000000ff,0x01ffffff00000001,0x01ffffff00000100,0x01ffffff00010000,0x01ffffff01ffffff,0x01ffffff01ffff01,0x01ffffff01ff01ff,0x01ffffff01ff0101,0x01ffffff01000000,0x01ffffff0101ffff,0x01ffffff0101ff01,0x01ffffff010101ff,0x01ffffff01010101,0x01ffff00ffff0000,0x01ffff00ff00ff00,0x01ffff00ff0000ff,0x01ffff00ff000001,0x01ffff00ff000100,0x01ffff00ff010000,0x01ffff0000ffff00,0x01ffff0000ff00ff,0x01ffff0000ff0100,0x01ffff000000ffff,0x01ffff000000ff01,0x01ffff0000000000,0x01ffff0000000001,0x01ffff00000001ff,0x01ffff0000000100,0x01ffff00000100ff,0x01ffff0000010001,0x01ffff0000010100,0x01ffff0001ff0000,0x01ffff0001ff0100,0x01ffff00010000ff,0x01ffff0001000001,0x01ffff0001000100,0x01ffff0001010000,0x01ffff01ffffffff,0x01ffff01ffffff01,0x01ffff01ffff01ff,0x01ffff01ffff0101,0x01ffff01ff000000,0x01ffff01ff01ffff,0x01ffff01ff01ff01,0x01ffff01ff0101ff,0x01ffff01ff010101,0x01ffff010000ff00,0x01ffff01000000ff,0x01ffff0100000100,0x01ffff0100010000,0x01ffff0101ffffff,0x01ffff0101ffff01,0x01ffff0101ff01ff,0x01ffff0101ff0101,0x01ffff0101000000,0x01ffff010101ffff,0x01ffff010101ff01,0x01ffff01010101ff,0x01ffff0101010101,0x01ff00ffff0000ff,0x01ff00ffff000100,0x01ff00ff00ffff00,0x01ff00ff00ff00ff,0x01ff00ff0000ff00,0x01ff00ff00000000,0x01ff00ff00000101,0x01ff00ff0001ff00,0x01ff00ff000100ff,0x01ff00ff00010100,0x01ff00ff010000ff,0x01ff00ff01000100,0x01ff0000ffffff00,0x01ff0000ffff0100,0x01ff0000ff00ff01,0x01ff0000ff000000,0x01ff0000ff000101,0x01ff0000ff010001,0x01ff0000ff010100,0x01ff000000ffffff,0x01ff000000ffff00,0x01ff000000ff0000,0x01ff000000ff01ff,0x01ff00000000ff00,0x01ff0000000000ff,0x01ff000000000000,0x01ff000000000001,0x01ff000000000100,0x01ff000000000101,0x01ff000000010000,0x01ff000000010001,0x01ff0000000101ff,0x01ff000000010101,0x01ff000001ffff00,0x01ff000001ff00ff,0x01ff000001ff0001,0x01ff000001ff0100,0x01ff00000100ffff,0x01ff00000100ff01,0x01ff000001000000,0x01ff0000010001ff,0x01ff000001010001,0x01ff0001ff00ff00,0x01ff0001ff000001,0x01ff0001ff000100,0x01ff0001ff010000,0x01ff000100ffff00,0x01ff000100ff00ff,0x01ff000100ff0100,0x01ff000100ff0101,0x01ff00010000ffff,0x01ff000100000000,0x01ff000100000100,0x01ff000100000101,0x01ff00010001ff00,0x01ff000100010001,0x01ff000100010101,0x01ff000101ff0000,0x01ff00010100ff00,0x01ff000101000101,0x01ff0001010100ff,0x01ff01ffffffffff,0x01ff01ffffffff01,0x01ff01ffffff01ff,0x01ff01ffffff0101,0x01ff01ffff000000,0x01ff01ffff01ffff,0x01ff01ffff01ff01,0x01ff01ffff0101ff,0x01ff01ffff010101,0x01ff01ff00ffff00,0x01ff01ff00ff0000,0x01ff01ff0000ff00,0x01ff01ff000000ff,0x01ff01ff00000100,0x01ff01ff00010000,0x01ff01ff00010100,0x01ff01ff01ffffff,0x01ff01ff01ffff01,0x01ff01ff01ff01ff,0x01ff01ff01ff0101,0x01ff01ff01000000,0x01ff01ff0101ffff,0x01ff01ff0101ff01,0x01ff01ff010101ff,0x01ff01ff01010101,0x01ff0100ffff0000,0x01ff0100ffff0001,0x01ff0100ff00ff00,0x01ff0100ff0000ff,0x01ff0100ff000001,0x01ff0100ff010000,0x01ff010000ffff00,0x01ff010000ff00ff,0x01ff010000ff0001,0x01ff010000ff0100,0x01ff01000000ffff,0x01ff01000000ff01,0x01ff010000000000,0x01ff010000000101,0x01ff01000001ff00,0x01ff0100000100ff,0x01ff010001ff0000,0x01ff010001000001,0x01ff010001000100,0x01ff010001010000,0x01ff0101ffffffff,0x01ff0101ffffff01,0x01ff0101ffff01ff,0x01ff0101ffff0101,0x01ff0101ff000000,0x01ff0101ff01ffff,0x01ff0101ff01ff01,0x01ff0101ff0101ff,0x01ff0101ff010101,0x01ff010100ff0000,0x01ff01010000ff00,0x01ff0101000000ff,0x01ff010100000001,0x01ff010101ffffff,0x01ff010101ffff01,0x01ff010101ff01ff,0x01ff010101ff0101,0x01ff010101000000,0x01ff01010101ffff,0x01ff01010101ff01,0x01ff0101010101ff,0x01ff010101010101,0x0100ffffffff0000,0x0100ffffff00ff00,0x0100ffffff000001,0x0100ffffff0001ff,0x0100ffffff000100,0x0100ffffff010000,0x0100ffff00ffff00,0x0100ffff00ff0001,0x0100ffff00ff0100,0x0100ffff00000000,0x0100ffff000001ff,0x0100ffff00000101,0x0100ffff00010100,0x0100ffff00010101,0x0100ffff01ff0000,0x0100ffff0100ff00,0x0100ffff010000ff,0x0100ffff01000001,0x0100ffff01000100,0x0100ffff01010000,0x0100ff00ffffff00,0x0100ff00ffff00ff,0x0100ff00ffff0001,0x0100ff00ffff0100,0x0100ff00ff00ffff,0x0100ff00ff000000,0x0100ff00ff0001ff,0x0100ff00ff000101,0x0100ff00ff01ff00,0x0100ff00ff0100ff,0x0100ff00ff010001,0x0100ff00ff010100,0x0100ff0000ffffff,0x0100ff0000ff0000,0x0100ff000000ffff,0x0100ff000000ff00,0x0100ff00000000ff,0x0100ff0000000000,0x0100ff0000000001,0x0100ff0000000100,0x0100ff000001ff01,0x0100ff0000010000,0x0100ff0001ff00ff,0x0100ff0001ff0001,0x0100ff000100ff01,0x0100ff0001000000,0x0100ff00010001ff,0x0100ff000101ff00,0x0100ff00010100ff,0x0100ff0001010001,0x0100ff0001010100,0x0100ff01ffff0000,0x0100ff01ff00ff00,0x0100ff01ff0000ff,0x0100ff01ff000100,0x0100ff01ff010000,0x0100ff0100ff00ff,0x0100ff0100ff0001,0x0100ff0100ff0100,0x0100ff010000ffff,0x0100ff010000ff01,0x0100ff0100000000,0x0100ff01000001ff,0x0100ff0100010001,0x0100ff0100010100,0x0100ff0101ff0000,0x0100ff01010000ff,0x0100ff0101000001,0x0100ff0101010100,0x010000ffffffff00,0x010000ffffff00ff,0x010000ffffff0001,0x010000ffff00ffff,0x010000ffff000000,0x010000ffff0001ff,0x010000ffff010001,0x010000ff00ffffff,0x010000ff00ff0101,0x010000ff0000ff00,0x010000ff000000ff,0x010000ff00000000,0x010000ff00000001,0x010000ff000001ff,0x010000ff00000100,0x010000ff0001ffff,0x010000ff0001ff00,0x010000ff0001ff01,0x010000ff00010000,0x010000ff01ff00ff,0x010000ff01ff0001,0x010000ff0100ff01,0x010000ff010000ff,0x010000ff01000000,0x010000ff010001ff,0x010000ff0101ff00,0x010000ff01010100,0x01000000ffffffff,0x01000000ffff0000,0x01000000ffff01ff,0x01000000ffff0101,0x01000000ff00ffff,0x01000000ff00ff00,0x01000000ff0000ff,0x01000000ff000000,0x01000000ff000001,0x01000000ff000100,0x01000000ff01ff00,0x01000000ff010000,0x01000000ff010100,0x01000000ff010101,0x0100000000ffff00,0x0100000000ff00ff,0x0100000000ff0000,0x0100000000ff0001,0x0100000000ff0100,0x010000000000ffff,0x010000000000ff00,0x010000000000ff01,0x01000000000000ff,0x0100000000000000,0x0100000000000001,0x01000000000001ff,0x0100000000000100,0x0100000000000101,0x010000000001ff00,0x01000000000100ff,0x0100000000010000,0x0100000000010001,0x0100000000010100,0x0100000001ffff00,0x0100000001ff0000,0x0100000001ff01ff,0x010000000100ff00,0x010000000100ff01,0x01000000010000ff,0x0100000001000000,0x0100000001000001,0x0100000001000100,0x0100000001000101,0x010000000101ffff,0x010000000101ff01,0x0100000001010000,0x01000000010101ff,0x0100000001010101,0x01000001ffffff00,0x01000001ffff00ff,0x01000001ff00ffff,0x01000001ff000000,0x01000001ff000100,0x01000001ff01ffff,0x01000001ff010001,0x01000001ff010100,0x0100000100ff0000,0x0100000100ff01ff,0x0100000100ff0100,0x010000010000ff00,0x010000010000ff01,0x0100000100000000,0x0100000100000001,0x0100000100000100,0x0100000100010000,0x01000001000101ff,0x0100000101ffff01,0x0100000101ff00ff,0x0100000101ff0100,0x0100000101ff0101,0x010000010100ff01,0x01000001010000ff,0x0100000101000000,0x01000001010100ff,0x0100000101010001,0x0100000101010100,0x010001ffffff0000,0x010001ffff000001,0x010001ffff000100,0x010001ffff010000,0x010001ff00ffff00,0x010001ff00ff0001,0x010001ff0000ffff,0x010001ff0000ff01,0x010001ff00000000,0x010001ff00000001,0x010001ff00000101,0x010001ff000100ff,0x010001ff00010000,0x010001ff01ff0000,0x010001ff0100ff00,0x010001ff01000001,0x010001ff01000100,0x010001ff01010000,0x01000100ffff00ff,0x01000100ffff0001,0x01000100ffff0100,0x01000100ff00ffff,0x01000100ff00ff01,0x01000100ff000000,0x01000100ff0001ff,0x01000100ff000101,0x01000100ff01ffff,0x01000100ff01ff00,0x01000100ff0100ff,0x01000100ff010001,0x0100010000ffffff,0x0100010000ffff01,0x0100010000ff0000,0x0100010000ff01ff,0x0100010000ff0101,0x010001000000ff00,0x01000100000000ff,0x0100010000000000,0x0100010000000001,0x0100010000000100,0x010001000001ff01,0x0100010000010000,0x0100010000010001,0x0100010000010101,0x0100010001ffff00,0x0100010001ff00ff,0x010001000100ffff,0x010001000100ff01,0x0100010001000000,0x0100010001000101,0x010001000101ff00,0x0100010001010001,0x01000101ffff0000,0x01000101ff000000,0x01000101ff010000,0x0100010100ff00ff,0x0100010100ff0001,0x0100010100ff0100,0x010001010000ffff,0x0100010100000000,0x01000101000001ff,0x010001010001ff00,0x0100010101ff0000,0x010001010100ff00,0x01000101010000ff,0x0100010101000000,0x0100010101000001,0x0101ffffffffffff,0x0101ffffffffff01,0x0101ffffffff01ff,0x0101ffffffff0101,0x0101ffffff000000,0x0101ffffff01ffff,0x0101ffffff01ff01,0x0101ffffff0101ff,0x0101ffffff010101,0x0101ffff00ff0000,0x0101ffff0000ff00,0x0101ffff000000ff,0x0101ffff00000001,0x0101ffff00000100,0x0101ffff01ffffff,0x0101ffff01ffff01,0x0101ffff01ff01ff,0x0101ffff01ff0101,0x0101ffff01000000,0x0101ffff0101ffff,0x0101ffff0101ff01,0x0101ffff010101ff,0x0101ffff01010101,0x0101ff00ffff0000,0x0101ff00ffff0100,0x0101ff00ff00ff00,0x0101ff00ff0000ff,0x0101ff00ff000001,0x0101ff00ff000100,0x0101ff00ff000101,0x0101ff0000ff0001,0x0101ff0000ff0100,0x0101ff000000ff00,0x0101ff0000000000,0x0101ff00000001ff,0x0101ff0000000101,0x0101ff000001ff00,0x0101ff00000100ff,0x0101ff0001ff0000,0x0101ff000100ffff,0x0101ff000100ff01,0x0101ff0001000001,0x0101ff0001000100,0x0101ff01ffffff01,0x0101ff01ffff01ff,0x0101ff01ffff0101,0x0101ff01ff00ffff,0x0101ff01ff000100,0x0101ff01ff01ff01,0x0101ff01ff0101ff,0x0101ff01ff010101,0x0101ff0100ff0000,0x0101ff010000ff00,0x0101ff0100000001,0x0101ff0100000100,0x0101ff0100010000,0x0101ff0101ffffff,0x0101ff0101ffff01,0x0101ff0101ff01ff,0x0101ff0101ff0101,0x0101ff0101000000,0x0101ff010101ffff,0x0101ff010101ff01,0x0101ff01010101ff,0x0101ff0101010101,0x010100ffff000100,0x010100ffff010000,0x010100ff00ffff00,0x010100ff00ff00ff,0x010100ff0000ffff,0x010100ff000000ff,0x010100ff00000000,0x010100ff000001ff,0x010100ff00000101,0x010100ff0001ff00,0x010100ff00010000,0x010100ff00010001,0x010100ff000101ff,0x010100ff00010100,0x010100ff01ff0000,0x01010000ffff0001,0x01010000ffff0100,0x01010000ff00ffff,0x01010000ff00ff01,0x01010000ff000000,0x01010000ff0001ff,0x01010000ff010001,0x01010000ff010100,0x0101000000ffff01,0x0101000000ff0000,0x010100000000ff00,0x01010000000000ff,0x0101000000000000,0x0101000000000001,0x0101000000000100,0x0101000000010000,0x0101000000010101,0x0101000001ffff00,0x0101000001ff00ff,0x0101000001ff0000,0x0101000001ff0001,0x0101000001ff0100,0x010100000100ff01,0x0101000001000000,0x01010000010001ff,0x01010001ffff0000,0x01010001ff00ff00,0x01010001ff000001,0x01010001ff000101,0x01010001ff01ff00,0x01010001ff010000,0x0101000100ff00ff,0x0101000100ff0001,0x0101000100ff0101,0x010100010000ff01,0x0101000100000000,0x0101000100000001,0x01010001000001ff,0x010100010001ffff,0x010100010001ff01,0x0101000101ff0001,0x010100010100ffff,0x0101000101000000,0x0101000101000001,0x0101000101000100,0x010100010101ff00,0x01010001010100ff,0x0101000101010001,0x010101ffffffffff,0x010101ffffffff01,0x010101ffffff01ff,0x010101ffffff0101,0x010101ffff01ffff,0x010101ffff01ff01,0x010101ffff0101ff,0x010101ffff010101,0x010101ff0000ff00,0x010101ff000000ff,0x010101ff00000001,0x010101ff00000100,0x010101ff01ffffff,0x010101ff01ffff01,0x010101ff01ff01ff,0x010101ff01ff0101,0x010101ff01000000,0x010101ff0101ffff,0x010101ff0101ff01,0x010101ff010101ff,0x010101ff01010101,0x01010100ffff0000,0x01010100ff0000ff,0x01010100ff000100,0x01010100ff01ff00,0x01010100ff010000,0x0101010000ffff00,0x010101000000ffff,0x0101010000000000,0x0101010000000101,0x010101000001ff00,0x0101010000010001,0x0101010000010100,0x010101000100ffff,0x0101010001000001,0x01010101ffffffff,0x01010101ffffff01,0x01010101ffff01ff,0x01010101ffff0101,0x01010101ff01ffff,0x01010101ff01ff01,0x01010101ff0101ff,0x01010101ff010101,0x010101010000ff00,0x01010101000000ff,0x0101010100000001,0x0101010101ffffff,0x0101010101ffff01,0x0101010101ff01ff,0x0101010101ff0101,0x0101010101000000,0x010101010101ffff,0x010101010101ff01,0x01010101010101ff,0x0101010101010101
};

extern "C" __global__ void __launch_bounds__(128) grim_dot4_iq1s_q81_moe_grouped_bank(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub  = lane & 7;
    const int sb_slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 50;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + sb_slot;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        float s_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            s_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (!sb_valid || j >= active_cols) continue;
            const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 50;
            const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
            const unsigned short qh_ib = ((const unsigned short*)(b_sb + 34))[sub];
            const float dl = d * (2.0f * (float)((qh_ib >> 12) & 7) + 1.0f);
            const float delta = (qh_ib & 0x8000) ? -0.125f : 0.125f;
            const unsigned char* qs = b_sb + 2 + sub * 4;
            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const int gi = (int)qs[l] | ((((int)(qh_ib >> (3 * l)) & 7)) << 8);
                const unsigned long long gv = IQ1S_GRID_BANK[gi];
                sumi = grim_sdot4(a4[2 * l + 0], (int)(uint32_t)gv, sumi);
                sumi = grim_sdot4(a4[2 * l + 1], (int)(uint32_t)(gv >> 32), sumi);
            }
            facc[j] += dl * (d_a * (float)sumi + delta * s_a);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++) atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++) C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_q4k_q81_moe_ptrs(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int top_k, int N, int K, int shared_a)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= top_k || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_q4k = (const unsigned char*)B_ptrs[exp];

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q4k_superblocks = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_bytes = (long long)n_q81_blocks * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;

    const unsigned char* b_col[4];
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q4k + (long long)(col_base + j) * n_q4k_superblocks * GRIM_Q4K_BYTES
                 : nullptr;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = lane; sb < n_q4k_superblocks; sb += 32) {
        const unsigned char* a_sb = a_row + sb * 8 * GRIM_Q8_1_BYTES;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned char* b_sb = b_col[j] + sb * GRIM_Q4K_BYTES;
            const unsigned short* h_ptr = (const unsigned short*)b_sb;
            float d    = fp16_to_float_device(h_ptr[0]);
            float dmin = fp16_to_float_device(h_ptr[1]);
            const unsigned char* scales = b_sb + 4;
            const unsigned char* qs     = b_sb + 16;

            #pragma unroll
            for (int is = 0; is < 8; ++is) {
                const unsigned char* a_blk = a_sb + is * GRIM_Q8_1_BYTES;
                float d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
                const signed char* a_codes = (const signed char*)(a_blk + 4);

                unsigned char sc, m;
                if (is < 4) {
                    sc = scales[is] & 63;
                    m  = scales[is + 4] & 63;
                } else {
                    sc = (scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4);
                    m  = (scales[is + 4] >> 4)  | ((scales[is] >> 6) << 4);
                }

                int group = is / 2;
                int half  = is % 2;
                const unsigned char* qs_sub = qs + group * 32;
                int pos_dot = 0;
                #pragma unroll
                for (int e = 0; e < 32; e += 4) {
                    int a4;
                    __builtin_memcpy(&a4, a_codes + e, 4);
                    unsigned qw4;
                    __builtin_memcpy(&qw4, qs_sub + e, 4);
                    int q4 = (int)(half ? ((qw4 >> 4) & 0x0F0F0F0Fu)
                                        : (qw4 & 0x0F0F0F0Fu));
                    pos_dot = grim_sdot4(a4, q4, pos_dot);
                }
                facc[j] += d * (float)sc * ((float)pos_dot * d_a) - dmin * (float)m * sum_a;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

extern "C" __global__ void grim_dot4_moe_rows_reduce_w_f32(
    const float* __restrict__ rows,
    const float* __restrict__ wts,
    float* __restrict__ out,
    int hidden,
    int nrows,
    float scale)
{
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hidden) return;
    const int tok = blockIdx.y;
    const float* w_row = wts + (long long)tok * nrows;
    const float* r_base = rows + (long long)tok * nrows * hidden;
    // Positive scale = renormalize top-k weights (`norm_topk_prob = true`);
    // negative scale = unnormalized (`-scale`).
    float inv;
    if (scale < 0.0f) {
        inv = -scale;
    } else {
        float wsum = 0.0f;
        for (int r = 0; r < nrows; ++r) wsum += w_row[r];
        inv = (wsum > 0.0f) ? (scale / wsum) : 0.0f;
    }
    float acc = 0.0f;
    for (int r = 0; r < nrows; ++r) {
        acc += (w_row[r] * inv) * r_base[(long long)r * hidden + h];
    }
    out[(long long)tok * hidden + h] = acc;
}
"#;
