//! IceRaven: the persistent, pair-count-adaptive form of the corvid MoE
//! dispatch (owner idea 2026-12-17, borrowed from basalt's `moe_tile.cu`).
//!
//! Base: `grim_moe_fused_dispatch_whiteraven` (kernels/charon.rs) - one block
//! per (token, expert) pair over blocked-FP8 expert banks, four waves, each
//! wave owning whole groups of four N tiles. That kernel's grid is
//! `num_pairs` blocks and its wave count is fixed, so at a prefill pair
//! count it launches tens of thousands of short blocks, and at a decode pair
//! count it leaves the card half empty.
//!
//! What this keeps from basalt (same ideas, not its code):
//! - **persistent grid**: the grid is capped at one block per CU and each
//!   block walks pairs with a grid stride, instead of one block per pair.
//! - **pair-count-adaptive config**: the wave count comes from the pair count
//!   (`ice_raven_waves`).
//!
//! On top of that, the kernel is built along the grim-kernel optimization
//! ladder: A fragments are read straight from the encoded act row (a
//! broadcast LDS read with leading dimension 0 - no per-K-step staging write
//! and no wave barrier), the epilogues are register-only (C row 0 is
//! accumulator element 0 on lanes 0..15), and the B fragments are prefetched
//! one K step ahead through a double-buffered walked-pointer pipeline.
//!
//! The math is the base's, unchanged, so `pair_out` is bitwise equal to the
//! base kernel's for every pair - that is the parity gate in
//! `tests/ice_raven_parity.rs`, with a mutation proof that it can fail.

/// Pair-count-adaptive wave count, measured 2026-12-18 on gfx1201 at the
/// Qwen4 MoE shape (hidden 2048, inter 512, 256 experts, top-8):
///
/// - 8 waves is best while the pairs alone cannot fill the card: it splits
///   each pair's 8 gate groups one per wave, and 8 pairs x 8 waves is one
///   wave per CU. Pair sweep (vs the per-pair base): 3.88x at 8 pairs, 7.26x
///   at 64, 2.89x at 512, tie at 2048, slight loss at 8192.
/// - 2 waves wins once there are enough pairs to fill the machine
///   (layer bench at 2048 pairs: 1.77x grouped with 2 waves vs 1.11x with 8).
///
/// Crossover between 512 and 2048 pairs; 1024 is the conservative split.
pub fn ice_raven_waves(num_pairs: usize) -> usize {
    if num_pairs <= 1024 { 8 } else { 2 }
}

pub const ICE_RAVEN_KERNEL_SOURCE: &str = r#"
// --- IceRaven: persistent, pair-count-adaptive corvid MoE dispatch ----------
// Fork of grim_moe_fused_dispatch_whiteraven (above) - same math, same
// accumulation order per output element; only the work mapping changed:
//   grid = min(num_pairs, blocks the CUs can hold), blocks stride over pairs.
//   nwaves comes from blockDim (pair-count-adaptive).
// Declared after the WhiteRaven kernel so it reuses its helpers and includes.
// Techniques, each from the grim-kernel ladder (bitwise gate:
// tests/ice_raven_parity.rs):
//  - L4 pipeline: B fragments are loaded one K step ahead into a second
//    register buffer, so the global loads overlap the WMMAs that consume the
//    previous step instead of stalling on them.
//  - L2/L3: no per-K-step LDS staging of A. The A operand of a 16x16 tile whose
//    only live row is row 0 is read directly from the encoded act row as a
//    broadcast (every lane of a half reads the same 8 bytes); rows 1..15 hold
//    the same codes instead of zeros, which only perturbs C rows nobody reads.
//    That removes one LDS write + two wave barriers per K step.
//  - L5 fused epilogue: C row 0 lives in accumulator element 0 of lanes 0..15
//    (`acc[j] = C[8*(tid>>4)+j][tid&15]`), so the SiLU combine and the pair
//    write happen in registers - no store_matrix_sync round trip and no
//    barrier per N tile.
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void grim_ice_raven_moe_dispatch(
    const float* __restrict__ activations,       // [batch, hidden]
    const unsigned char* __restrict__ gate_blob, // expert-strided blocked FP8
    const unsigned char* __restrict__ up_blob,
    const unsigned char* __restrict__ down_blob,
    const unsigned int* __restrict__ router_tokens,   // [num_pairs]
    const unsigned int* __restrict__ router_experts,  // [num_pairs]
    const float* __restrict__ router_weights,         // [num_pairs] (caller's reduce)
    float* __restrict__ pair_out,                     // [num_pairs, hidden]
    int hidden, int inter, int num_pairs,
    unsigned long long gate_stride,   // bytes per expert in gate/up blobs
    unsigned long long down_stride)   // bytes per expert in down blob
{
    using namespace rocwmma;
    if ((hidden & 15) || (inter & 15)) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;               // K half inside the A fragment
    const int nwaves = blockDim.x >> 5;
    (void)router_weights;

    extern __shared__ __align__(16) unsigned char ira2_smem[];
    unsigned char* s_xc = ira2_smem;                        // hidden: act codes
    float* s_act = (float*)(s_xc + hidden);                 // inter
    unsigned char* s_bc = (unsigned char*)(s_act + inter);  // inter: act codes

    const int hb = hidden / 16;  // K steps for gate/up
    const int ib = inter / 16;   // K steps for down

    for (int pair = blockIdx.x; pair < num_pairs; pair += gridDim.x) {
        __syncthreads();
        const int tok = (int)router_tokens[pair];
        const int exp = (int)router_experts[pair];
        const float* a = activations + (unsigned long long)tok * hidden;
        const unsigned char* gb = gate_blob + (unsigned long long)exp * gate_stride;
        const unsigned char* ub = up_blob   + (unsigned long long)exp * gate_stride;
        const unsigned char* db = down_blob + (unsigned long long)exp * down_stride;

        for (int i = tid; i < hidden; i += blockDim.x) s_xc[i] = grim_wr_f32_to_fp8(a[i]);
        __syncthreads();
        const unsigned int* xw = (const unsigned int*)s_xc;

        // gate|up: N = inter, K = hidden, interleaved (shared A fragments).
        {
            const int full_groups = inter / 64;   // tiles 4t..4t+3 all in range
            for (int grp = wave; grp < full_groups; grp += nwaves) {
                fragment<accumulator, 16, 16, 16, float> ag[4];
                fragment<accumulator, 16, 16, 16, float> au[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    fill_fragment(ag[t], 0.0f);
                    fill_fragment(au[t], 0.0f);
                }
                // F[0] = fragments of the current K step, F[1] = next step's.
                fragment<matrix_b, 16, 16, 16, float8_t, col_major> Fg[2][4], Fu[2][4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const unsigned long long off = (unsigned long long)(grp * 4 + t) * hb * 256;
                    load_matrix_sync(Fg[0][t], (const float8_t*)(gb + off), 16);
                    load_matrix_sync(Fu[0][t], (const float8_t*)(ub + off), 16);
                }
                int kb = 0;
                for (; kb + 1 < hb; kb += 2) {
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)(xw + kb * 4), 0);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const unsigned long long off =
                            (unsigned long long)(grp * 4 + t) * hb * 256 + (unsigned long long)(kb + 1) * 256;
                        load_matrix_sync(Fg[1][t], (const float8_t*)(gb + off), 16);
                        load_matrix_sync(Fu[1][t], (const float8_t*)(ub + off), 16);
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        mma_sync(ag[t], fa, Fg[0][t], ag[t]);
                        mma_sync(au[t], fa, Fu[0][t], au[t]);
                    }
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fb2;
                    load_matrix_sync(fb2, (const float8_t*)(xw + (kb + 1) * 4), 0);
                    if (kb + 2 < hb) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const unsigned long long off =
                                (unsigned long long)(grp * 4 + t) * hb * 256 + (unsigned long long)(kb + 2) * 256;
                            load_matrix_sync(Fg[0][t], (const float8_t*)(gb + off), 16);
                            load_matrix_sync(Fu[0][t], (const float8_t*)(ub + off), 16);
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        mma_sync(ag[t], fb2, Fg[1][t], ag[t]);
                        mma_sync(au[t], fb2, Fu[1][t], au[t]);
                    }
                }
                if (kb < hb) {   // odd K-step count: the last step sits in F[0]
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)(xw + kb * 4), 0);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        mma_sync(ag[t], fa, Fg[0][t], ag[t]);
                        mma_sync(au[t], fa, Fu[0][t], au[t]);
                    }
                }
                // C row 0 = accumulator element 0 on lanes 0..15.
                if (lane < 16) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float gv = ag[t][0];
                        s_act[(grp * 4 + t) * 16 + lane] = (gv / (1.0f + expf(-gv))) * au[t][0];
                    }
                }
            }
            // Tail group (inter % 64): the v1 guarded path, one wave.
            if (inter % 64 && wave == (full_groups % nwaves)) {
                const int grp = full_groups;
                fragment<accumulator, 16, 16, 16, float> ag[4];
                fragment<accumulator, 16, 16, 16, float> au[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    fill_fragment(ag[t], 0.0f);
                    fill_fragment(au[t], 0.0f);
                }
                for (int kb = 0; kb < hb; ++kb) {
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)(xw + kb * 4), 0);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int nt = grp * 4 + t;
                        if (nt * 16 >= inter) continue;
                        fragment<matrix_b, 16, 16, 16, float8_t, col_major> fb;
                        load_matrix_sync(fb, (const float8_t*)(gb + (unsigned long long)nt * hb * 256 + kb * 256), 16);
                        mma_sync(ag[t], fa, fb, ag[t]);
                        load_matrix_sync(fb, (const float8_t*)(ub + (unsigned long long)nt * hb * 256 + kb * 256), 16);
                        mma_sync(au[t], fa, fb, au[t]);
                    }
                }
                if (lane < 16) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int nt = grp * 4 + t;
                        if (nt * 16 >= inter) continue;
                        const float gv = ag[t][0];
                        s_act[nt * 16 + lane] = (gv / (1.0f + expf(-gv))) * au[t][0];
                    }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < inter; i += blockDim.x) s_bc[i] = grim_wr_f32_to_fp8(s_act[i]);
        __syncthreads();
        const unsigned int* xb = (const unsigned int*)s_bc;

        // down: N = hidden, K = inter.
        {
            const int full_groups = hidden / 64;
            for (int grp = wave; grp < full_groups; grp += nwaves) {
                fragment<accumulator, 16, 16, 16, float> acc[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) fill_fragment(acc[t], 0.0f);
                fragment<matrix_b, 16, 16, 16, float8_t, col_major> F[2][4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const unsigned long long off = (unsigned long long)(grp * 4 + t) * ib * 256;
                    load_matrix_sync(F[0][t], (const float8_t*)(db + off), 16);
                }
                int kb = 0;
                for (; kb + 1 < ib; kb += 2) {
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)(xb + kb * 4), 0);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const unsigned long long off =
                            (unsigned long long)(grp * 4 + t) * ib * 256 + (unsigned long long)(kb + 1) * 256;
                        load_matrix_sync(F[1][t], (const float8_t*)(db + off), 16);
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) mma_sync(acc[t], fa, F[0][t], acc[t]);
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fb2;
                    load_matrix_sync(fb2, (const float8_t*)(xb + (kb + 1) * 4), 0);
                    if (kb + 2 < ib) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const unsigned long long off =
                                (unsigned long long)(grp * 4 + t) * ib * 256 + (unsigned long long)(kb + 2) * 256;
                            load_matrix_sync(F[0][t], (const float8_t*)(db + off), 16);
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) mma_sync(acc[t], fb2, F[1][t], acc[t]);
                }
                if (kb < ib) {
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)(xb + kb * 4), 0);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) mma_sync(acc[t], fa, F[0][t], acc[t]);
                }
                if (lane < 16) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        pair_out[(unsigned long long)pair * hidden + (grp * 4 + t) * 16 + lane] = acc[t][0];
                    }
                }
            }
            if (hidden % 64 && wave == (full_groups % nwaves)) {
                const int grp = full_groups;
                fragment<accumulator, 16, 16, 16, float> acc[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) fill_fragment(acc[t], 0.0f);
                for (int kb = 0; kb < ib; ++kb) {
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)(xb + kb * 4), 0);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int nt = grp * 4 + t;
                        if (nt * 16 >= hidden) continue;
                        fragment<matrix_b, 16, 16, 16, float8_t, col_major> fb;
                        load_matrix_sync(fb, (const float8_t*)(db + (unsigned long long)nt * ib * 256 + kb * 256), 16);
                        mma_sync(acc[t], fa, fb, acc[t]);
                    }
                }
                if (lane < 16) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int nt = grp * 4 + t;
                        if (nt * 16 >= hidden) continue;
                        pair_out[(unsigned long long)pair * hidden + nt * 16 + lane] = acc[t][0];
                    }
                }
            }
        }
    }
}
#endif // gfx1200/gfx1201

// --- IceRaven IU4: WhiteCrow's u4-group weights through V_WMMA_IU4 -----------
// Same persistent, pair-striding dispatch as v2, but the weights and the
// activation are WhiteCrow's affine u4 (128-value group: 64 code bytes, bf16
// scale, u8 zero) consumed by V_WMMA_I32_16X16X32_IU4. That is half the weight
// bytes of the blocked-FP8 base (u4 + 1.5 bits/128 of side info vs 1 B/weight),
// which is what makes the FP8 resident banks a memory problem and this one not.
//
// The exact-expression contract (host oracle gate in tests/ice_raven_parity.rs):
//   C[r][c] = sum_g da[r,g] * db[c,g] * ( dot(a_g, b_g) - z[c,g] * sum_a[r,g] )
// with a_g the signed u4 activation codes, b_g the unsigned u4 weight codes,
// da/db the per-group scales and z the per-group zero. The i32 WMMA is exact,
// so the only rounding is the f32 scale accumulation, same as WhiteCrowX.
//
// Only C row 0 is live (one activation row per pair), and on gfx12 it lives in
// accumulator element 0 of lanes 0..15 - so the f32 correction needs one
// element per tile, not eight, and no shuffles: one row means one da and one
// sa for the whole wave.
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef int grim_iu4_v2i __attribute__((ext_vector_type(2)));
typedef int grim_iu4_v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float grim_iu4_bf16(unsigned short v) {
    return __int_as_float(((unsigned int)v) << 16);
}

// In-kernel u4 activation quantizer for one 128-group: bit-identical to
// grim_quantize_u4_group128 (same max, same d = max/7 with the 1e-9 guard,
// same clamp(-8, 7) rounding, LSB-first packing, same integer sum).
__device__ __forceinline__ void grim_iu4_quant_group(
    const float* __restrict__ src,
    unsigned int* __restrict__ codes,
    float* __restrict__ scale,
    int* __restrict__ sum)
{
    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < 128; ++e) amax = fmaxf(amax, fabsf(src[e]));
    const float d = amax / 7.0f;
    const float inv = (amax > 1e-9f) ? (7.0f / amax) : 0.0f;
    int s = 0;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        unsigned int word = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int q = (int)fminf(fmaxf(__builtin_roundf(src[w * 8 + e] * inv), -8.0f), 7.0f);
            s += q;
            word |= ((unsigned int)q & 0xFu) << (4 * e);
        }
        codes[w] = word;
    }
    *scale = d;
    *sum = s;
}

extern "C" __global__ void grim_ice_raven_moe_dispatch_iu4(
    const float* __restrict__ activations,       // [batch, hidden]
    const unsigned char* __restrict__ gate_blob, // framed WhiteCrow, expert-strided
    const unsigned char* __restrict__ up_blob,
    const unsigned char* __restrict__ down_blob,
    const unsigned int* __restrict__ router_tokens,   // [num_pairs]
    const unsigned int* __restrict__ router_experts,  // [num_pairs]
    const float* __restrict__ router_weights,         // [num_pairs] (caller's reduce)
    float* __restrict__ pair_out,                     // [num_pairs, hidden]
    int hidden, int inter, int num_pairs,
    unsigned long long gate_stride,   // bytes per expert in gate/up blobs
    unsigned long long down_stride)   // bytes per expert in down blob
{
    if ((hidden & 127) || (inter & 127)) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int axis = lane & 15;
    const int nwaves = blockDim.x >> 5;
    (void)router_weights;

    extern __shared__ __align__(16) unsigned char ira4_smem[];
    const int hg = hidden / 128;   // act groups for gate/up
    const int ig = inter / 128;    // act groups for down
    const int hw = hidden / 8;     // weight words per column, gate/up
    const int iw = inter / 8;      // weight words per column, down

    unsigned int* s_ac = (unsigned int*)ira4_smem;          // hg * 16
    float* s_as = (float*)(s_ac + hg * 16);                  // hg
    int* s_asu = (int*)(s_as + hg);                          // hg
    float* s_act = (float*)(s_asu + hg);                     // inter
    unsigned int* s_bc = (unsigned int*)(s_act + inter);     // ig * 16
    float* s_bs = (float*)(s_bc + ig * 16);                  // ig
    int* s_bsu = (int*)(s_bs + ig);                          // ig

    for (int pair = blockIdx.x; pair < num_pairs; pair += gridDim.x) {
        __syncthreads();
        const int tok = (int)router_tokens[pair];
        const int exp = (int)router_experts[pair];
        const float* a = activations + (unsigned long long)tok * hidden;
        const unsigned char* gb = gate_blob + (unsigned long long)exp * gate_stride;
        const unsigned char* ub = up_blob   + (unsigned long long)exp * gate_stride;
        const unsigned char* db = down_blob + (unsigned long long)exp * down_stride;
        // Per-expert segment layout: [u64][qw][u64][sc bf16][u64][zr u8].
        const unsigned int* g_qw = (const unsigned int*)(gb + 8);
        const unsigned short* g_sc = (const unsigned short*)(gb + 8 + (unsigned long long)inter * hw * 4 + 8);
        const unsigned char* g_zr = gb + 8 + (unsigned long long)inter * hw * 4 + 8 + (unsigned long long)inter * hg * 2 + 8;
        const unsigned int* u_qw = (const unsigned int*)(ub + 8);
        const unsigned short* u_sc = (const unsigned short*)(ub + 8 + (unsigned long long)inter * hw * 4 + 8);
        const unsigned char* u_zr = ub + 8 + (unsigned long long)inter * hw * 4 + 8 + (unsigned long long)inter * hg * 2 + 8;
        const unsigned int* d_qw = (const unsigned int*)(db + 8);
        const unsigned short* d_sc = (const unsigned short*)(db + 8 + (unsigned long long)hidden * iw * 4 + 8);
        const unsigned char* d_zr = db + 8 + (unsigned long long)hidden * iw * 4 + 8 + (unsigned long long)hidden * ig * 2 + 8;

        // Encode the act row to u4 groups once per pair.
        for (int g = tid; g < hg; g += blockDim.x)
            grim_iu4_quant_group(a + g * 128, s_ac + g * 16, s_as + g, s_asu + g);
        __syncthreads();

        // gate|up: N = inter, K = hidden, interleaved (shared A fragment).
        {
            const int groups = inter / 64;
            for (int grp = wave; grp < groups; grp += nwaves) {
                const unsigned int* gq[4];
                const unsigned int* uq[4];
                const unsigned short* gs[4];
                const unsigned char* gz[4];
                const unsigned short* us[4];
                const unsigned char* uz[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int col = grp * 64 + t * 16 + axis;
                    gq[t] = g_qw + (unsigned long long)col * hw;
                    uq[t] = u_qw + (unsigned long long)col * hw;
                    gs[t] = g_sc + (unsigned long long)col * hg;
                    gz[t] = g_zr + (unsigned long long)col * hg;
                    us[t] = u_sc + (unsigned long long)col * hg;
                    uz[t] = u_zr + (unsigned long long)col * hg;
                }
                grim_iu4_v8i ag[4], au[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { ag[t][j] = 0; au[t][j] = 0; }
                }
                float fg[4], fu[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) { fg[t] = 0.0f; fu[t] = 0.0f; }
                // Flat walked pipeline over the hg*4 K=32 fragment steps: the
                // word offset of a lane's B fragment advances by exactly 4
                // words every step (4 within a group, then the next group's
                // base is 16 words on), so one prefetch register pair per
                // tile/projection covers the next step.
                const int total = hg * 4;
                const unsigned int* xp = s_ac;
                const float* dap = s_as;
                const int* sap = s_asu;
                grim_iu4_v2i Pg[4], Pu[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    Pg[t].x = gq[t][half * 2]; Pg[t].y = gq[t][half * 2 + 1];
                    Pu[t].x = uq[t][half * 2]; Pu[t].y = uq[t][half * 2 + 1];
                }
                for (int kk = 0; kk < total; kk += 2) {
                    grim_iu4_v2i af;
                    af.x = xp[half * 2]; af.y = xp[half * 2 + 1];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        ag[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                            true, af, false, Pg[t], ag[t], false);
                        au[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                            true, af, false, Pu[t], au[t], false);
                    }
                    xp += 4;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        gq[t] += 4; uq[t] += 4;
                        Pg[t].x = gq[t][half * 2]; Pg[t].y = gq[t][half * 2 + 1];
                        Pu[t].x = uq[t][half * 2]; Pu[t].y = uq[t][half * 2 + 1];
                    }
                    af.x = xp[half * 2]; af.y = xp[half * 2 + 1];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        ag[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                            true, af, false, Pg[t], ag[t], false);
                        au[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                            true, af, false, Pu[t], au[t], false);
                    }
                    xp += 4;
                    // Group boundary: correct with this group's scales/zero
                    // and restart accumulator element 0 (the only element read).
                    if ((kk & 3) == 2) {
                        const float da = *dap;
                        const float sa = (float)*sap;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const float dg = grim_iu4_bf16(*gs[t]);
                            const float zgt = (float)*gz[t];
                            const float du = grim_iu4_bf16(*us[t]);
                            const float zut = (float)*uz[t];
                            fg[t] += da * dg * ((float)ag[t][0] - zgt * sa);
                            fu[t] += da * du * ((float)au[t][0] - zut * sa);
                            ag[t][0] = 0; au[t][0] = 0;
                            gs[t]++; gz[t]++; us[t]++; uz[t]++;
                        }
                        ++dap; ++sap;
                    }
                    if (kk + 2 < total) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            gq[t] += 4; uq[t] += 4;
                            Pg[t].x = gq[t][half * 2]; Pg[t].y = gq[t][half * 2 + 1];
                            Pu[t].x = uq[t][half * 2]; Pu[t].y = uq[t][half * 2 + 1];
                        }
                    }
                }
                if (lane < 16) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float gv = fg[t];
                        s_act[(grp * 4 + t) * 16 + lane] = (gv / (1.0f + expf(-gv))) * fu[t];
                    }
                }
            }
        }
        __syncthreads();
        for (int g = tid; g < ig; g += blockDim.x)
            grim_iu4_quant_group(s_act + g * 128, s_bc + g * 16, s_bs + g, s_bsu + g);
        __syncthreads();

        // down: N = hidden, K = inter.
        {
            const int groups = hidden / 64;
            for (int grp = wave; grp < groups; grp += nwaves) {
                const unsigned int* dq[4];
                const unsigned short* ds[4];
                const unsigned char* dz[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int col = grp * 64 + t * 16 + axis;
                    dq[t] = d_qw + (unsigned long long)col * iw;
                    ds[t] = d_sc + (unsigned long long)col * ig;
                    dz[t] = d_zr + (unsigned long long)col * ig;
                }
                grim_iu4_v8i acc[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[t][j] = 0;
                float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int total = ig * 4;
                const unsigned int* xp = s_bc;
                const float* dap = s_bs;
                const int* sap = s_bsu;
                grim_iu4_v2i P[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    P[t].x = dq[t][half * 2]; P[t].y = dq[t][half * 2 + 1];
                }
                for (int kk = 0; kk < total; kk += 2) {
                    grim_iu4_v2i af;
                    af.x = xp[half * 2]; af.y = xp[half * 2 + 1];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        acc[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                            true, af, false, P[t], acc[t], false);
                    xp += 4;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        dq[t] += 4;
                        P[t].x = dq[t][half * 2]; P[t].y = dq[t][half * 2 + 1];
                    }
                    af.x = xp[half * 2]; af.y = xp[half * 2 + 1];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        acc[t] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                            true, af, false, P[t], acc[t], false);
                    xp += 4;
                    if ((kk & 3) == 2) {
                        const float da = *dap;
                        const float sa = (float)*sap;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const float dd = grim_iu4_bf16(*ds[t]);
                            const float zd = (float)*dz[t];
                            facc[t] += da * dd * ((float)acc[t][0] - zd * sa);
                            acc[t][0] = 0;
                            ds[t]++; dz[t]++;
                        }
                        ++dap; ++sap;
                    }
                    if (kk + 2 < total) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            dq[t] += 4;
                            P[t].x = dq[t][half * 2]; P[t].y = dq[t][half * 2 + 1];
                        }
                    }
                }
                if (lane < 16) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        pair_out[(unsigned long long)pair * hidden + (grp * 4 + t) * 16 + lane] = facc[t];
                    }
                }
            }
        }
    }
}
#endif // gfx1200/gfx1201
"#;

use std::ffi::c_void;

use grim_tensor::error::{Error, Result};

use crate::device::handles::HipDim3;
use crate::device::roc_device::RocmDevice;
use crate::device::util::arg;
use crate::memory::storage::RocmStorage;

impl RocmDevice {
    /// IceRaven: the persistent, pair-count-adaptive corvid MoE dispatch.
    ///
    /// Same arguments and same `pair_out` contract as
    /// `moe_fused_dispatch_whiteraven_into`: unweighted per-pair rows
    /// `[num_pairs, hidden]`, the caller applies the routing weight.
    /// The grid is capped at one block per CU and `nwaves` adapts to the pair
    /// count (`ice_raven_waves`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ice_raven_moe_dispatch(
        &self,
        activations: &RocmStorage,
        gate_blob: &RocmStorage,
        up_blob: &RocmStorage,
        down_blob: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        pair_out: &RocmStorage,
        hidden: usize,
        inter: usize,
        gate_stride: u64,
        down_stride: u64,
    ) -> Result<*mut c_void> {
        use crate::quantization::{GcnArch, gcn_arch};
        if !matches!(gcn_arch(self.gcn_arch()), GcnArch::RDNA4) {
            return Err(Error::Backend(format!(
                "ice raven: FP8 WMMA needs gfx1200/gfx1201, got {}",
                self.gcn_arch()
            )));
        }
        if hidden % 16 != 0 || inter % 16 != 0 {
            return Err(Error::Backend(format!(
                "ice raven: hidden={hidden} inter={inter} must be multiples of 16"
            )));
        }
        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        // One IceRaven: the pipelined, register-epilogue kernel. `nwaves`
        // adapts to the pair count (`ice_raven_waves`).
        let nwaves = ice_raven_waves(num_pairs);
        let smem = hidden            // x codes
            + inter * 4              // act f32
            + inter; // act fp8
        let kernel = "grim_ice_raven_moe_dispatch";
        // Persistent grid: every block the CUs can hold resident, never more
        // blocks than pairs. The LDS per CU is 64 KiB on RDNA (the spec has no
        // field for it) and a CU holds at most 2048 threads.
        let spec = self.hardware_spec();
        let threads = (nwaves * 32).max(1);
        let blocks_per_cu = ((64 * 1024) / smem.max(1))
            .min(2048 / threads)
            .clamp(1, 16);
        let resident = (spec.cu_count.max(1) as usize) * blocks_per_cu;
        let grid = num_pairs.min(resident);
        let mut a = activations.device_ptr_checked()? as *mut c_void;
        let mut gw = gate_blob.device_ptr_checked()? as *mut c_void;
        let mut uw = up_blob.device_ptr_checked()? as *mut c_void;
        let mut dw = down_blob.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = pair_out.device_ptr_checked()? as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut gs = gate_stride;
        let mut ds = down_stride;
        self.launch_compute_kernel_with_solution(
            kernel,
            HipDim3::new(grid as u32, 1, 1),
            HipDim3::new((nwaves * 32) as u32, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut gs),
                arg(&mut ds),
            ],
            None,
            smem,
        )
    }

    /// IceRaven IU4: the persistent dispatch over WhiteCrow u4-group banks
    /// (`grim_ice_raven_moe_dispatch_iu4`). Same `pair_out` contract as
    /// [`Self::launch_ice_raven_moe_dispatch`]; blobs are the framed WhiteCrow
    /// per-expert layout `[u64][qw u32][u64][sc bf16][u64][zr u8]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ice_raven_iu4_moe_dispatch(
        &self,
        activations: &RocmStorage,
        gate_blob: &RocmStorage,
        up_blob: &RocmStorage,
        down_blob: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        pair_out: &RocmStorage,
        hidden: usize,
        inter: usize,
        gate_stride: u64,
        down_stride: u64,
    ) -> Result<*mut c_void> {
        use crate::quantization::{GcnArch, gcn_arch};
        if !matches!(gcn_arch(self.gcn_arch()), GcnArch::RDNA4) {
            return Err(Error::Backend(format!(
                "ice raven iu4: IU4 WMMA needs gfx1200/gfx1201, got {}",
                self.gcn_arch()
            )));
        }
        if hidden % 128 != 0 || inter % 128 != 0 {
            return Err(Error::Backend(format!(
                "ice raven iu4: hidden={hidden} inter={inter} must be multiples of 128 (u4 group)"
            )));
        }
        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        let nwaves = ice_raven_waves(num_pairs);
        let hg = hidden / 128;
        let ig = inter / 128;
        let smem = hg * 16 * 4   // act codes u32
            + hg * 4            // act scales f32
            + hg * 4            // act sums i32
            + inter * 4         // act f32
            + ig * 16 * 4       // down act codes
            + ig * 4            // down act scales
            + ig * 4; // down act sums
        let spec = self.hardware_spec();
        let threads = (nwaves * 32).max(1);
        let blocks_per_cu = ((64 * 1024) / smem.max(1))
            .min(2048 / threads)
            .clamp(1, 16);
        let resident = (spec.cu_count.max(1) as usize) * blocks_per_cu;
        let grid = num_pairs.min(resident);
        let mut a = activations.device_ptr_checked()? as *mut c_void;
        let mut gw = gate_blob.device_ptr_checked()? as *mut c_void;
        let mut uw = up_blob.device_ptr_checked()? as *mut c_void;
        let mut dw = down_blob.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = pair_out.device_ptr_checked()? as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut gs = gate_stride;
        let mut ds = down_stride;
        self.launch_compute_kernel_with_solution(
            "grim_ice_raven_moe_dispatch_iu4",
            HipDim3::new(grid as u32, 1, 1),
            HipDim3::new((nwaves * 32) as u32, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut gs),
                arg(&mut ds),
            ],
            None,
            smem,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::ice_raven_waves;

    #[test]
    fn waves_adapt_to_the_pair_count() {
        assert_eq!(ice_raven_waves(1), 8);
        assert_eq!(ice_raven_waves(1024), 8);
        assert_eq!(ice_raven_waves(1025), 2);
        assert_eq!(ice_raven_waves(16384), 2);
    }
}
