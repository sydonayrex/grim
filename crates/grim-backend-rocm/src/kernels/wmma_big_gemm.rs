//! 64x64x32 fused-dequant WMMA GEMM for Q4_K — large-M prefill.
//!
//! Why (measured, 2026-10-08): the shipped 16-row-tile WMMA path re-reads the
//! whole weight set ceil(M/16) times — 254 passes for a 4K prompt, 1.4 TB of
//! weight traffic at ~26 GB/s effective = ~47 s of GEMM. A 64-row tile cuts
//! that to 64 passes (~4x). A 128-row tile would cut it 8x but needs 16
//! accumulator fragments per thread (128 VGPRs of C alone); measured as the
//! follow-up, not the first cut.
//!
//! Structure from FlyDSL `kernels/gemm/rdna_f16_gemm.py` (written for gfx120x,
//! this card): double-buffered LDS ping-pong, `a_k_pad=8` bank-conflict
//! padding, wave-partitioned tile. Differences: 64x64 tile (not 128x128) and
//! the B-tile LDS fill is the Q4_K DEQUANT FUSED — packed bytes are read with
//! run-contiguous wide loads (the eight qs bytes of an 8-weight call are one
//! contiguous 8-byte run sharing one 6-bit scale pair, so two 4-byte loads
//! replace ~10 scalar 1-byte loads; each lane serves a different run of the
//! same column, so a warp reads 4 contiguous 32-byte runs).
//!
//! Geometry: `grid = (ceil(N/64), ceil(M/64))`, `block = 128` threads = 4
//! waves in a 2x2 layout. Wave (wm, wn) owns the 32x32 output quadrant at
//! rows [32*wm, +32) x cols [32*wn, +32): 2 M-frags x 2 N-frags x 2 K-halves
//! per 32-wide K step = 8 MMAs/wave/step, 32 per block-step. RDNA4 WMMA is
//! wave32 + 16x16x16 only (rocWMMA config.hpp static_asserts) — respected.
//!
//! Requires K % 32 == 0 (dispatch gates K % 256 == 0 for Q4_K, so every
//! 256-weight block is whole). Partial M/N tiles are masked: A rows >= M and
//! columns >= N are zero-filled, and the C store guards `row < M && col < N`.

/// Kernel source template. Two geometries ship from it:
/// 64x64/128thr (`grim_wmma_big_q4k`) and 128x64/256thr (`grim_wmma_big128_q4k`).
/// BM=128 halves the weight passes again (prefill is weight-traffic-bound);
/// BN stays 64 because the C quadrant staging is what would blow the 64 KB
/// LDS/workgroup budget at 128x128 (sA 20 KB + sB 10 KB + 8 quadrants 32 KB
/// = 62 KB for 128x64; 104 KB for 128x128 — does not fit).
pub const TEMPLATE: &str = r#"
// RDNA3/RDNA4/CDNA-only: uses rocwmma fragments. Keep the instantiation behind
// the arch guard so the aggregate JIT unit still compiles on RDNA2 (gfx1036),
// where dispatch already excludes these kernels (is_rdna34 in device/quant/mod.rs).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__)
#define BIG_BM __BM__
#define BIG_BN __BN__
#define BIG_BK 32
#define BIG_LD (BIG_BK + 8)
#define BIG_THREADS __THREADS__
#define BIG_WAVES (BIG_THREADS / 32)
#define BIG_WN (BIG_BN / 32)
#define BIG_NAME __NAME__
#define BIG_FILL __FILL__
#define BIG_BBLK __BBLK__

#ifndef GRIM_BIG_HELPERS
#define GRIM_BIG_HELPERS

// f16 -> f32, bit-exact (standalone TU: no shared header helpers).
__device__ __forceinline__ float grim_big_f16(unsigned short v) {
    return (float)(*((_Float16 const*)&v));
}

// f32 -> f16 activation pre-conversion for the big tiles: the fill re-reads
// and re-converts A for every column block, so converting once up front
// halves the A traffic and deletes the converts. One grid-stride pass.
// Lives under the include-once guard: a __global__ in the open template text
// would be emitted once per instantiation and collide.
extern "C" __global__ void grim_cvt_f32_f16(
    const float* __restrict__ src, unsigned short* __restrict__ dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        _Float16 v = (_Float16)src[i];
        __builtin_memcpy(&dst[i], &v, 2);
    }
}

// Vectorized Q4_K dequant. The 8 weights of one call are 8 contiguous qs bytes
// (qsb = 32*(w/64) + (w%64), a multiple of 8) sharing one 6-bit scale pair, so
// two 4-byte loads replace ~10 scalar 1-byte loads. Nibble selection is a
// register shift; multiplication order matches the scalar form.
__device__ __forceinline__ void grim_big_deq_q4k(
    const unsigned char* blk, int w, float* out)
{
    const float d = grim_big_f16(((const unsigned short*)blk)[0]);
    const float dmin = grim_big_f16(((const unsigned short*)blk)[1]);
    const unsigned char* scales = blk + 4;
    const unsigned char* qs = blk + 16;

    const int k = w / 64;
    const int off0 = w % 64;
    const int s = 2 * k + (off0 >= 32 ? 1 : 0);
    const int qsb = 32 * k + (off0 & 31);
    unsigned char sc, m;
    if (s < 4) { sc = scales[s] & 63; m = scales[s + 4] & 63; }
    else {
        sc = (unsigned char)((scales[s + 4] & 0x0F) | ((scales[s - 4] >> 6) << 4));
        m = (unsigned char)((scales[s + 4] >> 4) | ((scales[s] >> 6) << 4));
    }
    const float ds = d * (float)sc;
    const float dm = dmin * (float)m;
    const bool low = off0 < 32;

    unsigned int qw_lo, qw_hi;
    qw_lo = (unsigned int)qs[qsb] | ((unsigned int)qs[qsb + 1] << 8)
          | ((unsigned int)qs[qsb + 2] << 16) | ((unsigned int)qs[qsb + 3] << 24);
    qw_hi = (unsigned int)qs[qsb + 4] | ((unsigned int)qs[qsb + 5] << 8)
          | ((unsigned int)qs[qsb + 6] << 16) | ((unsigned int)qs[qsb + 7] << 24);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned int byte = (e < 4) ? (qw_lo >> (8 * e)) : (qw_hi >> (8 * (e - 4)));
        const unsigned int q = low ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        out[e] = ds * (float)q - dm;
    }
}

// Q5_K dequant for one 8-weight run (w multiple of 8, run within one
// 32-weight half): one 6-bit scale pair, 8 contiguous ql bytes (blk+48),
// one constant high bit per run from qh (blk+16, bit 2*k + half).
// Multiplication order matches grim_deq_q5k (wmma_quantized_gemm.rs).
__device__ __forceinline__ void grim_big_deq_q5k(
    const unsigned char* blk, int w, float* out)
{
    const float d = grim_big_f16(((const unsigned short*)blk)[0]);
    const float dmin = grim_big_f16(((const unsigned short*)blk)[1]);
    const unsigned char* scales = blk + 4;
    const unsigned char* qh = blk + 16;
    const unsigned char* qs = blk + 48;
    const int k = w / 64;
    const int off0 = w % 64;
    const int s = 2 * k + (off0 >= 32 ? 1 : 0);
    unsigned char sc, m;
    if (s < 4) { sc = scales[s] & 63; m = scales[s + 4] & 63; }
    else {
        sc = (unsigned char)((scales[s + 4] & 0x0F) | ((scales[s - 4] >> 6) << 4));
        m = (unsigned char)((scales[s + 4] >> 4) | ((scales[s] >> 6) << 4));
    }
    const int j = off0 & 31;
    const int qsb = 32 * k + j;
    const int bit = 2 * k + (off0 >= 32 ? 1 : 0);
    unsigned int ql_lo, ql_hi;
    ql_lo = (unsigned int)qs[qsb] | ((unsigned int)qs[qsb + 1] << 8)
          | ((unsigned int)qs[qsb + 2] << 16) | ((unsigned int)qs[qsb + 3] << 24);
    ql_hi = (unsigned int)qs[qsb + 4] | ((unsigned int)qs[qsb + 5] << 8)
          | ((unsigned int)qs[qsb + 6] << 16) | ((unsigned int)qs[qsb + 7] << 24);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned int byte = (e < 4) ? (ql_lo >> (8 * e)) : (ql_hi >> (8 * (e - 4)));
        const unsigned char hi = (unsigned char)((qh[j + e] >> bit) & 1) << 4;
        const unsigned char q = (off0 < 32) ? ((byte & 0x0Fu) | hi)
                                            : (((byte >> 4) & 0x0Fu) | hi);
        out[e] = d * (float)sc * (float)q - dmin * (float)m;
    }
}

// Q6_K dequant for one 8-weight run: one signed 8-bit scale, 8 contiguous
// ql bytes, constant 2-bit qh field per run. Matches grim_deq_q6k.
__device__ __forceinline__ void grim_big_deq_q6k(
    const unsigned char* blk, int w, float* out)
{
    const unsigned char* ql = blk;
    const unsigned char* qh = blk + 128;
    const signed char* scales = (const signed char*)(blk + 192);
    const float d = grim_big_f16(((const unsigned short*)blk)[104]);  // byte 208
    const int n = w >> 7;
    const int pos0 = w & 0x7F;
    const int quarter = pos0 >> 5;
    const int l0 = pos0 & 0x1F;
    const int sc_idx = (n << 3) + (l0 >> 4) + (quarter << 1);
    const signed char sc = scales[sc_idx];
    const int ql_off = (n << 6) + l0 + ((quarter & 1) ? 32 : 0);
    unsigned int ql_lo, ql_hi;
    ql_lo = (unsigned int)ql[ql_off] | ((unsigned int)ql[ql_off + 1] << 8)
          | ((unsigned int)ql[ql_off + 2] << 16) | ((unsigned int)ql[ql_off + 3] << 24);
    ql_hi = (unsigned int)ql[ql_off + 4] | ((unsigned int)ql[ql_off + 5] << 8)
          | ((unsigned int)ql[ql_off + 6] << 16) | ((unsigned int)ql[ql_off + 7] << 24);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned char ql_byte = (unsigned char)((e < 4)
            ? ((ql_lo >> (8 * e)) & 0xFF) : ((ql_hi >> (8 * (e - 4))) & 0xFF));
        const int nibble = (quarter & 2) ? (ql_byte >> 4) : (ql_byte & 0x0F);
        const unsigned char qh_byte = qh[(n << 5) + l0 + e];
        const int qh_bits = (qh_byte >> (quarter << 1)) & 0x03;
        const int q_code = nibble | (qh_bits << 4);
        out[e] = d * (float)sc * ((float)q_code - 32.0f);
    }
}

// Large-M fused-dequant GEMM: C[M,N] = A[M,K] @ dequant(B_q[N,K])^T.
// One fill function per format, generated by this defining macro: the helper
// is inside the include-once guard, so a plain __device__ fn would bake the
// FIRST format's dequant and block size into every later geometry (the same
// trap as the 64-tile geometry bake, hit on 2026-10-10). FILL/DEQ are token
// parameters; BBLK is the format's bytes-per-256-weight block.
#define BIG_DEFINE_FILL(FILL, DEQ, BBLK)                                   \
__device__ __forceinline__ void FILL(                                      \
    _Float16* sA, _Float16* sB,                                            \
    const float* __restrict__ A, const unsigned char* __restrict__ B_q,    \
    int tid, int row_base, int col_base, int k0,                           \
    int M, int N, int K, long long row_bytes, int bm, int bn, int threads, \
    int a_f16)                                                             \
{                                                                          \
    const unsigned short* a16 = (const unsigned short*)A;                  \
    const int w_base = (k0 / 32) % 8 * 32;                                 \
    for (int idx = tid; idx < bm * BIG_BK; idx += threads) {               \
        const int rr = idx / BIG_BK;                                       \
        const int kk = idx % BIG_BK;                                       \
        const int row = row_base + rr;                                     \
        const int kg = k0 + kk;                                            \
        if (a_f16) {                                                       \
            _Float16 v = (_Float16)0;                                      \
            if (row < M && kg < K)                                         \
                __builtin_memcpy(&v, &a16[(long long)row * K + kg], 2);    \
            sA[rr * BIG_LD + kk] = v;                                      \
        } else {                                                           \
            sA[rr * BIG_LD + kk] = (row < M && kg < K)                     \
                ? (_Float16)A[(long long)row * K + kg] : (_Float16)0;      \
        }                                                                  \
    }                                                                      \
    for (int idx = tid; idx < bn * (BIG_BK / 8); idx += threads) {         \
        const int cc = idx / (BIG_BK / 8);                                 \
        const int rr = idx % (BIG_BK / 8);                                 \
        const int col = col_base + cc;                                     \
        const int w_in = w_base + rr * 8;                                  \
        float acc[8];                                                      \
        if (col < N) {                                                     \
            const unsigned char* blkptr = B_q                              \
                + (long long)col * row_bytes + (long long)(k0 / 256) * BBLK; \
            DEQ(blkptr, w_in, acc);                                        \
        } else {                                                           \
            _Pragma("unroll")                                              \
            for (int e = 0; e < 8; ++e) acc[e] = 0.0f;                     \
        }                                                                  \
        _Float16* dst = sB + cc * BIG_LD + rr * 8;                         \
        _Pragma("unroll")                                                  \
        for (int e = 0; e < 8; ++e) dst[e] = (_Float16)acc[e];             \
    }                                                                      \
}

BIG_DEFINE_FILL(grim_big_fill_stage_q4k, grim_big_deq_q4k, 144)
BIG_DEFINE_FILL(grim_big_fill_stage_q5k, grim_big_deq_q5k, 176)
BIG_DEFINE_FILL(grim_big_fill_stage_q6k, grim_big_deq_q6k, 210)

#endif  // GRIM_BIG_HELPERS

extern "C" __global__ void BIG_NAME(
    const float* __restrict__ A, const unsigned char* __restrict__ B_q,
    float* __restrict__ C, int M, int N, int K, int a_f16)
{
    const int col_base = blockIdx.x * BIG_BN;
    const int row_base = blockIdx.y * BIG_BM;
    const int tid = threadIdx.x;          // 0..127, 4 waves
    const int wave = tid >> 5;            // 0..3
    const int wm = wave / BIG_WN;         // row quadrant 0..BIG_BM/32
    const int wn = wave % BIG_WN;         // col quadrant 0..BIG_BN/32

    const int n_blocks = K / 256;
    const long long row_bytes = (long long)n_blocks * BIG_BBLK;

    __shared__ _Float16 sA[2][BIG_BM * BIG_LD];   // 2 x 5 KB
    __shared__ _Float16 sB[2][BIG_BN * BIG_LD];   // 2 x 5 KB
    // C staging for BOUNDARY blocks only, aliased onto the B fill buffer.
    //
    // The old layout gave every wave its own quadrant (32 KB of cq), which put
    // the kernel at 63488 B of LDS and capped it at ONE block per CU. Interior
    // blocks now store straight from the accumulators, and boundary blocks
    // stage one quadrant at a time — and that staging reuses sB, which is dead
    // once the K loop ends. LDS stays 30720 B (2 blocks per CU) with the
    // conflict-free pad intact: a separate 4 KB cq forced ld=36 to fit, and
    // that pad measured ~50% slower (29.3 vs 19.7 ms at m=4096).
    float* cq = (float*)sB[0];
    constexpr int CQ_LD = 32;

    using namespace rocwmma;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> fa[2][2];   // [mi][kh]
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> fb[2][2];   // [ni][kh]
    fragment<accumulator, 16, 16, 16, float> fc[2][2];              // [mi][ni]
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            fill_fragment(fc[mi][ni], 0.0f);

    BIG_FILL(sA[0], sB[0], A, B_q, tid, row_base, col_base,
             0, M, N, K, row_bytes, BIG_BM, BIG_BN, BIG_THREADS, a_f16);
    __syncthreads();

    const int n_k_steps = K / BIG_BK;
    for (int it = 0; it < n_k_steps; ++it) {
        const int buf = it & 1;
        // Prefetch the next 32-wide K slice into the other stage: the dequant's
        // global loads overlap this step's MMAs.
        if (it + 1 < n_k_steps)
            BIG_FILL(sA[buf ^ 1], sB[buf ^ 1], A, B_q, tid,
                     row_base, col_base, (it + 1) * BIG_BK,
                     M, N, K, row_bytes, BIG_BM, BIG_BN, BIG_THREADS, a_f16);
#ifdef BIG_DEBUG_DUMP_SB
        // DEBUG: after the it=0 prefetch, dump BOTH sB stages to C and exit.
        if (it == 0) {
            __syncthreads();
            for (int idx = tid; idx < BIG_BN * BIG_LD; idx += BIG_THREADS) {
                C[idx] = (float)sB[0][idx];
                C[BIG_BN * BIG_LD + idx] = (float)sB[1][idx];
            }
            // Compile-time self-report: what does THIS instantiation see?
            C[20100] = (float)BIG_BN;
            C[20101] = (float)BIG_THREADS;
            C[20102] = (float)BIG_BM;
            C[20103] = (float)BIG_LD;
            return;
        }
#endif
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                load_matrix_sync(fa[mi][kh],
                                 sA[buf] + (wm * 32 + mi * 16) * BIG_LD + kh * 16, BIG_LD);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                load_matrix_sync(fb[ni][kh],
                                 sB[buf] + (wn * 32 + ni * 16) * BIG_LD + kh * 16, BIG_LD);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    mma_sync(fc[mi][ni], fa[mi][kh], fb[ni][kh], fc[mi][ni]);
        }
        // Orders this step's prefetch writes against the next iteration's reads
        // of that stage (last read two iterations ago: no hazard on the stage
        // written now).
        __syncthreads();
    }

    // Interior blocks (the overwhelming majority) write C straight from the
    // accumulator fragments: no LDS round trip, no extra barrier.
    const bool interior = (row_base + BIG_BM <= M) && (col_base + BIG_BN <= N);
    if (interior) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                store_matrix_sync(
                    C + (long long)(row_base + wm * 32 + mi * 16) * N
                      + (col_base + wn * 32 + ni * 16),
                    fc[mi][ni], N, layout_t::mem_row_major);
    } else {
        // Boundary block: stage ONE quadrant at a time and mask the write.
        // `idx = tid + k*BIG_THREADS` covers all 1024 slots exactly once.
        const int lane_q = tid & 31;
        (void)lane_q;
        #pragma unroll 1
        for (int w = 0; w < BIG_WAVES; ++w) {
            if (wave == w) {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni)
                        store_matrix_sync(cq + (mi * 16) * CQ_LD + ni * 16, fc[mi][ni], CQ_LD,
                                          layout_t::mem_row_major);
            }
            __syncthreads();
            const int qwm = w / BIG_WN;
            const int qwn = w % BIG_WN;
            for (int idx = tid; idx < 32 * 32; idx += BIG_THREADS) {
                const int i = idx / 32;
                const int j = idx % 32;
                const int row = row_base + qwm * 32 + i;
                const int col = col_base + qwn * 32 + j;
                if (row < M && col < N)
                    C[(long long)row * N + col] = cq[i * CQ_LD + j];
            }
            __syncthreads();
        }
    }
}
#undef BIG_BM
#undef BIG_BN
#undef BIG_BK
#undef BIG_LD
#undef BIG_THREADS
#undef BIG_WAVES
#undef BIG_WN
#undef BIG_NAME
#undef BIG_FILL
#undef BIG_BBLK
#endif // RDNA3/RDNA4/CDNA-only rocwmma WMMA big GEMM
"#;

pub fn kernel_source(
    kernel_name: &str,
    bm: usize,
    bn: usize,
    threads: usize,
    fill_fn: &str,
    blk_bytes: usize,
) -> String {
    TEMPLATE
        .replace("__BM__", &bm.to_string())
        .replace("__BN__", &bn.to_string())
        .replace("__THREADS__", &threads.to_string())
        .replace("__NAME__", kernel_name)
        .replace("__FILL__", fill_fn)
        .replace("__BBLK__", &blk_bytes.to_string())
}

/// (fill fn, bytes per 256-weight block) per format.
fn fmt_params(fill: &str) -> (&'static str, usize) {
    match fill {
        "q5k" => ("grim_big_fill_stage_q5k", 176),
        "q6k" => ("grim_big_fill_stage_q6k", 210),
        _ => ("grim_big_fill_stage_q4k", 144),
    }
}

/// The 64x64 tile (dispatched at 64 <= m < 128).
pub fn big64_source(fill: &str) -> String {
    let (f, blk) = fmt_params(fill);
    kernel_source(&format!("grim_wmma_big_{fill}"), 64, 64, 128, f, blk)
}

/// The 128x64 tile (dispatched at m >= 128).
pub fn big128_source(fill: &str) -> String {
    let (f, blk) = fmt_params(fill);
    kernel_source(&format!("grim_wmma_big128_{fill}"), 128, 64, 256, f, blk)
}

/// A/B EXPERIMENT: 64x128 tile — half the A-side passes, same LDS (2 blocks/CU).
pub fn big64x128_source(fill: &str) -> String {
    let (f, blk) = fmt_params(fill);
    let mut src = kernel_source(&format!("grim_wmma_big64x128_{fill}"), 64, 128, 256, f, blk);
    if std::env::var("GRIM_DUMP_SB").is_ok() {
        src = format!("#define BIG_DEBUG_DUMP_SB 1\n{}", src);
    }
    src
}
