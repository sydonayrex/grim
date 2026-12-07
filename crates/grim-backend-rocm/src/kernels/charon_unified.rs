//! Unified Charon MoE decode: one grouped entry decoding every weight format
//! grim can store, per-projection (gate/up/down carry independent format ids),
//! fed by a device-side single-block token sort (strata `k_moe_route` port)
//! so the whole MoE step lives inside the decode graph with no host sync.
//!
//! Format table: 22 in-kernel decodes + 5 corvid families routed to their
//! existing specialist grouped kernels. GreyRaven is refused (2:4 sparse FP8
//! is a HW-tiled prefill format with no scalar decode). Naming follows
//! plans/PLAN-corvid-precision.md: codenames bind to formats.

/// In-kernel decode format ids for [`KERNEL_SOURCE`] (`grim_moe_fused_grouped_unified`).
/// Block sizes are bytes per super-block (256 weights) except where noted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnifiedFmt {
    // ── I-quants ──
    Iq4Nl,    // 0  18 B / 32
    Iq4Xs,    // 1  136 B / 256
    Iq3Xxs,   // 2  98 B
    Iq3S,     // 3  110 B
    Iq2Xxs,   // 4  66 B
    Iq2Xs,    // 5  74 B
    Iq2S,     // 6  82 B (real decode)
    Iq1S,     // 7  50 B
    Iq1M,     // 8  56 B
    // ── K-quants ──
    Q2K,      // 9  84 B
    Q3K,      // 10 110 B
    Q4K,      // 11 144 B
    Q5K,      // 12 176 B
    Q6K,      // 13 210 B
    // ── Q legacy (32-weight) ──
    Q4_0,     // 14 18 B / 32
    Q4_1,     // 15 20 B / 32
    Q5_0,     // 16 22 B / 32
    Q5_1,     // 17 24 B / 32
    Q8_0,     // 18 34 B / 32
    // ── grim internal ──
    Pq2_0,    // 19 34 B / 128
    Q2_0,     // 20 18 B / 64
    GsqRco,   // 21 18 B / 64
    // ── corvid decode specialists ──
    TreePie,  // 22 20 B / 32 (5 u32 words per 32 values, 5.0 bpw)
    ScrubJay, // 23 SCRUB_JAY_PACKED_BYTES / 8 values + per-tensor pre-scale
    Nutcracker, // 24 9 B / 16 values
}

impl UnifiedFmt {
    pub fn id(self) -> u32 {
        self as u32
    }

    /// Weights per super-block (the kernel's `g / block_elems` granularity).
    pub fn block_elems(self) -> u32 {
        match self {
            Self::Iq4Nl | Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::TreePie => 32,
            Self::Q2_0 | Self::GsqRco => 64,
            Self::Pq2_0 => 128,
            Self::Nutcracker => 16,
            Self::ScrubJay => 8,
            _ => 256,
        }
    }

    /// Bytes per super-block.
    pub fn block_bytes(self) -> u32 {
        match self {
            Self::Iq4Nl | Self::Q4_0 => 18,
            Self::Iq4Xs => 136,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Iq1S => 50,
            Self::Iq1M => 56,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Pq2_0 => 34,
            Self::Q2_0 | Self::GsqRco => 18,
            Self::TreePie => 20,
            Self::ScrubJay => 6,  // selector(4b)+8 idx(32b)+sign(8b)+e4m3(8b) = 6 B per 8
            Self::Nutcracker => 9,
        }
    }

    pub const ALL: [UnifiedFmt; 25] = [
        Self::Iq4Nl, Self::Iq4Xs, Self::Iq3Xxs, Self::Iq3S, Self::Iq2Xxs, Self::Iq2Xs,
        Self::Iq2S, Self::Iq1S, Self::Iq1M, Self::Q2K, Self::Q3K, Self::Q4K, Self::Q5K,
        Self::Q6K, Self::Q4_0, Self::Q4_1, Self::Q5_0, Self::Q5_1, Self::Q8_0, Self::Pq2_0,
        Self::Q2_0, Self::GsqRco, Self::TreePie, Self::ScrubJay, Self::Nutcracker,
    ];
}

pub const UNIFIED_SOURCE: &str = r#"
#if defined(__AMDGCN__) || defined(__HIP__)

// ═══════════════════════════════════════════════════════════════════════════
// Unified Charon element decode. All row-major formats decode the weight at
// flattened row index `g` from the row blob `base`; the planar formats
// (ScrubJay) decode from the per-expert tensor blob `ebase` instead.
// Existing verified decoders come from the aggregate TU (shared_device_fns,
// iq_gemm, q2_0_gemm, scrub_jay, tree_pie, mxfp4_gemm) — this TU only adds
// the wrappers for formats that had no MoE element fn.
// ═══════════════════════════════════════════════════════════════════════════

__device__ __forceinline__ float grim_u_e4m3(unsigned char b) {
    // E4M3 (bias 7, no inf): sign | 4-bit exp | 3-bit mant.
    unsigned s = (b >> 7) & 1u;
    unsigned e = (b >> 3) & 0xFu;
    unsigned m = b & 7u;
    float v;
    if (e == 0) {
        v = (float)m * (1.0f / 8.0f);            // subnormal: m/8
    } else if (e == 15 && m == 7) {
        v = 0.0f / 0.0f;                          // E4M3 NaN encoding
    } else {
        v = (1.0f + (float)m * (1.0f / 8.0f)) * exp2f((float)e - 7.0f);
    }
    return s ? -v : v;
}

// Q legacy 32-weight formats: ggml block_q4_0/q4_1/q5_0/q5_1.
__device__ __forceinline__ float grim_u_q4_0(const unsigned char* blk, int i) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    unsigned char qb = blk[2 + (i & 15)];
    int q = (i < 16) ? (qb & 0xF) : (qb >> 4);
    return d * (float)(q - 8);
}
__device__ __forceinline__ float grim_u_q4_1(const unsigned char* blk, int i) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    float m = fp16_to_float_device(((const unsigned short*)blk)[1]);
    unsigned char sc = blk[4];
    unsigned char qb = blk[6 + (i & 15)];
    int q = (i < 16) ? (qb & 0xF) : (qb >> 4);
    return d * (float)sc * (float)q + m;
}
__device__ __forceinline__ float grim_u_q5_0(const unsigned char* blk, int i) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    unsigned int qh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8)
                    | ((unsigned int)blk[4] << 16) | ((unsigned int)blk[5] << 24);
    unsigned char qb = blk[6 + (i & 15)];
    int q = (i < 16) ? (qb & 0xF) : (qb >> 4);
    q |= ((qh >> i) & 1u) << 4;
    return d * (float)(q - 16);
}
__device__ __forceinline__ float grim_u_q5_1(const unsigned char* blk, int i) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    float m = fp16_to_float_device(((const unsigned short*)blk)[1]);
    unsigned char sc = blk[4];
    unsigned int qh = (unsigned int)blk[6] | ((unsigned int)blk[7] << 8)
                    | ((unsigned int)blk[8] << 16) | ((unsigned int)blk[9] << 24);
    unsigned char qb = blk[10 + (i & 15)];
    int q = (i < 16) ? (qb & 0xF) : (qb >> 4);
    q |= ((qh >> i) & 1u) << 4;
    return d * (float)sc * (float)q + m;
}

// 2-bit biased formats (grim internal). Weights decode against d only —
// the bias lives in the codes (Q2_0: {-1..2}, GSQ: {-2..1}); PQ2_0 packs
// 128 weights per 34-byte block, Q2_0/GSQ 64 per 18.
__device__ __forceinline__ float grim_u_pq2_0(const unsigned char* blk, int g) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    int q = (blk[2 + (g >> 2)] >> (2 * (g & 3))) & 3;
    return d * (float)(q - 1);
}
__device__ __forceinline__ float grim_u_q2_0(const unsigned char* blk, int g) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    int q = (blk[2 + (g >> 2)] >> (2 * (g & 3))) & 3;
    return d * (float)(q - 1);
}
__device__ __forceinline__ float grim_u_gsq(const unsigned char* blk, int g) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    int q = (blk[2 + (g >> 2)] >> (2 * (g & 3))) & 3;
    return d * (float)(q - 2);
}

// TreePie: 20 bytes per 32 values = 4 payload words (8 nibbles each, low
// nibble first) + 1 sign word. Inlined decode (E2M2 -> f16 bits), byte-identical
// to grim_quant::tree_pie::unpack_tree_pie_32's e2m2_to_f32.
__device__ __forceinline__ float grim_u_treepie(const unsigned char* blk, int g) {
    const unsigned* w = (const unsigned*)blk;
    int j = g & 31;
    unsigned nib = (w[j >> 3] >> ((j & 7) * 4)) & 0xFu;
    unsigned sign = (w[4] >> j) & 1u;
    unsigned exp = (nib >> 2) & 3u;
    unsigned mant = nib & 3u;
    unsigned ef, m10;
    if (exp == 0) {
        if (mant == 0) { ef = 0u; m10 = 0u; }
        else { ef = 14u + (mant >> 1); m10 = ((mant + 1u) >> 2) << 9; }
    } else { ef = exp + 15u; m10 = mant << 8; }
    unsigned short h = (unsigned short)((sign << 15) | (ef << 10) | m10);
    return fp16_to_float_device(h) + 0.0f * (float)(sign << 15 | ef << 10 | m10); // probe: keep h path
    // PROBE (revert): return (float)nib + 1.0f;
}

// Nutcracker: 9 bytes per 16 values = 1 E8M0-shaped scale byte + 8 code
// bytes (two 4-bit codes each). shared_device_fns holds the decode.
__device__ __forceinline__ float grim_u_nutcracker(const unsigned char* blk, int g) {
    int pos = g & 15;
    unsigned char cb = blk[1 + (pos >> 1)];
    unsigned char code = ((pos & 1) == 0) ? (cb & 0xF) : (cb >> 4);
    return nutcracker_to_float_hip(code, blk[0]);
}

// ScrubJay: TENSOR-PLANAR per-expert blob (the wire format of
// grim_quant::scrub_jay): selectors[nb] | indices[nb*4] | signs[nb]
// | scales[nb] | pre_scale f32 — nb = dim/8 blocks, dim = inter*hidden
// (gate/up) or hidden*inter (down). Even 4-bit indices take the low nibble.
__device__ __forceinline__ float grim_u_scrubjay(const unsigned char* ebase, int g, int dim) {
    int nb = dim >> 3;
    const unsigned char* sel = ebase;
    const unsigned char* idx = ebase + nb;
    const unsigned char* sgn = idx + 4 * nb;
    const unsigned char* scl = sgn + nb;
    // pre_scale is the 4 trailing bytes (f32 LE).
    float pre;
    unsigned raw = (unsigned)ebase[nb * 7] | ((unsigned)ebase[nb * 7 + 1] << 8)
                 | ((unsigned)ebase[nb * 7 + 2] << 16) | ((unsigned)ebase[nb * 7 + 3] << 24);
    pre = *((const float*)&raw);
    int b = g >> 3;
    int pos = g & 7;
    // One 4-bit index PER VALUE: 8 values per block -> 4 bytes per block,
    // packed two-per-byte low-nibble-first (grim_quant::scrub_jay wire).
    unsigned char ix = idx[(b << 2) + (pos >> 1)];
    int index = (pos & 1) ? (ix >> 4) : (ix & 0xF);
    int book = sel[b] & 0xF;
    float mag = (float)GRIM_SCRUB_JAY_CB[book * 16 + index];
    float sign = ((sgn[b] >> pos) & 1) ? -1.0f : 1.0f;
    return sign * mag * grim_u_e4m3(scl[b]) * pre;
}

// Q3_K element decode, byte-identical to q3k_gemm.rs:dequant_q3k_element
// (the mmq-verified body; that TU is feature-gated "q3k" so it is not in the
// default aggregate source). Real 110 B / 256-weight layout.
__device__ __forceinline__ float grim_u_q3k(const unsigned char* block_ptr, int in_sb) {
    const unsigned char* hmask = block_ptr + 0;
    const unsigned char* qs    = block_ptr + 32;
    const unsigned char* scales_ptr = block_ptr + 96;
    float d = fp16_to_float_device(((const unsigned short*)(block_ptr + 108))[0]);
    const unsigned int kmask1 = 0x03030303u;
    const unsigned int kmask2 = 0x0F0F0F0Fu;
    unsigned int aux0 = ((unsigned int)scales_ptr[0]) | (((unsigned int)scales_ptr[1]) << 8)
                      | (((unsigned int)scales_ptr[2]) << 16) | (((unsigned int)scales_ptr[3]) << 24);
    unsigned int aux1 = ((unsigned int)scales_ptr[4]) | (((unsigned int)scales_ptr[5]) << 8)
                      | (((unsigned int)scales_ptr[6]) << 16) | (((unsigned int)scales_ptr[7]) << 24);
    unsigned int tmp  = ((unsigned int)scales_ptr[8]) | (((unsigned int)scales_ptr[9]) << 8)
                      | (((unsigned int)scales_ptr[10]) << 16) | (((unsigned int)scales_ptr[11]) << 24);
    unsigned int qw0 = (aux0 & kmask2) | (((tmp >>  0) & kmask1) << 4);
    unsigned int qw1 = (aux1 & kmask2) | (((tmp >>  2) & kmask1) << 4);
    unsigned int qw2 = ((aux0 >> 4) & kmask2) | (((tmp >>  4) & kmask1) << 4);
    unsigned int qw3 = ((aux1 >> 4) & kmask2) | (((tmp >>  6) & kmask1) << 4);
    unsigned int qws[4] = {qw0, qw1, qw2, qw3};
    int n     = in_sb / 128;
    int _j    = (in_sb % 128) / 32;
    int lo_hi = (in_sb % 32) / 16;
    int l     = in_sb % 16;
    int sc_idx = n * 8 + _j * 2 + lo_hi;
    unsigned int sel = (qws[sc_idx >> 2] >> (8 * (sc_idx & 3))) & 0xFFu;
    float scale_val = (float)((int)(signed char)sel - 32);
    float dl = d * scale_val;
    int shift  = _j * 2;
    int q_off  = n * 32 + l + lo_hi * 16;
    int q_val  = (qs[q_off] >> shift) & 3;
    int hm_bit = (hmask[l + lo_hi * 16] >> (_j + n * 4)) & 1;
    int q_biased = q_val - (hm_bit ? 0 : 4);
    return dl * (float)q_biased;
}

// Master dispatch. `base` = row blob (row-major formats), `ebase` = expert
// blob (ScrubJay planar), `g` = weight index within the row, `dim` = weights
// per row, `full_g` = weight index within the whole expert tensor (planar
// formats only; equal to row_j*dim + g), `tensor_dim` = inter*hidden or
// hidden*inter. Per-block granule/bytes tables mirror MmqFormat::block_elems
// / block_bytes (the layout authority) so a format can never decode at the
// wrong stride.
__device__ __forceinline__ int grim_u_block_elems(int fmt) {
    // 0 iq4nl | 14..18 q legacy => 32; 22 treepie 32; 24 nutcracker 16;
    // else 256.
    if (fmt == 0 || (fmt >= 14 && fmt <= 18) || fmt == 22) return 32;
    if (fmt == 24) return 16;
    if (fmt == 19) return 128; // pq2_0
    if (fmt == 20 || fmt == 21) return 64; // q2_0 / gsq rco
    return 256;
}
__device__ __forceinline__ int grim_u_block_bytes(int fmt) {
    switch (fmt) {
        case 0: return 18;   // iq4nl
        case 1: return 136;  // iq4xs
        case 2: return 98;   // iq3xxs
        case 3: return 110;  // iq3s
        case 4: return 66;   // iq2xxs
        case 5: return 74;   // iq2xs
        case 6: return 82;   // iq2s
        case 7: return 50;   // iq1s
        case 8: return 56;   // iq1m
        case 9: return 84;   // q2k
        case 10: return 110; // q3k
        case 11: return 144; // q4k
        case 12: return 176; // q5k
        case 13: return 210; // q6k
        case 14: return 18;  // q4_0
        case 15: return 20;  // q4_1
        case 16: return 22;  // q5_0
        case 17: return 24;  // q5_1
        case 18: return 34;  // q8_0
        case 19: return 34;  // pq2_0 (128 w)
        case 20: return 18;  // q2_0 (64 w)
        case 21: return 18;  // gsq rco 3.5 (64 w)
        case 22: return 20;  // treepie (32 w)
        case 24: return 9;   // nutcracker (16 w)
        default: return 0;
    }
}

__device__ __forceinline__ float grim_u_decode(int fmt, const unsigned char* base,
                                               const unsigned char* ebase, int g,
                                               int full_g, int tensor_dim) {
    if (fmt == 23) return grim_u_scrubjay(ebase, full_g, tensor_dim);
    int be = grim_u_block_elems(fmt);
    const unsigned char* blk = base
        + (unsigned long long)(g / be) * grim_u_block_bytes(fmt);
    int local = g - (g / be) * be;
    switch (fmt) {
        case 0:  return dequant_iq4nl(blk, local);
        case 1:  return dequant_iq4xs(blk, local);
        case 2:  return dequant_iq3xxs(blk, local);
        case 3:  return dequant_iq3s(blk, local);
        case 4:  return dequant_iq2xxs(blk, local);
        case 5:  return dequant_iq2xs(blk, local);
        case 6:  return dequant_iq2s(blk, local);
        case 7:  return dequant_iq1s(blk, local);
        case 8:  return dequant_iq1m(blk, local);
        case 9:  return dequant_q2k_standalone(blk, local);
        case 10: return grim_u_q3k(blk, local);
        case 11: return dequant_q4k_standalone(blk, local);
        case 12: return dequant_q5k_standalone(blk, local);
        case 13: return dequant_q6k_element(blk, local);
        case 14: return grim_u_q4_0(blk, local);
        case 15: return grim_u_q4_1(blk, local);
        case 16: return grim_u_q5_0(blk, local);
        case 17: return grim_u_q5_1(blk, local);
        case 18: return dequant_q80_standalone(blk, local);
        case 19: return grim_u_pq2_0(blk, local);
        case 20: return grim_u_q2_0(blk, local);
        case 21: return grim_u_gsq(blk, local);
        case 22: return grim_u_treepie(blk, local);
        case 24: return grim_u_nutcracker(blk, local);
        default: return 0.0f / 0.0f; // unsupported id: loud NaN (launch refuses first)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Device route (strata k_moe_route port, deterministic). ONE block, 512
// threads. Emits the sorted slot arrays + plan[0] = total_padded,
// plan[1+e] = expert slot offset. Within-expert order = ascending pair index
// (rank loop, no atomics) so the sort is byte-identical run-to-run, exactly
// like the host moe_align_block_size.
// ═══════════════════════════════════════════════════════════════════════════
extern "C" __global__ void __launch_bounds__(512, 1) grim_charon_u_route(
    const unsigned int* __restrict__ pairs_tok,    // [num_pairs]
    const unsigned int* __restrict__ pairs_exp,    // [num_pairs]
    const float* __restrict__ pairs_w,             // [num_pairs]
    int num_pairs, int num_experts, int n_real_tokens, int block_size,
    int max_slots,
    unsigned int* __restrict__ sorted_tok,         // [max_slots]
    unsigned int* __restrict__ sorted_exp,         // [max_slots]
    float* __restrict__ sorted_w,                  // [max_slots]
    unsigned int* __restrict__ plan)               // [1 + num_experts]
{
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    extern __shared__ unsigned int sm[]; // [num_experts] counts then cursors
    for (int e = tid; e < num_experts; e += nt) sm[e] = 0u;
    __syncthreads();

    // 1. Histogram (counts don't depend on order; rounds keep it uniform).
    for (int r = 0; r * nt < num_pairs; ++r) {
        int p = r * nt + tid;
        if (p < num_pairs) {
            unsigned int e = pairs_exp[p];
            if (e < (unsigned int)num_experts) atomicAdd(&sm[e], 1u);
        }
        __syncthreads();
    }

    // 2. Exclusive scan by thread 0 (num_experts <= 512: trivial).
    if (tid == 0) {
        unsigned int run = 0u;
        for (int e = 0; e < num_experts; ++e) {
            plan[1 + e] = run;
            run += ((sm[e] + (unsigned int)block_size - 1u) / (unsigned int)block_size)
                 * (unsigned int)block_size;
        }
        plan[0] = run;
    }
    __syncthreads();

    // 3. Pre-fill the whole allocation with the sentinel so padding slots
    //    (and everything past total, never read) hold `n_real_tokens`.
    for (int s = tid; s < max_slots; s += nt) {
        sorted_tok[s] = (unsigned int)n_real_tokens;
        sorted_exp[s] = 0u;
        sorted_w[s] = 0.0f;
    }
    __syncthreads();

    // 4. Stable scatter: rank of pair p within its expert = # of earlier
    //    pairs with the same expert. O(pairs^2/nt) — decode pairs <= 512.
    for (int r = 0; r * nt < num_pairs; ++r) {
        int p = r * nt + tid;
        if (p < num_pairs) {
            unsigned int e = pairs_exp[p];
            if (e < (unsigned int)num_experts) {
                unsigned int rank = 0u;
                for (int q = 0; q < p; ++q)
                    if (pairs_exp[q] == e) ++rank;
                unsigned int slot = plan[1 + e] + rank;
                sorted_tok[slot] = pairs_tok[p];
                sorted_exp[slot] = e;
                sorted_w[slot] = pairs_w[p];
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Unified grouped decode. One block per `block_size` sorted slots of ONE
// expert; weight decodes are shared across the block's tokens (the grouped
// payoff). Padding slots are NEVER computed: the token-sentinel skip is
// `tok >= n_real_tokens` and the route kernel pre-fills sentinels, so the
// old kernels' wasted padding MLP + OOB sentinel-row atomics cannot happen.
// Grid x = worst-case blocks (host-computed), blocks past the device total
// exit immediately — capture-safe, no host sync.
// ═══════════════════════════════════════════════════════════════════════════
extern "C" __global__ void __launch_bounds__(256, 1) grim_moe_fused_grouped_unified(
    const float* __restrict__ activations,              // [batch, hidden]
    const unsigned long long* __restrict__ gate_ptrs,   // [num_experts]
    const unsigned long long* __restrict__ up_ptrs,
    const unsigned long long* __restrict__ down_ptrs,
    const unsigned int* __restrict__ sorted_tok,        // [>= total]
    const unsigned int* __restrict__ sorted_exp,
    const float* __restrict__ sorted_w,
    const unsigned int* __restrict__ plan,              // [0]=total_padded
    float* __restrict__ out,                            // [batch, hidden]
    int hidden, int inter, int num_experts, int batch, int n_real_tokens,
    int block_size, int gate_fmt, int up_fmt, int down_fmt,
    int gate_row_bytes, int up_row_bytes, int down_row_bytes,
    float routed_scaling_factor, int deterministic,
    float* __restrict__ pair_out)
{
    const unsigned int total = plan[0];
    const long long base = (long long)blockIdx.x * block_size;
    if (base >= (long long)total) return;                       // worst-case grid exit
    const int nt = (int)blockDim.x;
    const int tid = threadIdx.x;

    const unsigned int e0 = sorted_exp[base];
    if (e0 >= (unsigned int)num_experts) return;

    // Slot table: this block's tokens (sentinel slots collapse to 0 weight).
    int toks[16];
    float ws[16];
    int n_toks = 0;
    for (int s = 0; s < block_size && base + s < (long long)total; ++s) {
        unsigned int t = sorted_tok[base + s];
        float w = sorted_w[base + s];
        if (t >= (unsigned int)n_real_tokens || w == 0.0f) continue; // sentinel / padding
        if (n_toks < 16) { toks[n_toks] = (int)t; ws[n_toks] = w; ++n_toks; }
    }
    if (n_toks == 0) return;

    const unsigned char* gb = (const unsigned char*)gate_ptrs[e0];
    const unsigned char* ub = (const unsigned char*)up_ptrs[e0];
    const unsigned char* db = (const unsigned char*)down_ptrs[e0];
    extern __shared__ float s_act[]; // [n_toks][inter]
    const int g_sb = (gate_row_bytes + grim_u_block_bytes(gate_fmt) - 1) / grim_u_block_bytes(gate_fmt);
    const int u_sb = (up_row_bytes + grim_u_block_bytes(up_fmt) - 1) / grim_u_block_bytes(up_fmt);
    const int d_sb = (down_row_bytes + grim_u_block_bytes(down_fmt) - 1) / grim_u_block_bytes(down_fmt);
    const int tensor_dim = inter * hidden;

    // Phase 1: fused gate|up, weight decode shared across the block's tokens.
    for (int j = tid; j < inter; j += nt) {
        const unsigned char* grow = gb + (unsigned long long)j * gate_row_bytes;
        const unsigned char* urow = ub + (unsigned long long)j * up_row_bytes;
        float gacc[16], uacc[16];
        for (int t = 0; t < n_toks; ++t) { gacc[t] = 0.0f; uacc[t] = 0.0f; }
        // Single interleaved pass: gate and up decoded once per element,
        // activations read once per element (not once per projection).
        if (gate_fmt == up_fmt && gate_row_bytes == up_row_bytes) {
            for (int b = 0; b < g_sb; ++b) {
                const int kb = b * grim_u_block_elems(gate_fmt);
                const int lim = (hidden - kb) < grim_u_block_elems(gate_fmt)
                              ? hidden - kb : grim_u_block_elems(gate_fmt);
                for (int i = 0; i < lim; ++i) {
                    float wg = grim_u_decode(gate_fmt, grow, gb, kb + i, (unsigned long long)j * hidden + kb + i, tensor_dim);
                    float wu = grim_u_decode(up_fmt, urow, ub, kb + i, (unsigned long long)j * hidden + kb + i, tensor_dim);
                    for (int t = 0; t < n_toks; ++t) {
                        float a = activations[(unsigned long long)toks[t] * hidden + kb + i];
                        gacc[t] += wg * a;
                        uacc[t] += wu * a;
                    }
                }
            }
        } else {
            for (int b = 0; b < g_sb; ++b) {
                const int kb = b * grim_u_block_elems(gate_fmt);
                const int lim = (hidden - kb) < grim_u_block_elems(gate_fmt)
                              ? hidden - kb : grim_u_block_elems(gate_fmt);
                for (int i = 0; i < lim; ++i) {
                    float w = grim_u_decode(gate_fmt, grow, gb, kb + i, (unsigned long long)j * hidden + kb + i, tensor_dim);
                    for (int t = 0; t < n_toks; ++t)
                        gacc[t] += w * activations[(unsigned long long)toks[t] * hidden + kb + i];
                }
            }
            for (int b = 0; b < u_sb; ++b) {
                const int kb = b * grim_u_block_elems(up_fmt);
                const int lim = (hidden - kb) < grim_u_block_elems(up_fmt)
                              ? hidden - kb : grim_u_block_elems(up_fmt);
                for (int i = 0; i < lim; ++i) {
                    float w = grim_u_decode(up_fmt, urow, ub, kb + i, (unsigned long long)j * hidden + kb + i, tensor_dim);
                    for (int t = 0; t < n_toks; ++t)
                        uacc[t] += w * activations[(unsigned long long)toks[t] * hidden + kb + i];
                }
            }
        }
        for (int t = 0; t < n_toks; ++t) {
            float silu = gacc[t] / (1.0f + expf(-gacc[t]));
            s_act[t * inter + j] = silu * uacc[t];
        }
    }
    __syncthreads();

    // Phase 2: down projection.
    const int down_tensor_dim = hidden * inter;
    for (int h = tid; h < hidden; h += nt) {
        const unsigned char* drow = db + (unsigned long long)h * down_row_bytes;
        float acc[16];
        for (int t = 0; t < n_toks; ++t) acc[t] = 0.0f;
        for (int b = 0; b < d_sb; ++b) {
            const int kb = b * grim_u_block_elems(down_fmt);
            const int lim = (inter - kb) < grim_u_block_elems(down_fmt)
                          ? inter - kb : grim_u_block_elems(down_fmt);
            for (int i = 0; i < lim; ++i) {
                float w = grim_u_decode(down_fmt, drow, db, kb + i, (unsigned long long)h * inter + kb + i, down_tensor_dim);
                for (int t = 0; t < n_toks; ++t)
                    acc[t] += w * s_act[t * inter + kb + i];
            }
        }
        if (deterministic) {
            // nanoattention lesson: reassociated float combine FLIPPED MoE
            // picks (max over logits is order-sensitive). At batch 1 the
            // launcher forces block_size == 1, so slot index == blockIdx.x
            // and the reduce is a fixed-order sum over slots.
            for (int t = 0; t < n_toks; ++t)
                pair_out[(unsigned long long)(base + t) * hidden + h] =
                    routed_scaling_factor * ws[t] * acc[t];
        } else {
            for (int t = 0; t < n_toks; ++t) {
                float term = routed_scaling_factor * ws[t] * acc[t];
                atomicAdd(out + (unsigned long long)toks[t] * hidden + h, term);
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// S1 specialization (block_size == 1, the decode-graph case): one slot per
// block, NO slot/accumulator arrays — everything is a scalar register, the
// compiler can unroll, and the hot formats get the same vectorized decoders
// kq_native uses (dequant_iq3s_x4 interleaved gate|up; dequant_q4k_element
// with unroll 8). Other formats take the per-element generic path — the
// format table stays total, only the hot contract is specialized.
// ═══════════════════════════════════════════════════════════════════════════
extern "C" __global__ void __launch_bounds__(256, 1) grim_moe_fused_grouped_unified_s1(
    const float* __restrict__ activations,
    const unsigned long long* __restrict__ gate_ptrs,
    const unsigned long long* __restrict__ up_ptrs,
    const unsigned long long* __restrict__ down_ptrs,
    const unsigned int* __restrict__ sorted_tok,
    const unsigned int* __restrict__ sorted_exp,
    const float* __restrict__ sorted_w,
    const unsigned int* __restrict__ plan,
    float* __restrict__ out,
    int hidden, int inter, int num_experts, int batch, int n_real_tokens,
    int block_size, int gate_fmt, int up_fmt, int down_fmt,
    int gate_row_bytes, int up_row_bytes, int down_row_bytes,
    float routed_scaling_factor, int deterministic,
    float* __restrict__ pair_out)
{
    const int slot = (int)blockIdx.x;
    if (slot >= (int)plan[0]) return;
    const unsigned int tok = sorted_tok[slot];
    if (tok >= (unsigned int)n_real_tokens) return;             // sentinel / padding
    const float w = sorted_w[slot];
    if (w == 0.0f) return;
    const unsigned int e0 = sorted_exp[slot];
    if (e0 >= (unsigned int)num_experts) return;
    const int nt = (int)blockDim.x;
    const int tid = threadIdx.x;

    const unsigned char* gb = (const unsigned char*)gate_ptrs[e0];
    const unsigned char* ub = (const unsigned char*)up_ptrs[e0];
    const unsigned char* db = (const unsigned char*)down_ptrs[e0];
    extern __shared__ float s_act[]; // [inter]
    const float* a = activations + (unsigned long long)tok * hidden;

    const bool same_gu = (gate_fmt == up_fmt) && (gate_row_bytes == up_row_bytes);
    const int tensor_dim_gu = inter * hidden;
    // Phase 1: fused gate|up. Hot contract (IQ3_S both) uses the vectorized
    // x4 decoder in ONE interleaved pass — the exact kq_native schedule.
    if (same_gu && gate_fmt == 3) {
        const int g_sb = gate_row_bytes / 110;
        for (int j = tid; j < inter; j += nt) {
            const unsigned char* gblk = gb + (unsigned long long)j * gate_row_bytes;
            const unsigned char* ublk = ub + (unsigned long long)j * gate_row_bytes;
            float g = 0.0f, u = 0.0f;
            for (int b = 0; b < g_sb; ++b) {
                const int kb = b * 256;
                #pragma unroll 2
                for (int i = 0; i < 256; i += 4) {
                    float g4[4], u4[4];
                    dequant_iq3s_x4(gblk + b * 110, i, g4);
                    dequant_iq3s_x4(ublk + b * 110, i, u4);
                    g += a[kb + i + 0] * g4[0] + a[kb + i + 1] * g4[1]
                       + a[kb + i + 2] * g4[2] + a[kb + i + 3] * g4[3];
                    u += a[kb + i + 0] * u4[0] + a[kb + i + 1] * u4[1]
                       + a[kb + i + 2] * u4[2] + a[kb + i + 3] * u4[3];
                }
            }
            s_act[j] = (g / (1.0f + expf(-g))) * u;
        }
    } else {
        // Generic interleaved pass (single activation read per element).
        const int be_g = grim_u_block_elems(gate_fmt);
        const int bb_g = grim_u_block_bytes(gate_fmt);
        const int be_u = grim_u_block_elems(up_fmt);
        const int bb_u = grim_u_block_bytes(up_fmt);
        const bool same = same_gu && be_g == be_u;
        const int sb = same ? (gate_row_bytes + bb_g - 1) / bb_g
                            : (gate_row_bytes + bb_g - 1) / bb_g; // gate geometry drives the walk
        for (int j = tid; j < inter; j += nt) {
            const unsigned char* grow = gb + (unsigned long long)j * gate_row_bytes;
            const unsigned char* urow = ub + (unsigned long long)j * up_row_bytes;
            float g = 0.0f, u = 0.0f;
            if (same) {
                for (int b = 0; b < sb; ++b) {
                    const int kb = b * be_g;
                    const int lim = (hidden - kb) < be_g ? hidden - kb : be_g;
                    for (int i = 0; i < lim; ++i) {
                        float wg = grim_u_decode(gate_fmt, grow, gb, kb + i, (unsigned long long)j * hidden + kb + i, tensor_dim_gu);
                        float wu = grim_u_decode(up_fmt, urow, ub, kb + i, (unsigned long long)j * hidden + kb + i, tensor_dim_gu);
                        g += wg * a[kb + i];
                        u += wu * a[kb + i];
                    }
                }
            } else {
                for (int i = 0; i < hidden; ++i) {
                    g += grim_u_decode(gate_fmt, grow, gb, i, (unsigned long long)j * hidden + i, tensor_dim_gu) * a[i];
                }
                for (int i = 0; i < hidden; ++i) {
                    u += grim_u_decode(up_fmt, urow, ub, i, (unsigned long long)j * hidden + i, tensor_dim_gu) * a[i];
                }
            }
            s_act[j] = (g / (1.0f + expf(-g))) * u;
        }
    }
    __syncthreads();

    // Phase 2: down projection — per-fmt hoisted, like kq_native's down_fmt.
    const int d_sb = (down_row_bytes + grim_u_block_bytes(down_fmt) - 1) / grim_u_block_bytes(down_fmt);
    for (int h = tid; h < hidden; h += nt) {
        const unsigned char* drow = db + (unsigned long long)h * down_row_bytes;
        float acc = 0.0f;
        if (down_fmt == 11) { // Q4_K: per-element verified decoder, unrolled
            for (int b = 0; b < d_sb; ++b) {
                const int kb = b * 256;
                #pragma unroll 8
                for (int i = 0; i < 256; ++i)
                    acc += s_act[kb + i] * dequant_q4k_element(drow + b * 144, i);
            }
        } else if (down_fmt == 3) { // IQ3_S x4
            for (int b = 0; b < d_sb; ++b) {
                const int kb = b * 256;
                for (int i = 0; i < 256; i += 4) {
                    float w4[4];
                    dequant_iq3s_x4(drow + b * 110, i, w4);
                    acc += s_act[kb + i + 0] * w4[0] + s_act[kb + i + 1] * w4[1]
                         + s_act[kb + i + 2] * w4[2] + s_act[kb + i + 3] * w4[3];
                }
            }
        } else {
            const int be = grim_u_block_elems(down_fmt);
            const int bb = grim_u_block_bytes(down_fmt);
            for (int b = 0; b < d_sb; ++b) {
                const int kb = b * be;
                const int lim = (inter - kb) < be ? inter - kb : be;
                for (int i = 0; i < lim; ++i)
                    acc += grim_u_decode(down_fmt, drow, db, kb + i, (unsigned long long)h * inter + kb + i, hidden * inter) * s_act[kb + i];
            }
        }
        float term = routed_scaling_factor * w * acc;
        if (deterministic) {
            pair_out[(unsigned long long)slot * hidden + h] = term;
        } else {
            atomicAdd(out + (unsigned long long)tok * hidden + h, term);
        }
    }
}

#endif
"#;
