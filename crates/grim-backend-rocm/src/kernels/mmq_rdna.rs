//! Zero-rocBLAS RDNA 2/3/4 quantized linear engine (`grim_mmq_*`). [see: `MmqFormat`, `mmq_rdna_source`]
//!
//! One source generator emits, per format:
//! - `grim_mmq_unpack_<tag>`: decode 16 consecutive weight elements of a block
//!   into signed `int8_t` codes plus the sub-block scale/min, following the
//!   byte layouts in the zero-rocBLAS plan (verified against the host
//!   dequantizers in `grim-quant`).
//! - `grim_mmq_<tag>_wmma_64x64` / `_wmma_64x128`: RDNA 3/4 matrix-core MMQ
//!   (32-wide blocks use two K=16 WMMA steps per Q8_1 block; 16-wide blocks
//!   drain each K=16 step against its own scale).
//! - `grim_mmq_<tag>_dp4a_64x64`: RDNA 2 register-tiled DP4A MMQ.
//!
//! The activation side is always `Q8_1` (36 B / 32 elems), produced by the
//! existing `grim_quantize_q8_1`; the inner compute loop is format-agnostic
//! because every format is reordered into linear `k_local` order when staged
//! into LDS.

use crate::quantization::GcnArch;

/// The 19 standard GGML Q/K/I formats the engine covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmqFormat {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    IQ4NL,
    IQ4XS,
    IQ3S,
    IQ3XXS,
    IQ2S,
    IQ2XS,
    IQ2XXS,
    IQ1S,
    IQ1M,
    /// Prism `PQ2_0` (34 B / 128 weights, codebook `(q-1)*d`).
    Pq2_0,
    /// Upstream GGUF `Q2_0` (18 B / 64 weights, codebook `(q-1)*d`).
    Q2_0,
    /// Prism GSQ-RCO 3.5-bit (18 B / 64 weights, codebook `(q-2)*d`).
    GsqRco3p5,
}

/// Centralized geometry for one engine format: everything the tile loader
/// and epilogue need to know about a block without touching its byte fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantLayoutDesc {
    /// Elements per quant block (32 or 256).
    pub block_elems: usize,
    /// Bytes per quant block.
    pub block_bytes: usize,
    /// Width of one scaled sub-block (16 or 32).
    pub sub_width: usize,
    /// Whether the format carries an additive minimum on 32-wide blocks.
    pub has_min: bool,
    /// Entries in the format's codebook (0 = plain linear codes).
    pub codebook_size: usize,
}

impl MmqFormat {
    pub const ALL: [MmqFormat; 22] = [
        MmqFormat::Q4_0,
        MmqFormat::Q4_1,
        MmqFormat::Q5_0,
        MmqFormat::Q5_1,
        MmqFormat::Q8_0,
        MmqFormat::Q2K,
        MmqFormat::Q3K,
        MmqFormat::Q4K,
        MmqFormat::Q5K,
        MmqFormat::Q6K,
        MmqFormat::IQ4NL,
        MmqFormat::IQ4XS,
        MmqFormat::IQ3S,
        MmqFormat::IQ3XXS,
        MmqFormat::IQ2S,
        MmqFormat::IQ2XS,
        MmqFormat::IQ2XXS,
        MmqFormat::IQ1S,
        MmqFormat::IQ1M,
        MmqFormat::Pq2_0,
        MmqFormat::Q2_0,
        MmqFormat::GsqRco3p5,
    ];

    /// Stable tag used in kernel entry names (`grim_mmq_<tag>_...`).
    pub fn tag(self) -> &'static str {
        match self {
            MmqFormat::Q4_0 => "q4_0",
            MmqFormat::Q4_1 => "q4_1",
            MmqFormat::Q5_0 => "q5_0",
            MmqFormat::Q5_1 => "q5_1",
            MmqFormat::Q8_0 => "q8_0",
            MmqFormat::Q2K => "q2k",
            MmqFormat::Q3K => "q3k",
            MmqFormat::Q4K => "q4k",
            MmqFormat::Q5K => "q5k",
            MmqFormat::Q6K => "q6k",
            MmqFormat::IQ4NL => "iq4nl",
            MmqFormat::IQ4XS => "iq4xs",
            MmqFormat::IQ3S => "iq3s",
            MmqFormat::IQ3XXS => "iq3xxs",
            MmqFormat::IQ2S => "iq2s",
            MmqFormat::IQ2XS => "iq2xs",
            MmqFormat::IQ2XXS => "iq2xxs",
            MmqFormat::IQ1S => "iq1s",
            MmqFormat::IQ1M => "iq1m",
            MmqFormat::Pq2_0 => "pq2_0",
            MmqFormat::Q2_0 => "q2_0",
            MmqFormat::GsqRco3p5 => "gsq_rco_3p5",
        }
    }

    /// Elements per quant block (32 for the legacy Q formats, 64 for Q2_0/GSQ, 128 for PQ2_0, 256 for K/I).
    pub fn block_elems(self) -> usize {
        match self {
            MmqFormat::Q4_0
            | MmqFormat::Q4_1
            | MmqFormat::Q5_0
            | MmqFormat::Q5_1
            | MmqFormat::Q8_0
            | MmqFormat::IQ4NL => 32,
            MmqFormat::Q2_0 | MmqFormat::GsqRco3p5 => 64,
            MmqFormat::Pq2_0 => 128,
            _ => 256,
        }
    }

    /// Bytes per quant block.
    pub fn block_bytes(self) -> usize {
        match self {
            MmqFormat::Q4_0 | MmqFormat::IQ4NL => 18,
            MmqFormat::Q4_1 => 20,
            MmqFormat::Q5_0 => 22,
            MmqFormat::Q5_1 => 24,
            MmqFormat::Q8_0 => 34,
            MmqFormat::Q2K => 84,
            MmqFormat::Q3K => 110,
            MmqFormat::Q4K => 144,
            MmqFormat::Q5K => 176,
            MmqFormat::Q6K => 210,
            MmqFormat::IQ4XS => 136,
            MmqFormat::IQ3S => 110,
            MmqFormat::IQ3XXS => 98,
            MmqFormat::IQ2S => 82,
            MmqFormat::IQ2XS => 74,
            MmqFormat::IQ2XXS => 80,
            MmqFormat::IQ1S => 50,
            MmqFormat::IQ1M => 56,
            MmqFormat::Pq2_0 => 34,
            MmqFormat::Q2_0 | MmqFormat::GsqRco3p5 => 18,
        }
    }

    /// Width of one scaled sub-block (16 or 32).
    pub fn sub_width(self) -> usize {
        match self {
            MmqFormat::Q2K
            | MmqFormat::Q3K
            | MmqFormat::Q6K
            | MmqFormat::IQ2XS
            | MmqFormat::IQ2S
            | MmqFormat::IQ1M => 16,
            _ => 32,
        }
    }

    /// Nonzero additive minimum folded against `Q8_1.s` (32-wide sub-blocks).
    pub fn has_min32(self) -> bool {
        matches!(
            self,
            MmqFormat::Q4_1 | MmqFormat::Q5_1 | MmqFormat::Q4K | MmqFormat::Q5K
        )
    }

    /// Nonzero additive minimum on 16-wide sub-blocks (`Q2_K`).
    pub fn has_min16(self) -> bool {
        matches!(self, MmqFormat::Q2K)
    }

    /// Whether the engine is the only kernel for this format. Formats with a
    /// legacy fused GEMV arm in `quantized_matmul` (the K-quants and I-quants)
    /// return false so `mmq_auto_preferred`'s measured crossover governs;
    /// `PQ2_0`, `Q2_0`, and `GsqRco3p5` have dedicated GEMVs and the measured
    /// book decides there too. Only the legacy Block quants (Q4_0..Q5_1) are
    /// engine-only. 2026-12-06: Q4K claimed engine_only=true, which silently
    /// bypassed its m>=64 auto cutoff (gfx1201 [17408,5120]: engine 0.456ms vs
    /// legacy 0.202ms at m=8) — see engine_only_agrees_with_auto_preference.
    pub fn engine_only(self) -> bool {
        matches!(
            self,
            MmqFormat::Q4_0 | MmqFormat::Q4_1 | MmqFormat::Q5_0 | MmqFormat::Q5_1
        )
    }

    /// Tensor storage this format is carried as.
    pub fn storage(self) -> grim_tensor::dtype::Storage {
        use grim_tensor::dtype::{BlockDtype, KQuantScheme, Storage};
        match self {
            MmqFormat::Q4_0 => Storage::Block(BlockDtype::Q4_0),
            MmqFormat::Q4_1 => Storage::Block(BlockDtype::Q4_1),
            // grim-tensor no longer carries Q5_0/Q5_1 as a BlockDtype, so no
            // tensor can reach these engine formats.
            MmqFormat::Q5_0 | MmqFormat::Q5_1 => {
                unreachable!("Q5_0/Q5_1 have no BlockDtype in grim-tensor")
            }
            MmqFormat::Q8_0 => Storage::KQuant(KQuantScheme::Q80),
            MmqFormat::Q2K => Storage::KQuant(KQuantScheme::Q2K),
            MmqFormat::Q3K => Storage::KQuant(KQuantScheme::Q3K),
            MmqFormat::Q4K => Storage::KQuant(KQuantScheme::Q4K),
            MmqFormat::Q5K => Storage::KQuant(KQuantScheme::Q5K),
            MmqFormat::Q6K => Storage::KQuant(KQuantScheme::Q6K),
            MmqFormat::IQ4NL => Storage::KQuant(KQuantScheme::IQ4NL),
            MmqFormat::IQ4XS => Storage::KQuant(KQuantScheme::IQ4XS),
            MmqFormat::IQ3S => Storage::KQuant(KQuantScheme::IQ3S),
            MmqFormat::IQ3XXS => Storage::KQuant(KQuantScheme::IQ3XXS),
            MmqFormat::IQ2S => Storage::KQuant(KQuantScheme::IQ2S),
            MmqFormat::IQ2XS => Storage::KQuant(KQuantScheme::IQ2XS),
            MmqFormat::IQ2XXS => Storage::KQuant(KQuantScheme::IQ2XXS),
            MmqFormat::IQ1S => Storage::KQuant(KQuantScheme::IQ1S),
            MmqFormat::IQ1M => Storage::KQuant(KQuantScheme::IQ1M),
            MmqFormat::Pq2_0 => Storage::Block(BlockDtype::Pq2_0),
            MmqFormat::Q2_0 => Storage::KQuant(KQuantScheme::Q2_0),
            MmqFormat::GsqRco3p5 => Storage::KQuant(KQuantScheme::GsqRco3p5),
        }
    }

    /// Centralized layout description (see [`QuantLayoutDesc`]).
    pub fn desc(self) -> QuantLayoutDesc {
        QuantLayoutDesc {
            block_elems: self.block_elems(),
            block_bytes: self.block_bytes(),
            sub_width: self.sub_width(),
            has_min: self.has_min32() || self.has_min16(),
            codebook_size: match self {
                MmqFormat::IQ4NL | MmqFormat::IQ4XS => 16,
                MmqFormat::IQ3S | MmqFormat::IQ3XXS => 256,
                MmqFormat::IQ2S => 1024,
                MmqFormat::IQ2XS => 512,
                MmqFormat::IQ2XXS | MmqFormat::IQ1S | MmqFormat::IQ1M => 2048,
                MmqFormat::Pq2_0 | MmqFormat::Q2_0 | MmqFormat::GsqRco3p5 => 4,
                _ => 0,
            },
        }
    }

    /// Whether this format is a 256-element super-block format.
    pub fn is_superblock(self) -> bool {
        self.block_elems() == 256
    }

    /// WMMA kernel entry name for a tile config (`64x64` / `64x128` / `128x128`).
    pub fn wmma_entry(self, tile_m: usize, tile_n: usize) -> String {
        format!("grim_mmq_{}_wmma_{}x{}", self.tag(), tile_m, tile_n)
    }

    /// DP4A (RDNA 2) kernel entry name.
    pub fn dp4a_entry(self) -> String {
        format!("grim_mmq_{}_dp4a_64x64", self.tag())
    }

    /// Unified decode GEMV entry name.
    pub fn gemv_entry(self) -> String {
        format!("grim_mmq_{}_gemv", self.tag())
    }
}

// ===========================================================================
// HIP source generation
// ===========================================================================

const PRELUDE: &str = r#"
// ---- zero-rocBLAS RDNA MMQ engine: shared helpers ----
typedef int grim_mmq_v2i __attribute__((ext_vector_type(2)));
typedef int grim_mmq_v4i __attribute__((ext_vector_type(4)));
typedef int grim_mmq_v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int grim_mmq_dot4(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    int r = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r += (int)(signed char)((a >> (8 * i)) & 0xFF) * (int)(signed char)((b >> (8 * i)) & 0xFF);
    }
    return r;
#endif
}

// L2 / MALL CTA swizzle (plan §2 rule 5): 8-wide M groups so adjacent CUs
// share weight tiles in Infinity Cache. Mirrors `tile_geometry::swizzle_tile`.
__device__ __forceinline__ void grim_mmq_swizzle(
    int* cta_m, int* cta_n, int grid_m, int grid_n, int tile_m, int tile_n, int group_m) {
    int pid = blockIdx.y * grid_n + blockIdx.x;
    int tiles_per_group = group_m * grid_n;
    int group = pid / tiles_per_group;
    int first_m = group * group_m;
    int group_rows = min(grid_m - first_m, group_m);
    int idx = pid % tiles_per_group;
    int m = first_m + idx % group_rows;
    int n = idx / group_rows;
    *cta_m = m * tile_m;
    *cta_n = n * tile_n;
}

// Byte-safe unaligned 32-bit read. Block payloads are only 2-byte aligned
// (e.g. 34 B PQ2_0 blocks, qh at offset 2 of Q5_0), and a misaligned dword
// load is not safe without xnack.
__device__ __forceinline__ unsigned int grim_mmq_ld_u32(const unsigned char* p) {
    unsigned int v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ unsigned int grim_mmq_pack4(const signed char* c) {
    return (unsigned int)(unsigned char)c[0]
         | ((unsigned int)(unsigned char)c[1] << 8)
         | ((unsigned int)(unsigned char)c[2] << 16)
         | ((unsigned int)(unsigned char)c[3] << 24);
}

// Signed IQ4_NL codebook (values are exact integers in [-127, 113]).
static const signed char grim_mmq_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
"#;

/// HIP for the per-format 16-element unpacker.
fn unpack_fn(fmt: MmqFormat) -> String {
    let body = match fmt {
        MmqFormat::Q4_0 => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int q = (e < 16) ? (qs[e] & 0xF) : (qs[e - 16] >> 4);
        out[i] = (signed char)(q - 8);
    }
    *sc = d; *mn = 0.0f;
"#
        }
        MmqFormat::Q4_1 => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    float m = fp16_to_float_device(((const unsigned short*)blk)[1]);
    const unsigned char* qs = blk + 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        out[i] = (signed char)((e < 16) ? (qs[e] & 0xF) : (qs[e - 16] >> 4));
    }
    *sc = d; *mn = m;
"#
        }
        MmqFormat::Q5_0 => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    unsigned int qh = grim_mmq_ld_u32(blk + 2);
    const unsigned char* qs = blk + 6;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int q = ((e < 16) ? (qs[e] & 0xF) : (qs[e - 16] >> 4)) | (int)(((qh >> e) & 1u) << 4);
        out[i] = (signed char)(q - 16);
    }
    *sc = d; *mn = 0.0f;
"#
        }
        MmqFormat::Q5_1 => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    float m = fp16_to_float_device(((const unsigned short*)blk)[1]);
    unsigned int qh = grim_mmq_ld_u32(blk + 4);
    const unsigned char* qs = blk + 8;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int q = ((e < 16) ? (qs[e] & 0xF) : (qs[e - 16] >> 4)) | (int)(((qh >> e) & 1u) << 4);
        out[i] = (signed char)q;
    }
    *sc = d; *mn = m;
"#
        }
        MmqFormat::Q8_0 => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const signed char* qs = (const signed char*)(blk + 2);
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = qs[in_sb + i];
    *sc = d; *mn = 0.0f;
"#
        }
        MmqFormat::Q2K => {
            r#"
    const unsigned char* scales = blk;
    const unsigned char* qs = blk + 16;
    float d = fp16_to_float_device(((const unsigned short*)(blk + 80))[0]);
    float dmin = fp16_to_float_device(((const unsigned short*)(blk + 82))[0]);
    int sub = in_sb >> 4;
    unsigned char scb = scales[sub];
    int q_byte = ((sub >> 3) * 32) + ((sub & 1) * 16);
    int sh = 2 * ((sub & 7) >> 1);
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = (signed char)((qs[q_byte + i] >> sh) & 3);
    *sc = d * (float)(scb & 0xF);
    *mn = -dmin * (float)(scb >> 4);
"#
        }
        MmqFormat::Q3K => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)(blk + 108))[0]);
    const unsigned int* scw = (const unsigned int*)(blk + 96);
    unsigned int aux0 = scw[0], aux1 = scw[1], tmp = scw[2];
    unsigned int qw0 = (aux0 & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
    unsigned int qw1 = (aux1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
    unsigned int qw2 = ((aux0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
    unsigned int qw3 = ((aux1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
    int n = in_sb >> 7;
    int j = (in_sb & 127) >> 5;
    int lh = (in_sb & 31) >> 4;
    int l = in_sb & 15;
    int sc_idx = n * 8 + j * 2 + lh;
    unsigned int sc_word = (sc_idx < 4) ? qw0 : ((sc_idx < 8) ? qw1 : ((sc_idx < 12) ? qw2 : qw3));
    int sc_byte = (int)((sc_word >> (8 * (sc_idx & 3))) & 0xFFu);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int qv = (blk[32 + n * 32 + (l + i) + lh * 16] >> (2 * j)) & 3;
        int hm = (blk[(l + i) + lh * 16] >> (j + n * 4)) & 1;
        out[i] = (signed char)(qv - (hm ? 0 : 4));
    }
    *sc = d * (float)(sc_byte - 32);
    *mn = 0.0f;
"#
        }
        MmqFormat::Q4K => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    float dmin = fp16_to_float_device(((const unsigned short*)blk)[1]);
    const unsigned char* scb = blk + 4;
    const unsigned char* qs = blk + 16;
    int n = in_sb >> 6;
    int j = in_sb & 63;
    int l0 = j & 31;
    int hi = j >> 5;
    int is = 2 * n + hi;
    int sc6, mn6;
    if (is < 4) {
        sc6 = scb[is] & 63;
        mn6 = scb[is + 4] & 63;
    } else {
        sc6 = (scb[is + 4] & 0xF) | ((scb[is - 4] >> 6) << 4);
        mn6 = (scb[is + 4] >> 4) | ((scb[is] >> 6) << 4);
    }
    const unsigned char* p = qs + n * 32 + l0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        unsigned char pk = p[i];
        out[i] = (signed char)(hi ? (pk >> 4) : (pk & 0xF));
    }
    *sc = d * (float)sc6;
    *mn = -dmin * (float)mn6;
"#
        }
        MmqFormat::Q5K => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    float dmin = fp16_to_float_device(((const unsigned short*)blk)[1]);
    const unsigned char* scb = blk + 4;
    const unsigned char* qh = blk + 16;
    const unsigned char* qs = blk + 48;
    int n = in_sb >> 6;
    int j = in_sb & 63;
    int l0 = j & 31;
    int hi = j >> 5;
    int is = 2 * n + hi;
    int sc6, mn6;
    if (is < 4) {
        sc6 = scb[is] & 63;
        mn6 = scb[is + 4] & 63;
    } else {
        sc6 = (scb[is + 4] & 0xF) | ((scb[is - 4] >> 6) << 4);
        mn6 = (scb[is + 4] >> 4) | ((scb[is] >> 6) << 4);
    }
    const unsigned char* p = qs + n * 32 + l0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        unsigned char pk = p[i];
        int q = hi ? (pk >> 4) : (pk & 0xF);
        out[i] = (signed char)(q | (((qh[l0 + i] >> is) & 1) << 4));
    }
    *sc = d * (float)sc6;
    *mn = -dmin * (float)mn6;
"#
        }
        MmqFormat::Q6K => {
            r#"
    const unsigned char* ql = blk;
    const unsigned char* qh = blk + 128;
    const signed char* scs = (const signed char*)(blk + 192);
    float d = fp16_to_float_device(((const unsigned short*)(blk + 208))[0]);
    int n = in_sb >> 7;
    int pos = in_sb & 127;
    int qtr = pos >> 5;
    int l0 = pos & 31;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int l = l0 + i;
        int ql_b = ql[n * 64 + l + (((qtr & 1) != 0) ? 32 : 0)];
        int nib = (qtr & 2) ? (ql_b >> 4) : (ql_b & 0xF);
        int qh_b = (qh[n * 32 + l] >> (2 * qtr)) & 3;
        out[i] = (signed char)((nib | (qh_b << 4)) - 32);
    }
    *sc = d * (float)scs[n * 8 + (l0 >> 4) + 2 * qtr];
    *mn = 0.0f;
"#
        }
        MmqFormat::IQ4NL => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int nib = (e < 16) ? (qs[e] & 0xF) : (qs[e - 16] >> 4);
        out[i] = grim_mmq_iq4nl[nib];
    }
    *sc = d; *mn = 0.0f;
"#
        }
        MmqFormat::IQ4XS => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    unsigned short sch = *(const unsigned short*)(blk + 2);
    const unsigned char* scl = blk + 4;
    const unsigned char* qs = blk + 8;
    int ib32 = in_sb >> 5;
    int ls = (int)(((scl[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xF)
                 | (((sch >> (2 * ib32)) & 3) << 4));
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int qb = qs[ib32 * 16 + (e & 15)];
        int nib = ((e & 31) < 16) ? (qb & 0xF) : (qb >> 4);
        out[i] = grim_mmq_iq4nl[nib];
    }
    *sc = d * (float)(ls - 32);
    *mn = 0.0f;
"#
        }
        MmqFormat::IQ3XXS => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    const unsigned char* ss = blk + 66;
    int ib32 = in_sb >> 5;
    unsigned int aux = grim_mmq_ld_u32(ss + 4 * ib32);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int l = (e & 31) >> 3;
        int j = e & 7;
        unsigned int signs = KSIGNS_IQ2XS[(aux >> (7 * l)) & 127];
        unsigned int gv = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + ((j >= 4) ? 1 : 0)]];
        int g = (int)((gv >> (8 * (j & 3))) & 0xFFu);
        out[i] = (signed char)((signs & KMASK_IQ2XS[j]) ? -g : g);
    }
    *sc = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    *mn = 0.0f;
"#
        }
        MmqFormat::IQ3S => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    const unsigned char* qh = blk + 66;
    const unsigned char* signs = blk + 74;
    const unsigned char* scs = blk + 106;
    int ib32 = in_sb >> 5;
    int nib = (ib32 & 1) ? (scs[ib32 >> 1] >> 4) : (scs[ib32 >> 1] & 0xF);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int l = (e & 31) >> 3;
        int j = e & 7;
        int qh_bit = 2 * l + ((j >= 4) ? 1 : 0);
        int idx = (int)qs[ib32 * 8 + qh_bit] | (((qh[ib32] >> qh_bit) & 1) << 8);
        int g = (int)((IQ3S_GRID[idx] >> (8 * (j & 3))) & 0xFFu);
        out[i] = (signed char)(((signs[ib32 * 4 + l] >> j) & 1) ? -g : g);
    }
    *sc = d * (1.0f + 2.0f * (float)nib);
    *mn = 0.0f;
"#
        }
        MmqFormat::IQ2XXS => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 16;
    int ib32 = in_sb >> 5;
    const unsigned char* aux8 = qs + 8 * ib32;
    unsigned int aux32 = grim_mmq_ld_u32(aux8 + 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int l = (e & 31) >> 3;
        int j = e & 7;
        unsigned long long gv = IQ2XXS_GRID[aux8[l]];
        unsigned int signs = KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
        int g = (int)((gv >> (8 * j)) & 0xFFu);
        out[i] = (signed char)((signs & KMASK_IQ2XS[j]) ? -g : g);
    }
    *sc = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
    *mn = 0.0f;
"#
        }
        MmqFormat::IQ2XS => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    const unsigned char* scs = blk + 66;
    int ib32 = in_sb >> 5;
    int l0 = (in_sb & 31) >> 3;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int l = (e & 31) >> 3;
        int j = e & 7;
        unsigned short q_val = *(const unsigned short*)(qs + (ib32 * 4 + l) * 2);
        unsigned long long gv = IQ2XS_GRID[q_val & 511];
        unsigned int signs = KSIGNS_IQ2XS[q_val >> 9];
        int g = (int)((gv >> (8 * j)) & 0xFFu);
        out[i] = (signed char)((signs & KMASK_IQ2XS[j]) ? -g : g);
    }
    int nib = (l0 < 2) ? (scs[ib32] & 0xF) : (scs[ib32] >> 4);
    *sc = d * (0.5f + (float)nib) * 0.25f;
    *mn = 0.0f;
"#
        }
        MmqFormat::IQ2S => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    const unsigned char* signs = blk + 34;
    const unsigned char* qh = blk + 66;
    const unsigned char* scs = blk + 74;
    int ib32 = in_sb >> 5;
    int l0 = (in_sb & 31) >> 3;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int l = (e & 31) >> 3;
        int j = e & 7;
        int idx = (int)qs[ib32 * 4 + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
        unsigned long long gv = IQ2S_GRID[idx];
        int g = (int)((gv >> (8 * j)) & 0xFFu);
        out[i] = (signed char)((signs[ib32 * 4 + l] & (1 << j)) ? -g : g);
    }
    int nib = (l0 >= 2) ? (scs[ib32] >> 4) : (scs[ib32] & 0xF);
    *sc = d * (0.5f + (float)nib) * 0.25f;
    *mn = 0.0f;
"#
        }
        MmqFormat::IQ1S => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    const unsigned char* qh = blk + 34;
    int ib32 = in_sb >> 5;
    unsigned short qh16 = *(const unsigned short*)(qh + ib32 * 2);
    int dsign = (qh16 & 0x8000) ? -1 : 1;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int l = (e & 31) >> 3;
        int j = e & 7;
        int idx = (int)qs[ib32 * 4 + l] | (((qh16 >> (3 * l)) & 7) << 8);
        int g = (signed char)((grim_mmq_iq1s_grid[idx] >> (8 * j)) & 0xFFu);
        out[i] = (signed char)(8 * g + dsign);
    }
    *sc = d * (2.0f * ((qh16 >> 12) & 7) + 1.0f) * 0.125f;
    *mn = 0.0f;
"#
        }
        MmqFormat::Pq2_0 | MmqFormat::Q2_0 => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int q = (qs[e >> 2] >> (2 * (e & 3))) & 3;
        out[i] = (signed char)(q - 1);
    }
    // The -1 bias lives in the codes; adding a -d min term too would count it twice.
    *sc = d; *mn = 0.0f;
"#
        }
        MmqFormat::GsqRco3p5 => {
            r#"
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 2;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int q = (qs[e >> 2] >> (2 * (e & 3))) & 3;
        out[i] = (signed char)(q - 2);
    }
    // The -2 bias lives in the codes (`{-2,-1,0,+1}` codebook).
    *sc = d; *mn = 0.0f;
"#
        }
        MmqFormat::IQ1M => {
            r#"
    const unsigned char* qs = blk;
    const unsigned char* qh = blk + 32;
    const unsigned short* sc16 = (const unsigned short*)(blk + 48);
    unsigned short scale_bits = (unsigned short)((sc16[0] >> 12) | ((sc16[1] >> 8) & 0xF0)
                                | ((sc16[2] >> 4) & 0xF00) | (sc16[3] & 0xF000));
    float d = fp16_to_float_device(scale_bits);
    int ib32 = in_sb >> 5;
    int l0 = (in_sb & 31) >> 3;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = in_sb + i;
        int l = (e & 31) >> 3;
        int j = e & 7;
        int qh_b = qh[ib32 * 2 + (l >> 1)];
        int shift = (l & 1) ? 4 : 8;
        int idx = (int)qs[ib32 * 4 + l] | ((qh_b << shift) & 0x700);
        int g = (signed char)((grim_mmq_iq1s_grid[idx] >> (8 * j)) & 0xFFu);
        int dsign = (qh_b & ((l & 1) ? 0x80 : 0x08)) ? -1 : 1;
        out[i] = (signed char)(8 * g + dsign);
    }
    int sc3 = (sc16[ib32 >> 1] >> (6 * (ib32 & 1) + ((l0 >= 2) ? 3 : 0))) & 7;
    *sc = d * (2.0f * (float)sc3 + 1.0f) * 0.125f;
    *mn = 0.0f;
"#
        }
    };
    format!(
        r#"
__device__ __forceinline__ void grim_mmq_unpack_{tag}(
    const unsigned char* __restrict__ blk, int in_sb,
    signed char* out, float* sc, float* mn) {{{body}}}
"#,
        tag = fmt.tag(),
        body = body
    )
}

/// Unified decode GEMV (all arches): one thread per output column, four
/// int8 MACs per `dot4`, the same 16-element unpack as the MMQ tile loader.
fn gemv_kernel(fmt: MmqFormat) -> String {
    let sub16 = fmt.sub_width() == 16;
    let bps = fmt.block_elems() / 32;
    let body = if sub16 {
        let min_expr = if fmt.has_min16() {
            "resc += mn * da * (float)(grim_mmq_dot4(aq[0], 0x01010101, 0)
                    + grim_mmq_dot4(aq[1], 0x01010101, 0)
                    + grim_mmq_dot4(aq[2], 0x01010101, 0)
                    + grim_mmq_dot4(aq[3], 0x01010101, 0));"
        } else {
            ""
        };
        format!(
            r#"
        float resc = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {{
            signed char codes[16]; float sc, mn;
            grim_mmq_unpack_{tag}(blk, (kb % {bps}) * 32 + half * 16, codes, &sc, &mn);
            const int* aq = (const int*)(ab + 4 + half * 16);
            int idot = 0;
            #pragma unroll
            for (int t = 0; t < 4; ++t) idot = grim_mmq_dot4(aq[t], grim_mmq_pack4(codes + 4 * t), idot);
            resc += da * sc * (float)idot;
            {min_expr}
        }}
        acc += resc;
"#,
            tag = fmt.tag(),
            bps = bps,
            min_expr = min_expr
        )
    } else {
        format!(
            r#"
        int idot = 0;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {{
            signed char codes[16]; float sc, mn;
            grim_mmq_unpack_{tag}(blk, (kb % {bps}) * 32 + half * 16, codes, &sc, &mn);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {{
                idot = grim_mmq_dot4(aq[half * 4 + t], grim_mmq_pack4(codes + 4 * t), idot);
            }}
            if (half == 1) acc += da * sc * (float)idot + mn * sa;
        }}
"#,
            tag = fmt.tag(),
            bps = bps
        )
    };
    format!(
        r#"
extern "C" __global__ __launch_bounds__(128) void grim_mmq_{tag}_gemv(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q,
    float* __restrict__ C,
    int M, int N, int K)
{{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= N || row >= M) return;
    const int n_blocks = K >> 5;
    const long long a_row_bytes = (long long)n_blocks * 36;
    const int b_blocks_per_row = K / {blk_elems};
    const long long b_row_bytes = (long long)b_blocks_per_row * {blk_bytes};
    const unsigned char* ap = A_q81 + (long long)row * a_row_bytes;
    const unsigned char* bp = B_q + (long long)col * b_row_bytes;
    float acc = 0.0f;
    for (int kb = 0; kb < n_blocks; ++kb) {{
        const unsigned char* ab = ap + (long long)kb * 36;
        const int* aq = (const int*)(ab + 4);
        const float da = fp16_to_float_device(((const unsigned short*)ab)[0]);
        const float sa = fp16_to_float_device(((const unsigned short*)ab)[1]);
        const unsigned char* blk = bp + (long long)(kb / {bps}) * {blk_bytes};
{body}    }}
    C[(long long)row * N + col] = acc;
}}
"#,
        tag = fmt.tag(),
        blk_elems = fmt.block_elems(),
        blk_bytes = fmt.block_bytes(),
        bps = bps,
        body = body
    )
}

/// Thread count for one WMMA tile: the smallest that keeps staging valid
/// (two threads per row: `threads/2 >= tile_n`) and gives every warp at least
/// one 16-wide column tile (`tile_n / (wc*16) >= 1` with
/// `wc = (threads/32) / (tile_m/32)`).
pub fn wmma_threads(tile_m: usize, tile_n: usize) -> u32 {
    if tile_m == 32 {
        128u32.max((tile_n * 2) as u32)
    } else if tile_m == 64 && tile_n == 64 {
        128
    } else {
        256
    }
}

/// WMMA MMQ kernel (RDNA 3/4) for one format and N tile.
fn wmma_kernel(fmt: MmqFormat, tile_m: usize, tile_n: usize, add_resid: bool) -> String {
    // Threads are the smallest count that keeps the staging valid and every
    // warp busy; see `wmma_threads`.
    // - 64x64:  128 threads, warp_rows 2, wc 2, 2 column tiles per warp.
    // - 32x64:  128 threads, warp_rows 1, wc 4, 1 column tile per warp.
    // - 32x128: 256 threads (staging needs 128 rows), warp_rows 1, wc 8, 1.
    // - 64x128 / 128x128: 256 threads.
    // Every warp computes a 2 x nt_count grid of 16x16 WMMA tiles.
    let threads = wmma_threads(tile_m, tile_n) as usize;
    // Two threads per staged row. The staging is parameterized for four, but
    // that variant is NOT wired: it was tried to halve the accumulator tile
    // for the VGPR budget and failed the oracle, so only tpr = 2 is used.
    let tpr = 2;
    let dwords = 32 / tpr / 4;
    let warps = threads / 32;
    let warp_rows = tile_m / 32;
    let wc = warps / warp_rows; // warp columns
    let nt_count = tile_n / (wc * 16); // 16x16 tiles per warp in N
    let nt_width = nt_count * 16;
    let sub16 = fmt.sub_width() == 16;
    let sidecar_decl = if sub16 {
        format!(
            "__shared__ float sSc2[2][{tile_n}][2];\n    __shared__ float sMin2[2][{tile_n}][2];"
        )
    } else {
        format!("__shared__ float sSc2[2][{tile_n}];\n    __shared__ float sMin2[2][{tile_n}];")
    };
    let scale_store = if sub16 {
        "if ((k_off & 15) == 0) { sSc[r_idx][k_off >> 4] = sc; sMin[r_idx][k_off >> 4] = mn; }"
    } else {
        "if (k_seg == 0) { sSc[r_idx] = sc; sMin[r_idx] = mn; }"
    };
    let scale_zero = if sub16 {
        "if ((k_off & 15) == 0) { sSc[r_idx][k_off >> 4] = 0.0f; sMin[r_idx][k_off >> 4] = 0.0f; }"
    } else {
        "if (k_seg == 0) { sSc[r_idx] = 0.0f; sMin[r_idx] = 0.0f; }"
    };
    let (a_stage_words, a_stage_zero, b_stage_words, b_stage_zero) = if dwords == 4 {
        (
            "sp[0] = qp[0]; sp[1] = qp[1]; sp[2] = qp[2]; sp[3] = qp[3];",
            "sp[0] = 0u; sp[1] = 0u; sp[2] = 0u; sp[3] = 0u;",
            "sb[0] = grim_mmq_pack4(codes + 0);\n                sb[1] = grim_mmq_pack4(codes + 4);\n                sb[2] = grim_mmq_pack4(codes + 8);\n                sb[3] = grim_mmq_pack4(codes + 12);",
            "sb[0] = 0u; sb[1] = 0u; sb[2] = 0u; sb[3] = 0u;",
        )
    } else {
        (
            "sp[0] = qp[0]; sp[1] = qp[1];",
            "sp[0] = 0u; sp[1] = 0u;",
            "sb[0] = grim_mmq_pack4(codes + 0);\n                sb[1] = grim_mmq_pack4(codes + 4);",
            "sb[0] = 0u; sb[1] = 0u;",
        )
    };
    // The second K=16 half is loaded only after the first WMMA consumed the
    // low fragments, so the two halves' operands are never live together
    // (register-pressure cap; the gfx1201 VGPR gate is the witness).
    let load_hi = r#"
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int* a1p = (const int*)&sA[m_off][16 + lane_h * 8];
                const int* b1p = (const int*)&sB[n_off][16 + lane_h * 8];
                grim_mmq_v2i a1 = {a1p[0], a1p[1]};
                grim_mmq_v2i b1 = {b1p[0], b1p[1]};
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
                const int* a1p = (const int*)&sA[m_off][16];
                const int* b1p = (const int*)&sB[n_off][16];
                grim_mmq_v4i a1 = {a1p[0], a1p[1], a1p[2], a1p[3]};
                grim_mmq_v4i b1 = {b1p[0], b1p[1], b1p[2], b1p[3]};
#endif
"#;
    let wmma_hi = r#"
#if defined(__gfx1200__) || defined(__gfx1201__)
                iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, iacc, false);
#else
                iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc, false);
#endif
"#;
    let epilogue = if sub16 {
        let min16_after = if fmt.has_min16() {
            r#"
                f_acc[mt][nt][e] += sDa[row] * (sMin[col][0] * (float)sSum16[row][0]
                                               + sMin[col][1] * (float)sSum16[row][1]);"#
        } else {
            ""
        };
        format!(
            r#"
            #pragma unroll
            for (int e = 0; e < 8; ++e) {{
                const int row = GRIM_MMQ_CROW(row_base, e, lane_h);
                const int col = wn + nt * 16 + lane_r;
                f_acc[mt][nt][e] += sDa[row] * sSc[col][0] * (float)iacc[e];
            }}
            {load_hi}
            iacc = {{0, 0, 0, 0, 0, 0, 0, 0}};
            {wmma_hi}
            #pragma unroll
            for (int e = 0; e < 8; ++e) {{
                const int row = GRIM_MMQ_CROW(row_base, e, lane_h);
                const int col = wn + nt * 16 + lane_r;
                f_acc[mt][nt][e] += sDa[row] * sSc[col][1] * (float)iacc[e];{min16_after}
            }}
"#,
            load_hi = load_hi,
            wmma_hi = wmma_hi,
            min16_after = min16_after
        )
    } else {
        format!(
            r#"
            {load_hi}
            {wmma_hi}
            #pragma unroll
            for (int e = 0; e < 8; ++e) {{
                const int row = GRIM_MMQ_CROW(row_base, e, lane_h);
                const int col = wn + nt * 16 + lane_r;
                f_acc[mt][nt][e] += sDa[row] * sSc[col] * (float)iacc[e] + sMin[col] * sSa[row];
            }}
"#,
            load_hi = load_hi,
            wmma_hi = wmma_hi
        )
    };
    let sum_stage = if !fmt.has_min16() {
        String::new()
    } else if dwords == 4 {
        r#"sSum16[r_idx][k_off >> 4] = grim_mmq_dot4(qp[0], 0x01010101, 0)
                    + grim_mmq_dot4(qp[1], 0x01010101, 0)
                    + grim_mmq_dot4(qp[2], 0x01010101, 0)
                    + grim_mmq_dot4(qp[3], 0x01010101, 0);"#
            .to_string()
    } else {
        // 8 bytes per thread: sum locally, then fold the neighbouring thread's
        // half so the (k_off & 15) == 0 thread owns the whole 16-wide sum.
        r#"int part = grim_mmq_dot4(qp[0], 0x01010101, 0)
                    + grim_mmq_dot4(qp[1], 0x01010101, 0);
                part += (int)__shfl_down((unsigned int)part, 1);
                if ((k_off & 15) == 0) sSum16[r_idx][k_off >> 4] = part;"#
            .to_string()
    };
    let sum_decl = if fmt.has_min16() {
        format!("__shared__ int sSum162[2][{tile_m}][2];")
    } else {
        String::new()
    };
    let sum_zero = if fmt.has_min16() {
        "if ((k_off & 15) == 0) sSum16[r_idx][k_off >> 4] = 0;"
    } else {
        ""
    };
    let b_scale_guard = scale_store.to_string();
    let suffix = if add_resid { "_resid" } else { "" };
    let resid_param = if add_resid {
        "\n    const float* __restrict__ resid,"
    } else {
        ""
    };
    let store_expr = if add_resid {
        "if (row < M) { const long long oi = (long long)row * N + col; C_split[oi] = f_acc[mt][nt][e] + resid[oi]; }"
    } else {
        "if (row < M) C_split[(long long)row * N + col] = f_acc[mt][nt][e];"
    };

    // Unprefixed aliases into one half of the double-buffered ring, so the
    // staging and epilogue text below needs no per-buffer edits.
    let aliases = |b: &str| {
        let mut a = format!(
            "signed char (*sA)[36] = sA2[{b}];\n            signed char (*sB)[36] = sB2[{b}];\n            float* sDa = sDa2[{b}];\n            float* sSa = sSa2[{b}];",
            b = b
        );
        if sub16 {
            a.push_str(&format!(
                "\n            float (*sSc)[2] = sSc2[{b}];\n            float (*sMin)[2] = sMin2[{b}];",
                b = b
            ));
        } else {
            a.push_str(&format!(
                "\n            float* sSc = sSc2[{b}];\n            float* sMin = sMin2[{b}];",
                b = b
            ));
        }
        if fmt.has_min16() {
            a.push_str(&format!(
                "\n            int (*sSum16)[2] = sSum162[{b}];",
                b = b
            ));
        }
        a
    };
    // One staging group for the ring: `b` is the C++ buffer expression and
    // `ks` the K-block index being staged.
    let stage = |b: &str, ks: &str| {
        format!(
            r#"
        {{
            {aliases}
            if (r_idx < {tile_m}) {{
                const int gm = cta_m + r_idx;
                if (gm < M) {{
                    const unsigned char* ap = A_q81 + (long long)gm * a_row_bytes + (long long)({ks}) * 36;
                    if (k_seg == 0) {{
                        const unsigned int hdr = *(const unsigned int*)ap;
                        sDa[r_idx] = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
                        sSa[r_idx] = fp16_to_float_device((unsigned short)(hdr >> 16));
                    }}
                    const unsigned int* qp = (const unsigned int*)(ap + 4 + k_off);
                    unsigned int* sp = (unsigned int*)&sA[r_idx][k_off];
                    {a_stage_words}
                    {sum_stage}
                }} else {{
                    if (k_seg == 0) {{ sDa[r_idx] = 0.0f; sSa[r_idx] = 0.0f; }}
                    unsigned int* sp = (unsigned int*)&sA[r_idx][k_off];
                    {a_stage_zero}
                    {sum_zero}
                }}
            }}
            {{
                const int gn = cta_n + r_idx;
                if (gn < N) {{
                    const unsigned char* bp = B_q + (long long)gn * b_row_bytes
                        + (long long)(({ks}) / {blks_per_block}) * {blk_bytes};
                    const int in_sb = (({ks}) % {blks_per_block}) * 32 + k_off;
                    signed char codes[16]; float sc, mn;
                    grim_mmq_unpack_{tag}(bp, in_sb, codes, &sc, &mn);
                    {b_scale_guard}
                    unsigned int* sb = (unsigned int*)&sB[r_idx][k_off];
                    {b_stage_words}
                }} else {{
                    {scale_zero}
                    unsigned int* sb = (unsigned int*)&sB[r_idx][k_off];
                    {b_stage_zero}
                }}
            }}
        }}"#,
            aliases = aliases(b),
            ks = ks,
            tile_m = tile_m,
            tag = fmt.tag(),
            blks_per_block = fmt.block_elems() / 32,
            blk_bytes = fmt.block_bytes(),
            a_stage_words = a_stage_words,
            a_stage_zero = a_stage_zero,
            sum_stage = sum_stage,
            sum_zero = sum_zero,
            b_stage_words = b_stage_words,
            b_stage_zero = b_stage_zero,
            scale_zero = scale_zero,
            b_scale_guard = b_scale_guard,
        )
    };

    format!(
        r#"
extern "C" __global__ __launch_bounds__({threads}) void grim_mmq_{tag}_wmma_{tile_m}x{tile_n}{suffix}(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q,
    float* __restrict__ C,{resid_param}
    int M, int N, int K)
{{
    int cta_m, cta_n;
    grim_mmq_swizzle(&cta_m, &cta_n, (M + {tile_m} - 1) / {tile_m}, (N + {tile_n} - 1) / {tile_n}, {tile_m}, {tile_n}, 8);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int wm = (wave / {wc}) * 32;
    const int wn = (wave % {wc}) * {nt_width};

    __shared__ __align__(4) signed char sA2[2][{tile_m}][36];
    __shared__ __align__(4) signed char sB2[2][{tile_n}][36];
    __shared__ float sDa2[2][{tile_m}];
    __shared__ float sSa2[2][{tile_m}];
    {sidecar_decl}
    {sum_decl}

    float f_acc[2][{nt_count}][8];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < {nt_count}; ++nt)
            #pragma unroll
            for (int e = 0; e < 8; ++e) f_acc[mt][nt][e] = 0.0f;

    const int n_blocks = K >> 5;
    const long long a_row_bytes = (long long)n_blocks * 36;
    const int b_blocks_per_row = K / {blk_elems};
    const long long b_row_bytes = (long long)b_blocks_per_row * {blk_bytes};

    // Split-K: grid.z carries (split, splits). The K range is partitioned in
    // 32-element Q8_1 block units, so every boundary is 32-element aligned;
    // each split writes its own [M, N] plane of C, reduced afterwards by
    // grim_split_k_reduction_f32. grid.z == 1 is the unsplit launch: split 0
    // of 1 covers every block and stores into C itself (bit-identical to the
    // pre-split kernel).
    const int split = blockIdx.z;
    const int splits = gridDim.z;
    const int kb_begin = (n_blocks * split) / splits;
    const int kb_end = (n_blocks * (split + 1)) / splits;
    float* __restrict__ C_split = C + (long long)split * (long long)M * N;

    const int r_idx = tid / {tpr};
    const int k_seg = tid % {tpr};
    const int k_off = k_seg * {bytes_per_thr};

    if (kb_begin < kb_end) {{
{stage_prime}
    }}
    __syncthreads();

    for (int kb = kb_begin, buf = 0; kb < kb_end; ++kb, buf ^= 1) {{
        if (kb + 1 < kb_end) {{
{stage_next}
        }}
        {{
            {aliases_buf}

        // One B fragment per N tile, reused by both M tiles.
#if defined(__gfx1200__) || defined(__gfx1201__)
        grim_mmq_v2i bfrag[{nt_count}];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
        grim_mmq_v4i bfrag[{nt_count}];
#endif
        #pragma unroll
        for (int nt = 0; nt < {nt_count}; ++nt) {{
            const int n_off = wn + nt * 16 + lane_r;
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int* b0p = (const int*)&sB[n_off][lane_h * 8];
            bfrag[nt] = {{b0p[0], b0p[1]}};
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
            const int* b0p = (const int*)&sB[n_off][0];
            bfrag[nt] = {{b0p[0], b0p[1], b0p[2], b0p[3]}};
#else
            (void)n_off;
#endif
        }}
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {{
            const int m_off = wm + mt * 16 + lane_r;
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int* a0p = (const int*)&sA[m_off][lane_h * 8];
            grim_mmq_v2i a0 = {{a0p[0], a0p[1]}};
            const int row_base = wm + mt * 16 + lane_h * 8;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
            const int* a0p = (const int*)&sA[m_off][0];
            grim_mmq_v4i a0 = {{a0p[0], a0p[1], a0p[2], a0p[3]}};
            const int row_base = wm + mt * 16;
#else
            const int row_base = wm + mt * 16;
            (void)m_off;
#endif
            #pragma unroll
            for (int nt = 0; nt < {nt_count}; ++nt) {{
                const int n_off = wn + nt * 16 + lane_r;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
                grim_mmq_v8i iacc = {{0, 0, 0, 0, 0, 0, 0, 0}};
#if defined(__gfx1200__) || defined(__gfx1201__)
                iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, bfrag[nt], iacc, false);
#else
                iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bfrag[nt], iacc, false);
#endif
{epilogue}
#endif
            }}
        }}
        }}
        __syncthreads();
    }}

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {{
        #pragma unroll
        for (int nt = 0; nt < {nt_count}; ++nt) {{
            const int col = cta_n + wn + nt * 16 + lane_r;
            if (col < N) {{
                #pragma unroll
                for (int e = 0; e < 8; ++e) {{
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int row = cta_m + wm + mt * 16 + lane_h * 8 + e;
#else
                    const int row = cta_m + wm + mt * 16 + e * 2 + lane_h;
#endif
                    {store_expr}
                }}
            }}
        }}
    }}
}}
"#,
        tag = fmt.tag(),
        suffix = suffix,
        resid_param = resid_param,
        store_expr = store_expr,
        tile_n = tile_n,
        threads = threads,
        tile_m = tile_m,
        tpr = tpr,
        bytes_per_thr = 32 / tpr,
        nt_count = nt_count,
        wc = wc,
        nt_width = nt_width,
        sidecar_decl = sidecar_decl,
        sum_decl = sum_decl,
        blk_elems = fmt.block_elems(),
        blk_bytes = fmt.block_bytes(),
        epilogue = epilogue,
        stage_prime = stage("0", "kb_begin"),
        stage_next = stage("buf ^ 1", "kb + 1"),
        aliases_buf = aliases("buf"),
    )
}

/// DP4A MMQ kernel (RDNA 2; compiles everywhere via `grim_mmq_dot4`).
fn dp4a_kernel(fmt: MmqFormat, add_resid: bool) -> String {
    let sub16 = fmt.sub_width() == 16;
    let sidecar_decl = if sub16 {
        "__shared__ float sSc[64][2];\n    __shared__ float sMin[64][2];"
    } else {
        "__shared__ float sSc[64];\n    __shared__ float sMin[64];"
    };
    let scale_store = if sub16 {
        "sSc[r_idx][k_half] = sc; sMin[r_idx][k_half] = mn;"
    } else {
        "if (k_half == 0) { sSc[r_idx] = sc; sMin[r_idx] = mn; }"
    };
    let scale_zero = if sub16 {
        "sSc[r_idx][k_half] = 0.0f; sMin[r_idx][k_half] = 0.0f;"
    } else {
        "if (k_half == 0) { sSc[r_idx] = 0.0f; sMin[r_idx] = 0.0f; }"
    };
    let sum_stage = if fmt.has_min16() {
        r#"sSum16[r_idx][k_half] = grim_mmq_dot4(qp[0], 0x01010101, 0)
                    + grim_mmq_dot4(qp[1], 0x01010101, 0)
                    + grim_mmq_dot4(qp[2], 0x01010101, 0)
                    + grim_mmq_dot4(qp[3], 0x01010101, 0);"#
    } else {
        ""
    };
    let sum_decl = if fmt.has_min16() {
        "__shared__ int sSum16[64][2];"
    } else {
        ""
    };
    let sum_zero = if fmt.has_min16() {
        "sSum16[r_idx][k_half] = 0;"
    } else {
        ""
    };
    let fold = if sub16 {
        let min16_after = if fmt.has_min16() {
            r#"
                    f_acc[r][c] += sDa[row_base + r]
                        * (sMin[col_base + c][0] * (float)sSum16[row_base + r][0]
                           + sMin[col_base + c][1] * (float)sSum16[row_base + r][1]);"#
        } else {
            ""
        };
        format!(
            r#"
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                    f_acc[r][c] += sDa[row_base + r] * sSc[col_base + c][0] * (float)iacc_lo[r][c];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 8; ++c) {{
                    f_acc[r][c] += sDa[row_base + r] * sSc[col_base + c][1] * (float)iacc_hi[r][c];{min16_after}
                }}
"#,
            min16_after = min16_after
        )
    } else {
        r#"
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                    f_acc[r][c] += sDa[row_base + r] * sSc[col_base + c] * (float)iacc[r][c]
                        + sMin[col_base + c] * sSa[row_base + r];
"#
        .to_string()
    };
    let dot_loop = if sub16 {
        r#"
            int iacc_lo[4][8];
            int iacc_hi[4][8];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 8; ++c) { iacc_lo[r][c] = 0; iacc_hi[r][c] = 0; }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int a4[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) a4[r] = *(const int*)&sA[row_base + r][4 * t];
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int b4 = *(const int*)&sB[col_base + c][4 * t];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) iacc_lo[r][c] = grim_mmq_dot4(a4[r], b4, iacc_lo[r][c]);
                }
            }
            #pragma unroll
            for (int t = 4; t < 8; ++t) {
                int a4[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) a4[r] = *(const int*)&sA[row_base + r][4 * t];
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int b4 = *(const int*)&sB[col_base + c][4 * t];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) iacc_hi[r][c] = grim_mmq_dot4(a4[r], b4, iacc_hi[r][c]);
                }
            }
"#
    } else {
        r#"
            int iacc[4][8];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 8; ++c) iacc[r][c] = 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int a4[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) a4[r] = *(const int*)&sA[row_base + r][4 * t];
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int b4 = *(const int*)&sB[col_base + c][4 * t];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) iacc[r][c] = grim_mmq_dot4(a4[r], b4, iacc[r][c]);
                }
            }
"#
    };
    let suffix = if add_resid { "_resid" } else { "" };
    let resid_param = if add_resid {
        "\n    const float* __restrict__ resid,"
    } else {
        ""
    };
    let store_expr = if add_resid {
        "if (col < N) { const long long oi = (long long)row * N + col; C[oi] = f_acc[r][c] + resid[oi]; }"
    } else {
        "if (col < N) C[(long long)row * N + col] = f_acc[r][c];"
    };
    format!(
        r#"
extern "C" __global__ __launch_bounds__(128) void grim_mmq_{tag}_dp4a_64x64{suffix}(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q,
    float* __restrict__ C,{resid_param}
    int M, int N, int K)
{{
    int cta_m, cta_n;
    grim_mmq_swizzle(&cta_m, &cta_n, (M + 63) >> 6, (N + 63) >> 6, 64, 64, 8);
    const int tid = threadIdx.x;
    const int row_base = (tid & 15) * 4;
    const int col_base = (tid >> 4) * 8;

    __shared__ __align__(4) signed char sA[64][36];
    __shared__ __align__(4) signed char sB[64][36];
    __shared__ float sDa[64];
    __shared__ float sSa[64];
    {sidecar_decl}
    {sum_decl}

    float f_acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) f_acc[r][c] = 0.0f;

    const int n_blocks = K >> 5;
    const long long a_row_bytes = (long long)n_blocks * 36;
    const int b_blocks_per_row = K / {blk_elems};
    const long long b_row_bytes = (long long)b_blocks_per_row * {blk_bytes};

    const int r_idx = tid >> 1;
    const int k_half = tid & 1;

    for (int kb = 0; kb < n_blocks; ++kb) {{
        const int gm = cta_m + r_idx;
        if (gm < M) {{
            const unsigned char* ap = A_q81 + (long long)gm * a_row_bytes + (long long)kb * 36;
            if (k_half == 0) {{
                const unsigned int hdr = *(const unsigned int*)ap;
                sDa[r_idx] = fp16_to_float_device((unsigned short)(hdr & 0xFFFFu));
                sSa[r_idx] = fp16_to_float_device((unsigned short)(hdr >> 16));
            }}
            const unsigned int* qp = (const unsigned int*)(ap + 4 + k_half * 16);
            unsigned int* sp = (unsigned int*)&sA[r_idx][k_half * 16];
            sp[0] = qp[0]; sp[1] = qp[1]; sp[2] = qp[2]; sp[3] = qp[3];
            {sum_stage}
        }} else {{
            if (k_half == 0) {{ sDa[r_idx] = 0.0f; sSa[r_idx] = 0.0f; }}
            unsigned int* sp = (unsigned int*)&sA[r_idx][k_half * 16];
            sp[0] = 0u; sp[1] = 0u; sp[2] = 0u; sp[3] = 0u;
            {sum_zero}
        }}
        {{
            const int gn = cta_n + r_idx;
            if (gn < N) {{
                const unsigned char* bp = B_q + (long long)gn * b_row_bytes
                    + (long long)(kb / {blks_per_block}) * {blk_bytes};
                const int in_sb = (kb % {blks_per_block}) * 32 + k_half * 16;
                signed char codes[16]; float sc, mn;
                grim_mmq_unpack_{tag}(bp, in_sb, codes, &sc, &mn);
                {b_scale_guard}
                unsigned int* sb = (unsigned int*)&sB[r_idx][k_half * 16];
                sb[0] = grim_mmq_pack4(codes + 0);
                sb[1] = grim_mmq_pack4(codes + 4);
                sb[2] = grim_mmq_pack4(codes + 8);
                sb[3] = grim_mmq_pack4(codes + 12);
            }} else {{
                {scale_zero}
                unsigned int* sb = (unsigned int*)&sB[r_idx][k_half * 16];
                sb[0] = 0u; sb[1] = 0u; sb[2] = 0u; sb[3] = 0u;
            }}
        }}
        __syncthreads();
{dot_loop}
{fold}
        __syncthreads();
    }}

    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        const int row = cta_m + row_base + r;
        if (row >= M) continue;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {{
            const int col = cta_n + col_base + c;
            {store_expr}
        }}
    }}
}}
"#,
        tag = fmt.tag(),
        suffix = suffix,
        resid_param = resid_param,
        store_expr = store_expr,
        sidecar_decl = sidecar_decl,
        sum_decl = sum_decl,
        blk_elems = fmt.block_elems(),
        blk_bytes = fmt.block_bytes(),
        blks_per_block = fmt.block_elems() / 32,
        b_scale_guard = if sub16 {
            scale_store.to_string()
        } else {
            format!("if (k_half == 0) {{ {scale_store} }}")
        },
        scale_zero = scale_zero,
        sum_stage = sum_stage,
        sum_zero = sum_zero,
        dot_loop = dot_loop,
        fold = fold,
    )
}

/// The C-row mapping differs between the RDNA 4 and RDNA 3 WMMA C fragments.
const C_ROW_MACRO: &str = r#"
#if defined(__gfx1200__) || defined(__gfx1201__)
#define GRIM_MMQ_CROW(base, e, lh) ((base) + (e))
#else
#define GRIM_MMQ_CROW(base, e, lh) ((base) + (e) * 2 + (lh))
#endif
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_format_has_a_distinct_tag_and_geometry() {
        let mut tags = std::collections::HashSet::new();
        for f in MmqFormat::ALL {
            assert!(tags.insert(f.tag()), "duplicate tag {}", f.tag());
            assert!(
                f.block_elems() % 32 == 0,
                "{}: block_elems {} is not a whole number of 32-wide Q8_1 sub-blocks",
                f.tag(),
                f.block_elems()
            );
            // At least one bit per weight (the sparsest IQ1 block is 50 B / 256).
            assert!(f.block_bytes() >= f.block_elems() / 8);
            assert!(f.sub_width() == 16 || f.sub_width() == 32);
        }
        assert_eq!(tags.len(), MmqFormat::ALL.len());
    }

    #[test]
    fn wmma_threads_keeps_staging_valid_and_warps_busy() {
        for (tile_m, tile_n) in [
            (32usize, 64usize),
            (32, 128),
            (64, 64),
            (64, 128),
            (128, 128),
        ] {
            let threads = wmma_threads(tile_m, tile_n);
            // Two threads per staged row: A rows and B columns both fit.
            assert!(
                threads as usize / 2 >= tile_n.max(tile_m),
                "{tile_m}x{tile_n}: {threads} threads cannot stage the tile"
            );
            // Warp columns divide evenly and each warp owns a column tile.
            let warps = threads / 32;
            let warp_rows = (tile_m / 32) as u32;
            assert_eq!(warps % warp_rows, 0, "{tile_m}x{tile_n}: ragged warp rows");
            let wc = warps / warp_rows;
            assert!(
                tile_n as u32 / (wc * 16) >= 1,
                "{tile_m}x{tile_n}: {threads} threads leave a warp without a column tile"
            );
            // And it is the SMALLEST useful count (128 or 256, never more).
            assert!(threads == 128 || threads == 256, "{threads}");
        }
    }

    #[test]
    fn source_emits_one_unpack_and_four_kernels_per_format() {
        let src = mmq_rdna_source();
        for f in MmqFormat::ALL {
            assert!(
                src.contains(&format!("grim_mmq_unpack_{}(", f.tag())),
                "missing unpack for {}",
                f.tag()
            );
            assert!(src.contains(&f.wmma_entry(32, 64)));
            assert!(src.contains(&f.wmma_entry(64, 64)));
            assert!(src.contains(&f.wmma_entry(64, 128)));
            assert!(src.contains(&f.wmma_entry(128, 128)));
            assert!(src.contains(&f.dp4a_entry()));
            assert!(src.contains(&f.gemv_entry()));
        }
    }

    #[test]
    fn iq1_code_bakes_the_delta_into_the_int8_range() {
        // 8*g +/- 1 with g in {-1,0,1} must fit int8; the whole IQ1 fold rests on it.
        for g in -1i32..=1 {
            for d in [-1i32, 1] {
                let v = 8 * g + d;
                assert!((-128..=127).contains(&v), "8*{g}+{d} = {v} overflows int8");
            }
        }
        let src = mmq_rdna_source();
        for tag in ["iq1s", "iq1m"] {
            let unpack = src
                .split(&format!("grim_mmq_unpack_{tag}("))
                .nth(1)
                .unwrap_or_else(|| panic!("no unpack for {tag}"));
            assert!(
                unpack.contains("8 * g + dsign"),
                "{tag} must bake the delta"
            );
        }
    }

    #[test]
    fn wmma_kernels_never_use_uint4_on_36_byte_rows() {
        let src = mmq_rdna_source();
        // Q8_1 rows are 36 B: 16B vector loads on them would fault. The
        // staging code must use 32-bit words.
        assert!(!src.contains("(const uint4*)ap"));
        assert!(!src.contains("(const uint4*)(ap"));
        assert!(
            src.contains("const unsigned int* qp = (const unsigned int*)(ap + 4 + k_half * 16);")
        );
    }

    #[test]
    fn measured_m_cut_overrides_the_static_window() {
        // Q4_K's static window starts at m=64.
        assert!(!mmq_auto_preferred(MmqFormat::Q4K, 32));
        assert!(mmq_auto_preferred_with(Some(8), MmqFormat::Q4K, 32));
        assert!(!mmq_auto_preferred_with(Some(64), MmqFormat::Q4K, 32));
        assert!(!mmq_auto_preferred_with(None, MmqFormat::Q4K, 32));
    }

    #[test]
    fn m_cut_is_the_last_gemv_winning_m() {
        let s = [
            (2, 10.0, 20.0),
            (4, 10.0, 15.0),
            (8, 10.0, 9.0),
            (16, 10.0, 5.0),
        ];
        assert_eq!(m_cut_from_samples(&s), Some(7));
        // Order independent.
        let s2 = [
            (16, 10.0, 5.0),
            (8, 10.0, 9.0),
            (2, 10.0, 20.0),
            (4, 10.0, 15.0),
        ];
        assert_eq!(m_cut_from_samples(&s2), Some(7));
        // MMQ never wins -> no entry.
        assert_eq!(m_cut_from_samples(&[(2, 1.0, 2.0), (8, 1.0, 3.0)]), None);
        assert_eq!(m_cut_from_samples(&[]), None);
    }

    #[test]
    fn record_m_cut_from_samples_persists_the_measured_crossover() {
        static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("HOME");
        let dir = std::env::temp_dir().join(format!("grim-mcut-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        unsafe { std::env::set_var("HOME", &dir) };

        let samples = [(2usize, 10.0, 20.0), (4, 10.0, 15.0), (8, 10.0, 9.0)];
        let cut = record_m_cut_from_samples("gfx1201", MmqFormat::Q4K, 4096, 4096, &samples);
        assert_eq!(cut, Some(7));
        // Assert on the uncached loader: mmq_m_cut's table is OnceLock-latched.
        let table = load_mcut_table();
        assert_eq!(
            table.get(&mcut_key("gfx1201", MmqFormat::Q4K, 4096, 4096)),
            Some(&7)
        );

        unsafe {
            match prev {
                Some(v) => std::env::set_var("HOME", v),
                None => std::env::remove_var("HOME"),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_preference_follows_the_measured_sweep() {
        // Re-measured 2026-12-05 (event-timed, interleaved): the GEMV/rows_r2
        // path owns the MTP window below these cutoffs.
        assert!(!mmq_auto_preferred(MmqFormat::Q6K, 8));
        assert!(!mmq_auto_preferred(MmqFormat::Q6K, 16));
        assert!(mmq_auto_preferred(MmqFormat::Q6K, 32));
        assert!(mmq_auto_preferred(MmqFormat::Q6K, 1024));
        assert!(!mmq_auto_preferred(MmqFormat::IQ2XS, 16));
        assert!(mmq_auto_preferred(MmqFormat::IQ2XS, 32));
        assert!(mmq_auto_preferred(MmqFormat::Q4K, 64));
        assert!(mmq_auto_preferred(MmqFormat::Q4K, 1024));
        assert!(!mmq_auto_preferred(MmqFormat::Q4K, 32));
        assert!(mmq_auto_preferred(MmqFormat::Q8_0, 32));
        assert!(!mmq_auto_preferred(MmqFormat::Q8_0, 16));
        assert!(mmq_auto_preferred(MmqFormat::Q3K, 256));
        assert!(!mmq_auto_preferred(MmqFormat::Q3K, 512));
        assert!(mmq_auto_preferred(MmqFormat::IQ3XXS, 64));
        assert!(!mmq_auto_preferred(MmqFormat::IQ3XXS, 8));
        assert!(!mmq_auto_preferred(MmqFormat::IQ4XS, 7));
        assert!(!mmq_auto_preferred(MmqFormat::IQ4XS, 8));
        assert!(mmq_auto_preferred(MmqFormat::IQ4XS, 64));
        assert!(mmq_auto_preferred(MmqFormat::IQ4XS, 256));
        // IQ4_NL: conflicting evidence resolved to the default route
        // (2026-12-23 — see the arm comment in mmq_auto_preferred): the
        // 2026-12-13 sweep said the engine wins everywhere, but the
        // 2026-12-17 production-entry (m=64: 2.2x loss) and 2026-12-19
        // bw-compute Table 4 (M=512: 13.59 vs 23.97 TF/s) measurements both
        // keep the fused-dequant default. Only a seeded mcut crossover may
        // override (mcut_prefill_route.rs).
        assert!(!mmq_auto_preferred(MmqFormat::IQ4NL, 1024));
        assert!(!mmq_auto_preferred(MmqFormat::IQ4NL, 8));
        assert!(mmq_auto_preferred(MmqFormat::IQ1M, 16));
        assert!(!mmq_auto_preferred(MmqFormat::IQ2XS, 8));
        assert!(mmq_auto_preferred(MmqFormat::IQ2XS, 32));
        assert!(mmq_auto_preferred(MmqFormat::Q5_0, 8));
        assert!(mmq_auto_preferred(MmqFormat::Pq2_0, 1));
        assert!(mmq_auto_preferred(MmqFormat::Pq2_0, 64));
    }

    #[test]
    fn engine_only_agrees_with_auto_preference() {
        // engine_only() short-circuits the auto table in try_mmq_rdna: a format
        // the table routes to the legacy GEMV at some m must NOT claim
        // engine_only, or the measured cutoff is dead code. Q4K is the witness
        // (measured 2026-12-06 gfx1201 [17408,5120]: engine 0.456ms vs legacy
        // fallthrough 0.202ms at m=8, engine wins from m=32; table says m>=64).
        for fmt in [
            MmqFormat::Q4K,
            MmqFormat::Q5K,
            MmqFormat::Q6K,
            MmqFormat::Q8_0,
            MmqFormat::Q2K,
            MmqFormat::Q3K,
            MmqFormat::IQ2XS,
            MmqFormat::IQ3XXS,
            MmqFormat::IQ4XS,
            MmqFormat::IQ4NL,
            MmqFormat::IQ1S,
            MmqFormat::IQ1M,
        ] {
            let has_gemv_window = [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
                .iter()
                .any(|&m| !mmq_auto_preferred(fmt, m));
            assert!(
                !fmt.engine_only() || !has_gemv_window,
                "{fmt:?}: engine_only=true bypasses mmq_auto_preferred's GEMV window"
            );
        }
        // Boundary (totality): every format is classified exactly one way.
        for fmt in [
            MmqFormat::Q4_0,
            MmqFormat::Q4_1,
            MmqFormat::Q5_0,
            MmqFormat::Q5_1,
            MmqFormat::Q8_0,
            MmqFormat::Q2K,
            MmqFormat::Q3K,
            MmqFormat::Q4K,
            MmqFormat::Q5K,
            MmqFormat::Q6K,
            MmqFormat::IQ4NL,
            MmqFormat::IQ4XS,
            MmqFormat::IQ3S,
            MmqFormat::IQ3XXS,
            MmqFormat::IQ2S,
            MmqFormat::IQ2XS,
            MmqFormat::IQ2XXS,
            MmqFormat::IQ1S,
            MmqFormat::IQ1M,
            MmqFormat::Q2_0,
            MmqFormat::GsqRco3p5,
            MmqFormat::Pq2_0,
        ] {
            let _ = fmt.engine_only();
        }
    }

    #[test]
    fn m_cut_defaults_and_key_shape_match_the_plan() {
        use crate::quantization::GcnArch;
        assert_eq!(default_m_cut(GcnArch::RDNA2), 8);
        assert_eq!(default_m_cut(GcnArch::RDNA3), 4);
        assert_eq!(default_m_cut(GcnArch::RDNA4), 4);
        assert_eq!(
            mcut_key("gfx1201", MmqFormat::Q4K, 100, 257),
            "gfx1201|q4k|128|512"
        );
    }

    #[test]
    fn snapshot_wmma_sources() {
        if std::env::var_os("GRIM_MMQ_SNAPSHOT").is_none() {
            return;
        }
        std::fs::create_dir_all("/tmp/mmq_snap").unwrap();
        for f in [
            MmqFormat::Q4_0,
            MmqFormat::Q4K,
            MmqFormat::IQ1S,
            MmqFormat::Q6K,
        ] {
            for t in [64usize, 128] {
                std::fs::write(
                    format!("/tmp/mmq_snap/{}_64x{t}.hipsrc", f.tag()),
                    wmma_kernel(f, 64, t, false),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn q2k_is_the_only_16_wide_min_format() {
        for f in MmqFormat::ALL {
            assert_eq!(f.has_min16(), f == MmqFormat::Q2K, "{}", f.tag());
            assert_eq!(
                f.has_min32(),
                matches!(
                    f,
                    MmqFormat::Q4_1 | MmqFormat::Q5_1 | MmqFormat::Q4K | MmqFormat::Q5K
                ),
                "{}",
                f.tag()
            );
        }
    }

    #[test]
    fn occupancy_veto_only_downgrades() {
        let fmt = MmqFormat::Q4_0;
        // 128x128 cannot hold a workgroup, 64x128 can: exactly one step down.
        let veto = occupancy_veto(fmt, &fmt.wmma_entry(128, 128), |entry, _| {
            if entry.ends_with("_wmma_128x128") {
                Some(0)
            } else {
                Some(3)
            }
        });
        assert_eq!(veto, fmt.wmma_entry(64, 128));

        // Nothing resident: the smallest tile, never a bigger one.
        let veto = occupancy_veto(fmt, &fmt.wmma_entry(64, 128), |_, _| Some(0));
        assert_eq!(veto, fmt.wmma_entry(64, 64));

        // Unresolved (None) keeps the shape rule's choice.
        let veto = occupancy_veto(fmt, &fmt.wmma_entry(128, 128), |_, _| None);
        assert_eq!(veto, fmt.wmma_entry(128, 128));

        // Never upgrades: a 64x64 shape stays 64x64 with perfect residency.
        let veto = occupancy_veto(fmt, &fmt.wmma_entry(64, 64), |_, _| Some(99));
        assert_eq!(veto, fmt.wmma_entry(64, 64));

        // The DP4A entry is not a WMMA tile and passes through untouched.
        let veto = occupancy_veto(fmt, &fmt.dp4a_entry(), |_, _| Some(0));
        assert_eq!(veto, fmt.dp4a_entry());
    }
}

/// Shared prelude + optional IQ1S lattice + unpack helpers for a specific format list.
/// Used by isolated per-format modules (`mmq_rdna_resid_source_for`, `quant_panel_rdna`,
/// `mixed_qkv_gate_proj`) so they reuse the exact same unpackers without duplicating math.
pub(crate) fn mmq_prelude_and_unpacks(formats: &[MmqFormat]) -> String {
    let mut s = String::with_capacity(16 * 1024);
    s.push_str(
        r#"#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
__device__ __forceinline__ float fp16_to_float_device(unsigned short h) {
    __half hv = *reinterpret_cast<const __half*>(&h);
    return __half2float(hv);
}
"#,
    );
    s.push_str(PRELUDE);
    s.push_str(C_ROW_MACRO);
    let needs_iq1 = formats
        .iter()
        .any(|f| matches!(f, MmqFormat::IQ1S | MmqFormat::IQ1M));
    if needs_iq1 {
        s.push_str("__constant__ unsigned long long grim_mmq_iq1s_grid[2048] = {\n");
        for (i, v) in grim_quant::IQ1S_GRID.iter().enumerate() {
            if i % 4 == 0 {
                s.push_str("    ");
            }
            s.push_str(&format!("0x{v:016x}ull,"));
            if i % 4 == 3 {
                s.push('\n');
            }
        }
        s.push_str("\n};\n");
    }
    let mut emitted = Vec::with_capacity(formats.len());
    for &f in formats {
        if !emitted.contains(&f) {
            emitted.push(f);
            s.push_str(&unpack_fn(f));
        }
    }
    s
}

/// Isolated per-format HIP source for the sibling residual-add MMQ kernels
/// (`grim_mmq_<tag>_{wmma_64x64,wmma_64x128,wmma_128x128,dp4a_64x64}_resid`).
/// Compiled as its own HSACO module so existing `mmq_rdna_source()` ABIs and
/// compile times remain untouched.
pub fn mmq_rdna_resid_source_for(fmt: MmqFormat) -> String {
    let mut s = mmq_prelude_and_unpacks(&[fmt]);
    s.push_str(&wmma_kernel(fmt, 64, 64, true));
    s.push_str(&wmma_kernel(fmt, 64, 128, true));
    s.push_str(&wmma_kernel(fmt, 128, 128, true));
    s.push_str(&dp4a_kernel(fmt, true));
    s
}

/// Full HIP source for the MMQ engine (shared prelude + per-format kernels).
pub fn mmq_rdna_source() -> String {
    let mut s = String::with_capacity(64 * 1024);
    s.push_str(PRELUDE);
    s.push_str(C_ROW_MACRO);
    // 2048-entry IQ1 lattice, emitted from the host table so there is one copy.
    s.push_str("__constant__ unsigned long long grim_mmq_iq1s_grid[2048] = {\n");
    for (i, v) in grim_quant::IQ1S_GRID.iter().enumerate() {
        if i % 4 == 0 {
            s.push_str("    ");
        }
        s.push_str(&format!("0x{v:016x}ull,"));
        if i % 4 == 3 {
            s.push('\n');
        }
    }
    s.push_str("\n};\n");
    for f in MmqFormat::ALL {
        s.push_str(&unpack_fn(f));
        s.push_str(&gemv_kernel(f));
        // Few-row tile for the MTP / verify window: half the rows of 64x64.
        s.push_str(&wmma_kernel(f, 32, 64, false));
        s.push_str(&wmma_kernel(f, 64, 64, false));
        s.push_str(&wmma_kernel(f, 64, 128, false));
        s.push_str(&wmma_kernel(f, 128, 128, false));
        s.push_str(&dp4a_kernel(f, false));
    }
    s
}

/// Whether `auto` mode should route a matmul through the engine.
///
/// Measured on gfx1201, `n = 4096`, `k = 4096`, warm, median of 3
/// (tests/mmq_rdna_bench.rs) against whatever the default path does for that
/// format. Ratio = default time / engine time, so > 1 means the engine wins.
/// Per-format M windows (rows are M = 8, 16, 32, 64, 128, 256, 512, 1024):
///
/// - `Q6_K`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`: win at every M measured.
/// - `Q8_0`: loses at 8 (0.53), ties at 16 (0.99), wins from 32 (1.27-3.41).
/// - `Q4_K` / `Q5_K` / `Q2_K`: lose at 8..32 (0.25-0.82), win from 64
///   (1.01-4.43).
/// - `Q3_K`: wins at 8..256 (1.24-2.19), loses at 512+ (0.92-0.95).
/// - `IQ3_S`: wins at 8..64 (1.22-1.46), ties elsewhere (0.95-1.23).
/// - `IQ3_XXS`: loses at 8..16, ties at 32 (0.97), wins from 64 (7-18x).
/// - `IQ1_S` / `IQ1_M`: lose at 8 (0.72/0.86), win from 16 (1.5-20x).
/// - `IQ4_XS`: wins only at 32..64 (1.5-2.0), loses elsewhere (0.65-0.93).
/// - `IQ4_NL`: loses at every M (0.13-0.54).
/// - `PQ2_0`: the engine wins at every M over its dedicated GEMV
///   (1.93x at 1, 2.47x at 2, 6.7x at 4, 14x at 8, 28x at 16, 54x at 32,
///   105x at 64; the GEMV grid scales with M while the engine tiles it).
/// - The legacy Block formats have no other kernel, so they always use it.
///
/// The windows are shape-scoped (one N/K): they are the measured evidence, not
/// a universal law, which is why they are narrow where the data is mixed.
pub fn mmq_auto_preferred(fmt: MmqFormat, m: usize) -> bool {
    match fmt {
        MmqFormat::Q4_0 | MmqFormat::Q4_1 | MmqFormat::Q5_0 | MmqFormat::Q5_1 => true,
        // Re-measured 2026-12-05 with event-timed interleaved runs (n=k=4096,
        // gfx1201); the old wall-clock table said "always". IQ2_XS: rows_r2
        // wins at m=8 (2.8x) and 16 (1.6x), MMQ at 32 (1.2x) and 64 (2.2x).
        // Q6_K: GEMV wins through 16 (2.1-3.7x), is a tie at 32 (1.11x,
        // unstable) and MMQ wins at 64 (1.6x) - so the switch stays at 32.
        // Q4_K re-measured 2026-12-06 at the 27B shape [17408,5120] (wall
        // clock, interleaved rounds): legacy dot4/WMMA-IU8 wins at m=8
        // (0.203 vs 0.456ms) and m=16 (0.350 vs 0.475ms); engine ties at 32
        // (0.50-0.53 vs 0.50ms) and wins at 64 (1.05-1.18 vs 1.08-1.33ms).
        // Earlier shapes measured engine wins from 64 only; keep the m>=64
        // switch (conservative at the m=32 tie) — see the 4096-shape sweep
        // ratios in the doc comment above for Q6_K/Q8_0.
        MmqFormat::Q6K => m >= 32,
        MmqFormat::IQ2XS => m > 16,
        MmqFormat::IQ2S | MmqFormat::IQ2XXS => true,
        MmqFormat::Q8_0 => m >= 32,
        MmqFormat::Q4K | MmqFormat::Q5K | MmqFormat::Q2K => m >= 64,
        MmqFormat::Q3K => m <= 256,
        MmqFormat::IQ3S => m <= 64,
        MmqFormat::IQ3XXS => m >= 32,
        MmqFormat::IQ1S | MmqFormat::IQ1M => m >= 16,
        // IQ4_XS re-measured 2026-12-08 on gfx1201 (n=16384 k=4096, fixed
        // bandwidth harness, same-session on/off ratios via GRIM_MMQ=all):
        // default arm 273 GB/s @m=4 vs mmq 56 (default wins 4.9x), but mmq
        // 129 @m=8 vs 57 (mmq wins 2.24x), 130 @m=64 vs 65 (2.26x), 28 @m=256
        // vs 19 (1.47x). The old band 32..=64 was measured on the 27B shape and
        // left the m=8 MTP-verify block on the collapsing default arm. The
        // lower edge moves to the measured break-even (m=8); the top is
        // unbounded because the default arm collapses at large m while the
        // engine holds (m=512 unmeasured — the next thing to re-check).
        MmqFormat::IQ4XS => m >= 64,
        // CONFLICTING EVIDENCE, default keeps the fused-dequant route. The
        // 2026-12-13 sweep (gfx1201, n=16384 k=4096) measured the fused-dequant
        // IQ4_NL kernel at 0.038-0.086 TF/s (M=1..256) and the engine winning
        // at every M (26.9 TF/s @ M=512). The 2026-12-19 production-route sweep
        // (rocprofv3 through the quantized_matmul entry, bw-compute Table 4)
        // measured the OPPOSITE at M=512: default 23.97 (best 27.73) vs engine
        // 13.59 (best 15.97) TF/s - a ~280x disagreement on the default arm
        // that smells like different routes under the two harnesses. Until that
        // is resolved, `auto` keeps the default route (status quo when the knob
        // is off); GRIM_IQ_MMQ_PREFILL=1 still forces the engine for a
        // re-measurement. Reconcile before touching this arm again.
        MmqFormat::IQ4NL => false,
        MmqFormat::Pq2_0 => true,
        // M <= 4 keeps dedicated `grim_dot4_q2_0_q80_gemv`; M > 4 routes to MMQ/panel.
        MmqFormat::Q2_0 | MmqFormat::GsqRco3p5 => m > 4,
    }
}

/// Pure policy: a measured crossover fully overrides the static window.
pub fn mmq_auto_preferred_with(cut: Option<usize>, fmt: MmqFormat, m: usize) -> bool {
    match cut {
        Some(c) => m > c,
        None => mmq_auto_preferred(fmt, m),
    }
}

/// Shape-aware choice used by the prefill dispatcher: the persisted measured
/// `m_cut` for this `(arch, format, N, K)` wins over the static format window.
pub fn mmq_auto_preferred_for_shape(
    gpu_target: &str,
    fmt: MmqFormat,
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    mmq_auto_preferred_with(mcut_table_entry(gpu_target, fmt, n, k), fmt, m)
}

/// Static GEMV/MMQ crossover (plan §2.3): 8 on RDNA 2, 4 on RDNA 3/4.
pub fn default_m_cut(arch: GcnArch) -> usize {
    if matches!(arch, GcnArch::RDNA2) { 8 } else { 4 }
}

fn mcut_key(gpu_target: &str, fmt: MmqFormat, n: usize, k: usize) -> String {
    format!(
        "{gpu_target}|{}|{}|{}",
        fmt.tag(),
        n.next_power_of_two(),
        k.next_power_of_two()
    )
}

fn mcut_cache_path() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME")
        .map(|h| std::path::PathBuf::from(h).join(".cache/grim/rocm_mcut_table.json"))
}

fn load_mcut_table() -> std::collections::HashMap<String, usize> {
    let mut out = std::collections::HashMap::new();
    let Some(path) = mcut_cache_path() else {
        return out;
    };
    let Ok(txt) = std::fs::read_to_string(&path) else {
        return out;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return out;
    };
    if let Some(obj) = v.as_object() {
        for (k, val) in obj {
            if let Some(m) = val.as_u64() {
                out.insert(k.clone(), m as usize);
            }
        }
    }
    out
}

/// Runtime GEMV/MMQ crossover for `(gpu_target, format, N, K)`.
///
/// Consumption is always-on: a value persisted by the opt-in tuner
/// (`grim tune --small-m`) in `~/.cache/grim/rocm_mcut_table.json` is used by
/// every process (loaded once via `OnceLock`); [`default_m_cut`] applies only
/// when no measured value exists for the shape.
pub fn mmq_m_cut(gpu_target: &str, fmt: MmqFormat, n: usize, k: usize) -> usize {
    mcut_table_entry(gpu_target, fmt, n, k)
        .unwrap_or_else(|| default_m_cut(crate::quantization::gcn_arch(gpu_target)))
}

/// The persisted measured crossover for this exact shape, if any.
fn mcut_table_entry(gpu_target: &str, fmt: MmqFormat, n: usize, k: usize) -> Option<usize> {
    static TABLE: std::sync::OnceLock<std::collections::HashMap<String, usize>> =
        std::sync::OnceLock::new();
    TABLE
        .get_or_init(load_mcut_table)
        .get(&mcut_key(gpu_target, fmt, n, k))
        .copied()
}

/// Persist one measured crossover so later sessions reuse it.
pub fn record_m_cut(
    gpu_target: &str,
    fmt: MmqFormat,
    n: usize,
    k: usize,
    m_cut: usize,
) -> std::io::Result<()> {
    let Some(path) = mcut_cache_path() else {
        return Ok(());
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut table = load_mcut_table();
    table.insert(mcut_key(gpu_target, fmt, n, k), m_cut);
    let obj: serde_json::Map<String, serde_json::Value> = table
        .into_iter()
        .map(|(k, v)| (k, serde_json::Value::from(v)))
        .collect();
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&serde_json::Value::Object(obj)).unwrap_or_default(),
    )
}

/// Crossover from measured samples `(m, t_gemv_us, t_mmq_us)`.
///
/// Rule (plan §2.3): the last m where GEMV still wins - the smallest m minus
/// one at which `t_mmq < t_gemv`. `None` when MMQ never wins.
pub fn m_cut_from_samples(samples: &[(usize, f64, f64)]) -> Option<usize> {
    let mut sorted: Vec<(usize, f64, f64)> = samples.to_vec();
    sorted.sort_by_key(|s| s.0);
    sorted
        .into_iter()
        .find(|(_, t_gemv, t_mmq)| t_mmq < t_gemv)
        .map(|(m, _, _)| m.saturating_sub(1))
}

/// `record_m_cut` caller for the tuning driver: derive the crossover from
/// measured samples and persist it.
pub fn record_m_cut_from_samples(
    gpu_target: &str,
    fmt: MmqFormat,
    n: usize,
    k: usize,
    samples: &[(usize, f64, f64)],
) -> Option<usize> {
    let cut = m_cut_from_samples(samples)?;
    let _ = record_m_cut(gpu_target, fmt, n, k, cut);
    Some(cut)
}

/// Map a tensor storage description onto an engine format, if covered.
pub fn mmq_format_for(storage: &grim_tensor::dtype::Storage) -> Option<MmqFormat> {
    use grim_tensor::dtype::{BlockDtype, KQuantScheme, Storage};
    match storage {
        Storage::KQuant(s) => Some(match s {
            KQuantScheme::Q80 => MmqFormat::Q8_0,
            KQuantScheme::Q2K => MmqFormat::Q2K,
            KQuantScheme::Q3K => MmqFormat::Q3K,
            KQuantScheme::Q4K => MmqFormat::Q4K,
            KQuantScheme::Q5K => MmqFormat::Q5K,
            KQuantScheme::Q6K => MmqFormat::Q6K,
            KQuantScheme::IQ4NL => MmqFormat::IQ4NL,
            KQuantScheme::IQ4XS => MmqFormat::IQ4XS,
            KQuantScheme::IQ3S => MmqFormat::IQ3S,
            KQuantScheme::IQ3XXS => MmqFormat::IQ3XXS,
            KQuantScheme::IQ2S => MmqFormat::IQ2S,
            KQuantScheme::IQ2XS => MmqFormat::IQ2XS,
            KQuantScheme::IQ2XXS => MmqFormat::IQ2XXS,
            KQuantScheme::IQ1S => MmqFormat::IQ1S,
            KQuantScheme::IQ1M => MmqFormat::IQ1M,
            KQuantScheme::Q2_0 => MmqFormat::Q2_0,
            // GsqRco3p5 is repacked to a CityCrow u4-lane blob on upload by `from_cpu_bytes`
            // (`device/quant/mod.rs:463`); do not route that blob into raw-18B MMQ kernels.
            KQuantScheme::GsqRco3p5 => return None,
        }),
        Storage::Block(b) => Some(match b {
            BlockDtype::Q4_0 => MmqFormat::Q4_0,
            BlockDtype::Q4_1 => MmqFormat::Q4_1,
            BlockDtype::Pq2_0 => MmqFormat::Pq2_0,
            _ => return None,
        }),
        _ => None,
    }
}

/// Entry-point selection for a launch.
pub fn mmq_entry(fmt: MmqFormat, arch: GcnArch, m: usize, n: usize) -> String {
    // Diagnostic override: force the register-tiled DP4A kernel on any arch.
    if std::env::var_os("GRIM_MMQ_FORCE_DP4A").is_some() {
        return fmt.dp4a_entry();
    }
    match arch {
        GcnArch::RDNA2 | GcnArch::RDNA1 => fmt.dp4a_entry(),
        _ => {
            let (tm, tn) = mmq_tile(arch, m, n);
            fmt.wmma_entry(tm, tn)
        }
    }
}

/// The WMMA tile `mmq_entry` picks for a shape: the launcher's grid must match
/// it exactly, so this is the single source of truth for both.
pub fn mmq_tile(arch: GcnArch, m: usize, n: usize) -> (usize, usize) {
    match arch {
        GcnArch::RDNA2 | GcnArch::RDNA1 => (64, 64),
        _ => {
            if m <= 32 {
                // Few-row window (MTP / verify): the 32-row tile does half the
                // fixed WMMA work of the 64-row one.
                (32, 64)
            } else if m >= 256 && n >= 128 {
                (128, 128)
            } else if n >= 128 {
                (64, 128)
            } else {
                (64, 64)
            }
        }
    }
}

/// Hard cap on the automatic MMQ WMMA split-K factor.
pub const MMQ_SPLITK_MAX: usize = 8;
/// Minimum K work per split: 512 elements (16 Q8_1 blocks).
const MMQ_SPLITK_MIN_KB: usize = 16;

/// Whether [`mmq_split_k_for`] drives the production MMQ WMMA route.
///
/// Measured 2026-12-20 on gfx1201 (paired, interleaved, min-of-medians, 7
/// reps x 5 rounds; see `tests/mmq_splitk_parity.rs`): split-K wins big when
/// the unsplit grid is tiny - Q2_K 64x512x8192 301 -> 73 us at splits=8,
/// IQ4_NL 64x512x8192 620 -> 104 us - but loses once the grid already fills
/// the CUs: Q2_K 256x4096x4096 315 -> 514 us at splits=2 and IQ4_NL
/// 64x5120x17408 1477 -> 2010 us on the auto factor. NOT every paired arm
/// improves, so the automatic route stays OFF; `GRIM_MMQ_SPLITK=<n>` still
/// pins the factor for experiments and the parity gate.
pub const MMQ_SPLITK_AUTO_ENABLED: bool = false;

/// Split-K factor for one MMQ WMMA launch.
///
/// The grid is split only when the unsplit `(x, y)` grid underfills the
/// device: `target = cu_count * blocks_per_cu` resident workgroups is what the
/// CUs can hold and `grid_ctas` is what one K pass gives. The factor is the
/// largest power of two covering the shortfall, capped at [`MMQ_SPLITK_MAX`],
/// never giving a split less than 512 K elements, and always dividing
/// `k_blocks` so every split gets the same K range - in 32-element Q8_1 block
/// units, so every boundary is 32-element aligned by construction. When K is a
/// whole number of 256-element superblocks (`k_blocks % 8 == 0`) each split
/// must also be a whole number of superblocks, so a superblock is never cut.
///
/// Returns 1 when the grid already fills the device or K is too short.
pub fn mmq_split_k_for(
    grid_ctas: usize,
    k_blocks: usize,
    cu_count: usize,
    blocks_per_cu: usize,
) -> usize {
    if grid_ctas == 0 || k_blocks == 0 || cu_count == 0 {
        return 1;
    }
    let target = cu_count.saturating_mul(blocks_per_cu.max(1));
    if grid_ctas >= target {
        return 1;
    }
    let want = target / grid_ctas;
    let mut splits = 1;
    while splits * 2 <= want && splits * 2 <= MMQ_SPLITK_MAX {
        splits *= 2;
    }
    while splits > 1 {
        let per_split = k_blocks / splits;
        let ok = k_blocks % splits == 0
            && per_split >= MMQ_SPLITK_MIN_KB
            && !(k_blocks % 8 == 0 && per_split % 8 != 0);
        if ok {
            break;
        }
        splits /= 2;
    }
    splits
}

/// `GRIM_MMQ_SPLITK=0|<n>` override for the MMQ WMMA split-K factor.
///
/// `0` disables split-K; `n` pins the factor (the caller still clamps it to the
/// K depth and the VRAM budget). Read per launch - not latched - so an A/B
/// harness can toggle it inside one process. An unparsable value is ignored.
pub fn mmq_split_k_env_override() -> Option<usize> {
    std::env::var("GRIM_MMQ_SPLITK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

/// Share of free VRAM the split-K partials may occupy: one quarter.
pub const MMQ_SPLITK_VRAM_DIVISOR: u64 = 4;

/// Clamp `splits` so the `[splits, m, n]` f32 partials stay under
/// `1 / MMQ_SPLITK_VRAM_DIVISOR` of `free_bytes` (the target is a 16 GB
/// consumer card; at m=4096, n=14336, splits=4 the partials alone are ~0.94 GB).
///
/// Returns `(splits, clamped)`; `clamped` tells the caller to print the change.
pub fn mmq_split_k_vram_clamp(splits: usize, m: usize, n: usize, free_bytes: u64) -> (usize, bool) {
    let budget = free_bytes / MMQ_SPLITK_VRAM_DIVISOR;
    let bytes = |s: usize| (s as u64).saturating_mul(m as u64).saturating_mul(n as u64) * 4;
    let mut clamped = splits;
    while clamped > 1 && bytes(clamped) > budget {
        clamped /= 2;
    }
    (clamped, clamped != splits)
}

/// Opt-in occupancy veto for the WMMA tile choice
/// (`GRIM_MMQ_OCCUPANCY_TILES`).
fn occupancy_tiles_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MMQ_OCCUPANCY_TILES").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

/// Downgrade-only occupancy veto for a shape-rule choice.
///
/// `blocks_per_processor(entry, threads)` is HIP's measured answer
/// (`RocmDevice::kernel_max_blocks_per_cu`). A tile is kept when it is
/// resident or not resolved yet (`None`); it is stepped DOWN only when it
/// measurably cannot hold a single workgroup. The ladder never upgrades: grid
/// fill dominates the tile choice at small M/N, and this guard exists for a
/// future register regression, not to retune.
fn occupancy_veto(
    fmt: MmqFormat,
    base: &str,
    blocks_per_processor: impl Fn(&str, u32) -> Option<u32>,
) -> String {
    if !base.contains("_wmma_") {
        return base.to_string();
    }
    let ladder: &[(usize, usize)] = if base.ends_with("_wmma_128x128") {
        &[(128, 128), (64, 128), (64, 64), (32, 64)]
    } else if base.ends_with("_wmma_64x128") {
        &[(64, 128), (64, 64), (32, 64)]
    } else if base.ends_with("_wmma_32x64") {
        &[(32, 64)]
    } else {
        &[(64, 64), (32, 64)]
    };
    for &(tile_m, tile_n) in ladder {
        let entry = fmt.wmma_entry(tile_m, tile_n);
        let threads = wmma_threads(tile_m, tile_n);
        match blocks_per_processor(&entry, threads) {
            Some(0) => continue,
            _ => return entry,
        }
    }
    fmt.wmma_entry(64, 64)
}

/// [`mmq_entry`] with the occupancy veto applied.
///
/// Default OFF: without `GRIM_MMQ_OCCUPANCY_TILES` this is exactly
/// [`mmq_entry`]. Measured on gfx1201 today, every WMMA tile is resident
/// (14 / 7 / 4 workgroups per processor for 64x64 / 64x128 / 128x128), so the
/// veto changes nothing until a kernel's registers regress past the point
/// where a workgroup fits.
pub fn mmq_entry_with_occupancy(
    fmt: MmqFormat,
    arch: GcnArch,
    m: usize,
    n: usize,
    blocks_per_processor: impl Fn(&str, u32) -> Option<u32>,
) -> String {
    let base = mmq_entry(fmt, arch, m, n);
    if !occupancy_tiles_enabled() {
        return base;
    }
    occupancy_veto(fmt, &base, blocks_per_processor)
}

/// Sibling residual-add entry-point selection covering all 4 tile shapes
/// (`wmma_64x64_resid`, `wmma_64x128_resid`, `wmma_128x128_resid`, `dp4a_64x64_resid`).
pub fn mmq_entry_resid(fmt: MmqFormat, arch: GcnArch, m: usize, n: usize) -> String {
    format!("{}_resid", mmq_entry(fmt, arch, m, n))
}

/// Separate panel-band crossover (`M_cut_panel`) keyed with `"panel:"` prefix
/// so existing `m_cut` JSON files remain 100% backward-compatible.
///
/// Opt-in (`GRIM_QUANT_PANEL=1`) until measured on `gfx1201`.
pub fn default_m_cut_panel(_arch: GcnArch) -> usize {
    32
}

pub fn mcut_panel_key(gpu_target: &str, fmt: MmqFormat, n: usize, k: usize) -> String {
    format!(
        "panel:{gpu_target}:{}:{}:{}",
        fmt.tag(),
        n.next_power_of_two(),
        k.next_power_of_two()
    )
}

pub fn quant_panel_enabled() -> bool {
    matches!(
        std::env::var("GRIM_QUANT_PANEL").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

fn panel_mcut_table() -> &'static std::sync::Mutex<std::collections::HashMap<String, usize>> {
    static PANEL_TABLE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, usize>>,
    > = std::sync::OnceLock::new();
    PANEL_TABLE.get_or_init(|| std::sync::Mutex::new(load_mcut_table()))
}

pub fn mmq_m_cut_panel(
    arch: GcnArch,
    gpu_target: &str,
    fmt: MmqFormat,
    n: usize,
    k: usize,
) -> usize {
    let key = mcut_panel_key(gpu_target, fmt, n, k);
    let table = panel_mcut_table().lock().unwrap_or_else(|e| e.into_inner());
    table
        .get(&key)
        .copied()
        .unwrap_or_else(|| default_m_cut_panel(arch))
}

pub fn record_m_cut_panel(
    gpu_target: &str,
    fmt: MmqFormat,
    n: usize,
    k: usize,
    m_cut_panel: usize,
) {
    let key = mcut_panel_key(gpu_target, fmt, n, k);
    let mut table = panel_mcut_table().lock().unwrap_or_else(|e| e.into_inner());
    table.insert(key, m_cut_panel);
}

/// Minimal standalone source for a bench arm: the prelude plus ONLY the
/// requested (format, tile) WMMA kernels, for `RocmDevice::launch_from_source`
/// experiments that must not pay the whole engine's compile time. Callers must
/// list every format whose unpack function is used; shared constants a format
/// needs (e.g. the IQ1 lattice) are not emitted here.
pub fn mmq_bench_source(fmts: &[MmqFormat], tiles: &[(usize, usize)]) -> String {
    let mut s = String::new();
    // Mirror the aggregate TU's shared prelude so standalone compilation sees
    // the same device helpers (fp16_to_float_device, ...).
    s.push_str(crate::kernels::shared_device_fns::KERNEL_SOURCE);
    s.push_str(PRELUDE);
    s.push_str(C_ROW_MACRO);
    for &f in fmts {
        s.push_str(&unpack_fn(f));
        for &(tm, tn) in tiles {
            s.push_str(&wmma_kernel(f, tm, tn, false));
        }
    }
    s
}

#[cfg(test)]
mod engine_size_probe {
    /// Diagnostic: how much HIP source the full engine emits (the aggregate's
    /// compile cost is driven by this, not by the 2.1k lines of Rust that
    /// generate it). `cargo test -p grim-backend-rocm --lib engine_size -- --nocapture`
    #[test]
    fn engine_size_probe_prints_source_bytes() {
        let full = super::mmq_rdna_source();
        let one = super::mmq_bench_source(&[super::MmqFormat::IQ3XXS], &[(128, 128)]);
        println!(
            "[mmq-size] full engine source = {} bytes ({} lines); one format + one tile = {} bytes",
            full.len(),
            full.lines().count(),
            one.len()
        );
    }
}
