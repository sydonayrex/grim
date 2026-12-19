//! GreyRook: W = IQ3_XXS, A = FP8. The corvid form for the low-bit weight
//! format: the 3.06 bpw IQ3_XXS bank stays resident and is decoded to E4M3
//! inside the kernel for the FP8 WMMA, instead of being requantized to an
//! 8-bit resident copy.
//!
//! Structure (all from the grim-kernel ladder):
//! - IceRaven's persistent, pair-striding dispatch with the pair-count-adaptive
//!   wave count; one activation row per pair, so only C row 0 is live.
//! - A = FP8 E4M3 (the same encode the WhiteRaven base uses), built from raw
//!   dwords in ISA order: lane l supplies A[0][8*(l/16)+e] - one row, so every
//!   lane feeds row 0 and no LDS staging or wave barrier is needed.
//! - B = IQ3_XXS decoded in-register. The grid bytes are odd integers 1..15,
//!   exactly representable in E4M3, so a block-local LDS table indexed by
//!   `(grid_index, 4-bit sign mask)` returns the four E4M3 codes of one grid
//!   entry - two table reads per WMMA fragment instead of eight per-element
//!   conversions.
//! - The affine weight scale is exact: a 256-weight block has one f16 `d` and
//!   eight per-32 scales `(16 + s4)/32`. The WMMA accumulates the raw
//!   `grid*sign` dot per 32-block, so `facc_blk += ((16+s4)/32) * dot` and one
//!   `d` multiply per 256-block reconstructs the exact value (no approximation
//!   beyond the E4M3 activation itself).
//!
//! The exactness gate is `tests/grey_rook_parity.rs`: an FP64 oracle built
//! from `grim_quant::dequant_iq3xxs` and the same E4M3 activation rounding.

pub const GREY_ROOK_KERNEL_SOURCE: &str = r#"
// --- GreyRook: IQ3_XXS weights through the FP8 WMMA --------------------------
// Included after charon.rs: uses IQ3XXS_GRID, KSIGNS_IQ2XS and
// grim_wr_f32_to_fp8 from that TU.
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef int grim_gr_v2i __attribute__((ext_vector_type(2)));
typedef float grim_gr_v8f __attribute__((ext_vector_type(8)));

// LDS table: entry [(grid_index << 4) | sign_mask] holds the four E4M3 codes
// of that grid point with the sign bits applied. Grid bytes are odd 1..15.
#define GRIM_GR_LUT_ENTRIES 4096

// B fragment of four E4M3 codes per dword: index and sign-nibble source differ
// per format (IQ3_XXS: 8-bit grid index + KSIGNS; IQ3_S: 9-bit index with the
// qh bit, signs nibbles straight from the signs dword).
__device__ __forceinline__ void gritn_fp8_frag(
    const unsigned int* s_lut,
    unsigned int b0, unsigned int b1, int l8,
    unsigned int aux, unsigned int qh, int fmt, grim_gr_v2i& bf)
{
    unsigned int i0 = b0, i1 = b1, nx, ny;
    if (fmt == 1) {
        i0 |= ((qh >> (2 * l8)) & 1u) << 8;
        i1 |= ((qh >> (2 * l8 + 1)) & 1u) << 8;
        const unsigned int sg8 = (aux >> (8 * l8)) & 0xFFu;
        nx = sg8 & 15u;
        ny = sg8 >> 4;
    } else {
        const unsigned int sg = KSIGNS_IQ2XS[(aux >> (7 * l8)) & 127];
        nx = sg & 15u;
        ny = sg >> 4;
    }
    // Expand the 4-bit sign mask to one 0x80 per byte (mul+and+shift) and
    // flip those sign bits - the table holds grid codes only.
    bf.x = (int)(s_lut[i0] ^ (((nx * 0x00204081u) & 0x01010101u) << 7));
    bf.y = (int)(s_lut[i1] ^ (((ny * 0x00204081u) & 0x01010101u) << 7));
}

// Per-32 weight scale: IQ3_XXS packs a 4-bit scale in bits 28..31 of the aux
// word and scales by (0.5+s4)/2; IQ3_S keeps a scale byte per 64 weights whose
// lo/hi nibble is (1 + 2*nib).
__device__ __forceinline__ void gritn_fp8_scale(
    unsigned int aux, unsigned int scb, int ib32, int fmt, float& w)
{
    if (fmt == 1) {
        const unsigned int nib = (ib32 & 1) ? (scb >> 4) : (scb & 15u);
        w = 1.0f + 2.0f * (float)nib;
    } else {
        w = (0.5f + (float)(aux >> 28)) * 0.5f;
    }
}

extern "C" __global__ void grim_grey_rook_moe_dispatch(
    const float* __restrict__ activations,       // [batch, hidden]
    const unsigned char* __restrict__ gate_blob, // IQ3_XXS, expert-strided [n][k]
    const unsigned char* __restrict__ up_blob,
    const unsigned char* __restrict__ down_blob,
    const unsigned int* __restrict__ router_tokens,   // [num_pairs]
    const unsigned int* __restrict__ router_experts,  // [num_pairs]
    const float* __restrict__ router_weights,         // [num_pairs] (caller's reduce)
    float* __restrict__ pair_out,                     // [num_pairs, hidden]
    int hidden, int inter, int num_pairs,
    unsigned long long gate_stride,   // bytes per expert in gate/up blobs
    unsigned long long down_stride,   // bytes per expert in down blob
    int fmt)                          // 0 = IQ3_XXS (98 B/256), 1 = IQ3_S (110 B/256)
{
    if ((hidden & 255) || (inter & 255)) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int nwaves = blockDim.x >> 5;
    (void)router_weights;

    extern __shared__ __align__(16) unsigned char gr_smem[];
    const int lut_entries = (fmt == 1) ? 512 : 256;
    unsigned int* s_lut = (unsigned int*)gr_smem;           // lut_entries u32
    unsigned char* s_xc = (unsigned char*)(s_lut + lut_entries); // hidden fp8
    float* s_act = (float*)(s_xc + hidden);                 // inter
    unsigned char* s_bc = (unsigned char*)(s_act + inter);  // inter fp8

    // Build the decode table once per block (independent of the pair).
    // IQ3_XXS: 256 grid entries, 4 unsigned bytes each. IQ3_S: 512 entries,
    // 4 SIGNED bytes each (the sign lives in the grid, not only the mask).
    for (int i = tid; i < lut_entries; i += blockDim.x) {
        unsigned int word = 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v;
            if (fmt == 1) v = (float)(signed char)IQ3S_GRID_B[i][e];
            else v = (float)(unsigned char)((IQ3XXS_GRID[i] >> (8 * e)) & 0xFFu);
            word |= grim_wr_f32_to_fp8(v) << (8 * e);
        }
        s_lut[i] = word;
    }
    __syncthreads();

    const int hb = hidden / 256;   // 256-blocks for gate/up
    const int ib = inter / 256;    // 256-blocks for down
    const int bb = (fmt == 1) ? 110 : 98;   // bytes per 256-weight block

    for (int pair = blockIdx.x; pair < num_pairs; pair += gridDim.x) {
        __syncthreads();
        const int tok = (int)router_tokens[pair];
        const int exp = (int)router_experts[pair];
        const float* a = activations + (unsigned long long)tok * hidden;
        const unsigned char* gb = gate_blob + (unsigned long long)exp * gate_stride;
        const unsigned char* ub = up_blob   + (unsigned long long)exp * gate_stride;
        const unsigned char* db = down_blob + (unsigned long long)exp * down_stride;

        // `+ 0.0f` canonicalizes -0.0 to +0.0: E4M3 0x80 (negative zero) is
        // read as NaN by the fp8 MMA, and silu() returns exactly -0.0 for
        // large negative inputs.
        for (int i = tid; i < hidden; i += blockDim.x) s_xc[i] = grim_wr_f32_to_fp8(a[i] + 0.0f);
        __syncthreads();

        const unsigned int* xw = (const unsigned int*)s_xc;

        // gate|up: N = inter, K = hidden.
        {
            const int groups = inter / 64;
            for (int grp = wave; grp < groups; grp += nwaves) {
                const unsigned char* gc[4];
                const unsigned char* uc[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int col = grp * 64 + t * 16 + (lane & 15);
                    gc[t] = gb + (unsigned long long)col * hb * bb;
                    uc[t] = ub + (unsigned long long)col * hb * bb;
                }
                grim_gr_v8f ag[4], au[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { ag[t][j] = 0.0f; au[t][j] = 0.0f; }
                }
                float fg[4], fu[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) { fg[t] = 0.0f; fu[t] = 0.0f; }
                for (int blk = 0; blk < hb; ++blk) {
                    float dg[4], du[4];
                    float fb_g[4], fb_u[4];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        dg[t] = fp16_to_float_device(((const unsigned short*)gc[t])[0]);
                        du[t] = fp16_to_float_device(((const unsigned short*)uc[t])[0]);
                        fb_g[t] = 0.0f;
                        fb_u[t] = 0.0f;
                    }
                    #pragma unroll
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        unsigned int qg0[4], qg1[4], aux_g[4], qh_g[4], sc_g[4];
                        unsigned int qu0[4], qu1[4], aux_u[4], qh_u[4], sc_u[4];
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const unsigned char* p = gc[t] + 2 + ib32 * 8;
                            __builtin_memcpy(&qg0[t], p, 4);
                            __builtin_memcpy(&qg1[t], p + 4, 4);
                            const unsigned char* pu = uc[t] + 2 + ib32 * 8;
                            __builtin_memcpy(&qu0[t], pu, 4);
                            __builtin_memcpy(&qu1[t], pu + 4, 4);
                            if (fmt == 1) {
                                // IQ3_S: signs dword, 9th index bit, scale byte.
                                __builtin_memcpy(&aux_g[t], gc[t] + 74 + ib32 * 4, 4);
                                __builtin_memcpy(&aux_u[t], uc[t] + 74 + ib32 * 4, 4);
                                qh_g[t] = gc[t][66 + ib32];
                                qh_u[t] = uc[t][66 + ib32];
                                sc_g[t] = gc[t][106 + (ib32 >> 1)];
                                sc_u[t] = uc[t][106 + (ib32 >> 1)];
                            } else {
                                __builtin_memcpy(&aux_g[t], gc[t] + 66 + ib32 * 4, 4);
                                __builtin_memcpy(&aux_u[t], uc[t] + 66 + ib32 * 4, 4);
                            }
                        }
                        #pragma unroll
                        for (int ff = 0; ff < 2; ++ff) {
                            const int l8 = 2 * ff + half;
                            grim_gr_v2i af;
                            af.x = xw[(blk * 16 + ib32 * 2 + ff) * 4 + half * 2];
                            af.y = xw[(blk * 16 + ib32 * 2 + ff) * 4 + half * 2 + 1];
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                const unsigned int wq = (l8 >> 1) ? qg1[t] : qg0[t];
                                const unsigned int b0 = (wq >> (8 * (l8 & 1) * 2)) & 0xFFu;
                                const unsigned int b1 = (wq >> (8 * (l8 & 1) * 2 + 8)) & 0xFFu;
                                grim_gr_v2i bf;
                                gritn_fp8_frag(s_lut, b0, b1, l8, aux_g[t], qh_g[t], fmt, bf);
                                ag[t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                                    af, bf, ag[t]);
                                const unsigned int wqu = (l8 >> 1) ? qu1[t] : qu0[t];
                                const unsigned int ub0 = (wqu >> (8 * (l8 & 1) * 2)) & 0xFFu;
                                const unsigned int ub1 = (wqu >> (8 * (l8 & 1) * 2 + 8)) & 0xFFu;
                                grim_gr_v2i bfu;
                                gritn_fp8_frag(s_lut, ub0, ub1, l8, aux_u[t], qh_u[t], fmt, bfu);
                                au[t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                                    af, bfu, au[t]);
                            }
                        }
                        // Per-32 sub-block scale: accumulate (16+s4)/32 * dot.
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            float wsg, wsu;
                            gritn_fp8_scale(aux_g[t], sc_g[t], ib32, fmt, wsg);
                            gritn_fp8_scale(aux_u[t], sc_u[t], ib32, fmt, wsu);
                            fb_g[t] += wsg * ag[t][0];
                            fb_u[t] += wsu * au[t][0];
                            ag[t][0] = 0; au[t][0] = 0;
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        fg[t] += dg[t] * fb_g[t];
                        fu[t] += du[t] * fb_u[t];
                        gc[t] += bb;
                        uc[t] += bb;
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
        for (int i = tid; i < inter; i += blockDim.x) s_bc[i] = grim_wr_f32_to_fp8(s_act[i] + 0.0f);
        __syncthreads();
        const unsigned int* xb = (const unsigned int*)s_bc;

        // down: N = hidden, K = inter.
        {
            const int groups = hidden / 64;
            for (int grp = wave; grp < groups; grp += nwaves) {
                const unsigned char* dc[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int col = grp * 64 + t * 16 + (lane & 15);
                    dc[t] = db + (unsigned long long)col * ib * bb;
                }
                grim_gr_v8f acc[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;
                float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int blk = 0; blk < ib; ++blk) {
                    float dd[4], fb_d[4];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        dd[t] = fp16_to_float_device(((const unsigned short*)dc[t])[0]);
                        fb_d[t] = 0.0f;
                    }
                    #pragma unroll
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        unsigned int qd0[4], qd1[4], aux_d[4], qh_d[4], sc_d[4];
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const unsigned char* p = dc[t] + 2 + ib32 * 8;
                            __builtin_memcpy(&qd0[t], p, 4);
                            __builtin_memcpy(&qd1[t], p + 4, 4);
                            if (fmt == 1) {
                                __builtin_memcpy(&aux_d[t], dc[t] + 74 + ib32 * 4, 4);
                                qh_d[t] = dc[t][66 + ib32];
                                sc_d[t] = dc[t][106 + (ib32 >> 1)];
                            } else {
                                __builtin_memcpy(&aux_d[t], dc[t] + 66 + ib32 * 4, 4);
                            }
                        }
                        #pragma unroll
                        for (int ff = 0; ff < 2; ++ff) {
                            const int l8 = 2 * ff + half;
                            grim_gr_v2i af;
                            af.x = xb[(blk * 16 + ib32 * 2 + ff) * 4 + half * 2];
                            af.y = xb[(blk * 16 + ib32 * 2 + ff) * 4 + half * 2 + 1];
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                const unsigned int wq = (l8 >> 1) ? qd1[t] : qd0[t];
                                const unsigned int b0 = (wq >> (8 * (l8 & 1) * 2)) & 0xFFu;
                                const unsigned int b1 = (wq >> (8 * (l8 & 1) * 2 + 8)) & 0xFFu;
                                grim_gr_v2i bf;
                                gritn_fp8_frag(s_lut, b0, b1, l8, aux_d[t], qh_d[t], fmt, bf);
                                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                                    af, bf, acc[t]);
                            }
                        }
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            float wsd;
                            gritn_fp8_scale(aux_d[t], sc_d[t], ib32, fmt, wsd);
                            fb_d[t] += wsd * acc[t][0];
                            acc[t][0] = 0;
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        facc[t] += dd[t] * fb_d[t];
                        dc[t] += bb;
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

// Fragment-ABI probe: one 16x16x16 FP8 MMA with caller-supplied operands.
// A is row-major [16 rows][16 K]; Bt is [16 N][16 K] (transposed so each lane
// reads 8 contiguous K bytes like the real kernel's column stream). C is the
// full 16x16 result written at the mapping this kernel assumes
// (C[8*(lane/16)+j][lane%16] = acc[j]) - a host oracle checks it.
extern "C" __global__ void grim_grey_probe(
    const unsigned char* __restrict__ A,
    const unsigned char* __restrict__ Bt,
    float* __restrict__ C)
{
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int axis = lane & 15;
    grim_gr_v2i af, bf;
    const unsigned int* aw = (const unsigned int*)(A + (unsigned long long)axis * 16 + half * 8);
    const unsigned int* bw = (const unsigned int*)(Bt + (unsigned long long)axis * 16 + half * 8);
    af.x = aw[0]; af.y = aw[1];
    bf.x = bw[0]; bf.y = bw[1];
    grim_gr_v8f acc;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, bf, acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        C[(8 * half + j) * 16 + axis] = acc[j];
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

/// GreyRook format id for a K-quant scheme, when the kernel serves it.
/// IQ3_XXS: 256-entry grid, 98 B/256. IQ3_S: 512-entry signed grid, 110 B/256
/// (32 KiB LUT). IQ2_XXS/IQ2_XS would fit the LUT budget too but are not
/// implemented; IQ2_S (1024 entries) and IQ1_* (2048) do not fit in LDS.
pub fn grey_rook_format(scheme: grim_tensor::dtype::KQuantScheme) -> Option<u32> {
    use grim_tensor::dtype::KQuantScheme as S;
    match scheme {
        S::IQ3XXS => Some(0),
        S::IQ3S => Some(1),
        _ => None,
    }
}

impl RocmDevice {
    /// Fragment-ABI probe: one 16x16x16 FP8 MMA, full C tile written back.
    /// `a` is [16][16] row-major fp8, `bt` is [16 N][16 K] fp8, `c` is [16][16] f32.
    pub fn launch_grey_probe(
        &self,
        a: &RocmStorage,
        bt: &RocmStorage,
        c: &RocmStorage,
    ) -> Result<*mut c_void> {
        let mut ap = a.device_ptr_checked()? as *mut c_void;
        let mut bp = bt.device_ptr_checked()? as *mut c_void;
        let mut cp = c.device_ptr_checked()? as *mut c_void;
        self.launch_compute_kernel(
            "grim_grey_probe",
            HipDim3::new(1, 1, 1),
            HipDim3::new(32, 1, 1),
            &mut [arg(&mut ap), arg(&mut bp), arg(&mut cp)],
        )
    }

    /// GreyRook: W = IQ3_XXS, A = FP8 through the FP8 WMMA.
    ///
    /// Same arguments and `pair_out` contract as
    /// [`Self::launch_ice_raven_moe_dispatch`]; the blobs are expert-strided
    /// IQ3_XXS banks with 98-byte blocks per 256 weights. `hidden` and `inter`
    /// must be multiples of 256.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_grey_rook_moe_dispatch(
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
        fmt: u32,
    ) -> Result<*mut c_void> {
        use crate::quantization::{GcnArch, gcn_arch};
        if !matches!(gcn_arch(self.gcn_arch()), GcnArch::RDNA4) {
            return Err(Error::Backend(format!(
                "grey rook: FP8 WMMA needs gfx1200/gfx1201, got {}",
                self.gcn_arch()
            )));
        }
        if hidden % 256 != 0 || inter % 256 != 0 {
            return Err(Error::Backend(format!(
                "grey rook: hidden={hidden} inter={inter} must be multiples of 256 (IQ3_XXS block)"
            )));
        }
        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        if fmt > 1 {
            return Err(Error::Backend(format!(
                "grey rook: format {fmt} is not wired (0 = IQ3_XXS, 1 = IQ3_S)"
            )));
        }
        let nwaves = crate::kernels::ice_raven::ice_raven_waves(num_pairs);
        let lut_entries = if fmt == 1 { 512 } else { 256 };
        let smem = lut_entries * 4 // E4M3 decode table
            + hidden              // x codes
            + inter * 4           // act f32
            + inter; // act fp8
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
        let mut fm = fmt as i32;
        self.launch_compute_kernel_with_solution(
            "grim_grey_rook_moe_dispatch",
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
                arg(&mut fm),
            ],
            None,
            smem,
        )
    }
}
