//! Standalone IQ2/IQ3/IQ4 dequantization HIP kernels for ROCm.

/// HIP source for standalone IQ-family dequant kernels: [see: `grim_dequant_iq2xxs`, `grim_dequant_iq2xs`]
pub const KERNEL_SOURCE: &str = r#"

extern "C" {

    // ─── IQ dequant helpers (mirrors iq_gemm.rs device functions) ──

    // block_iq2_xxs: 66 bytes / 256 weights. d(f16) @0, qs[64] @2 — no signs
    // field; the top 4 bits of each group's aux32 carry the sub-scale and the
    // low 28 bits carry four 7-bit sign patterns. Was a stub with a fabricated
    // `(idx + i%8) % 4 - 1.5` grid and a `blk + 34` signs field this layout
    // does not have. Mirrors `grim_quant::dequant_iq2xxs` and charon.rs.
    __device__ inline float dequant_iq2xxs_device(const unsigned char* blk, int in_sb) {
        float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
        const unsigned char* qs = blk + 16;
        int ib32 = in_sb / 32;
        int l = (in_sb % 32) / 8;
        int j = in_sb % 8;
        const unsigned char* aux8 = qs + 8 * ib32;
        unsigned int aux32 = (unsigned int)aux8[4]
                           | ((unsigned int)aux8[5] << 8)
                           | ((unsigned int)aux8[6] << 16)
                           | ((unsigned int)aux8[7] << 24);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
        unsigned long long gv = IQ2XXS_GRID[aux8[l]];
        unsigned int signs = KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
        float g = (float)((gv >> (8 * j)) & 0xFF);
        float sign = (signs & KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
        return db * g * sign;
    }

    // block_iq2_xs: 74 bytes / 256 weights. d(f16) @0, qs[64] @2, scales[8] @66
    // — one scale byte per 32 weights, NOT a per-16 sub-scale at offset 34, and
    // there is no `signs` field: signs ride `q_val >> 9`. Was the same stub as
    // IQ2_XXS above. Mirrors `grim_quant::dequant_iq2xs` and charon.rs.
    __device__ inline float dequant_iq2xs_device(const unsigned char* blk, int in_sb) {
        float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
        const unsigned char* qs = blk + 2;
        const unsigned char* scales = blk + 66;
        int ib32 = in_sb / 32;
        int l = (in_sb % 32) / 8;
        int j = in_sb % 8;
        unsigned char sc_byte = scales[ib32];
        float db = d * (0.5f + (float)((l < 2) ? (sc_byte & 0x0F) : (sc_byte >> 4))) * 0.25f;
        int q_off = (ib32 * 4 + l) * 2;
        unsigned int q_val = (unsigned int)qs[q_off] | ((unsigned int)qs[q_off + 1] << 8);
        unsigned long long gv = IQ2XS_GRID[q_val & 511];
        unsigned int signs = KSIGNS_IQ2XS[q_val >> 9];
        float g = (float)((gv >> (8 * j)) & 0xFF);
        float sign = (signs & KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
        return db * g * sign;
    }


    __device__ inline float dequant_iq2s_device(const unsigned char* blk, int in_sb) {
        return dequant_iq2s(blk, in_sb);
    }

    __device__ inline float dequant_iq3xxs_device(const unsigned char* blk, int in_sb) {
        float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
        const unsigned char* qs = blk + 2;
        const unsigned char* ss = blk + 66;
        int ib32 = in_sb / 32;
        int l = (in_sb % 32) / 8;
        int j = in_sb % 8;
        unsigned int aux = (unsigned int)ss[4 * ib32]
                         | ((unsigned int)ss[4 * ib32 + 1] << 8)
                         | ((unsigned int)ss[4 * ib32 + 2] << 16)
                         | ((unsigned int)ss[4 * ib32 + 3] << 24);
        float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        unsigned int signs = KSIGNS_IQ2XS[(aux >> (7 * l)) & 127];
        unsigned int gv = (j < 4) ? IQ3XXS_GRID[qs[ib32 * 8 + 2 * l]]
                                  : IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1]];
        int jj = (j < 4) ? j : j - 4;
        float g = (float)((gv >> (8 * jj)) & 0xFF);
        float sign = (signs & KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
        return db * g * sign;
    }

    // block_q3_S layout, mirroring grim_quant::dequant_iq3s exactly:
    //   d(f16,2) | qs(64) | qh(8) | signs(32) | scales(4)
    // 512-entry IQ3S grid of four signed bytes per entry; the 9th index bit
    // rides qh. One scale byte per 64 weights: lo nibble scales the first 32,
    // hi nibble the second 32 (db = d * (1 + 2*nibble)).
    __device__ inline float dequant_iq3s_device(const unsigned char* blk, int in_sb) {
        float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
        const unsigned char* qs = blk + 2;
        const unsigned char* qh = blk + 66;
        const unsigned char* signs = blk + 74;
        const unsigned char* scales = blk + 106;
        int k = in_sb / 64;           // scale byte (0..3)
        int t = in_sb / 32;           // 32-weight block (0..7)
        int e = in_sb % 32;
        int l = e / 8;                // grid pair row (0..3)
        int m = e % 8;                // element within the row's 8
        unsigned char sc = scales[k];
        unsigned char nib = ((in_sb % 64) < 32) ? (sc & 0xF) : (sc >> 4);
        float db = d * (1.0f + 2.0f * (float)nib);
        int qh_bit = 2 * l + (m >= 4 ? 1 : 0);
        int idx = qs[t * 8 + 2 * l + (m >= 4 ? 1 : 0)]
                | ((((int)qh[t] >> qh_bit) & 1) << 8);
        float g = (float)(signed char)IQ3S_GRID_B[idx][(m >= 4) ? (m - 4) : m];
        float sign = ((signs[t * 4 + l] >> m) & 1) ? -1.0f : 1.0f;
        return db * g * sign;
    }

    // block_iq4_nl: 18 bytes per 32 weights (QK4_NL = 32). ggml_half d then
    // qs[16]. The sign is IN the codebook entry, so there is no sign plane
    // and no group scale; the previous version read both from a layout this
    // format does not have.
    __device__ inline float dequant_iq4nl_device(const unsigned char* blk, int in_sb) {
        float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
        // Element j: low nibble of qs[j]; element j+16: high nibble.
        int j = in_sb & 15;
        unsigned char qb = blk[2 + j];
        unsigned char q_code = (in_sb < 16) ? (qb & 0x0F) : ((qb >> 4) & 0x0F);
        // Canonical signed codebook (ggml kvalues_iq4nl), verbatim.
        static const float kvalues_iq4nl[16] = {
            -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
            1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
        };
        return d * kvalues_iq4nl[q_code];
    }

    // block_iq4_xs (136 B / 256): d f16 @0..2, scales_h u16 @2..4,
    // scales_l[4] @4..8, qs[128] @8..136. Matches llama.cpp
    // `dequantize_row_iq4_xs` and `grim_quant::dequant_iq4xs` byte-for-byte.
    //
    // The previous body was a stub that disagreed with BOTH in four ways: it
    // read the 8 sub-block scales as a contiguous 6-bit field (they are a
    // 2-bit high part per sub-block in `scales_h` plus a 4-bit low part in
    // `scales_l`), omitted the `-32` bias, interleaved the nibbles (they are
    // 16 low then 16 high per sub-block), and skipped the `kvalues_iq4nl`
    // codebook. Every IQ4_XS weight — 117 tensors in the 27B — decoded wrong,
    // which is why the 27B was gibberish while the 9B (no IQ4_XS) was correct.
    __device__ inline float dequant_iq4xs_device(const unsigned char* blk, int in_sb) {
        const float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
        const unsigned char* sc_h = blk + 2;
        const unsigned char* sc_l = blk + 4;
        const unsigned char* qs = blk + 8;
        const int ib = in_sb >> 5;   // sub-block 0..7 (32 weights each)
        const int j = in_sb & 31;    // 0..31 within the sub-block
        const unsigned int scales_h = (unsigned int)sc_h[0] | ((unsigned int)sc_h[1] << 8);
        const int ls = (int)((sc_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                     | (((int)((scales_h >> (2 * ib)) & 3)) << 4);
        const float dl = d * (float)(ls - 32);
        // Elements 0..15 take the LOW nibble of qs[0..15]; 16..31 the HIGH.
        const unsigned char qb = qs[ib * 16 + (j & 15)];
        const unsigned char q_code = (j < 16) ? (qb & 0x0F) : ((qb >> 4) & 0x0F);
        static const float kvalues_iq4nl[16] = {
            -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
            1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
        };
        return dl * kvalues_iq4nl[q_code];
    }

    // ─── Standalone global kernels ──────────────────────────────────

    /// Dequantize IQ2_XXS packed bytes to F32. One 64-thread block per 256-element quant block; each thread decodes four
    /// consecutive elements with vectorized float4 stores (the previous one-thread-per-block form serialized 256 dependent dequants and wrote scalars).
    __global__ void __launch_bounds__(64)
    grim_dequant_iq2xxs(
        const unsigned char* __restrict__ packed,
        float* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 80;
        float* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        float4 v;
        v.x = dequant_iq2xxs_device(blk, base + 0);
        v.y = dequant_iq2xxs_device(blk, base + 1);
        v.z = dequant_iq2xxs_device(blk, base + 2);
        v.w = dequant_iq2xxs_device(blk, base + 3);
        *reinterpret_cast<float4*>(dst + base) = v;
    }

    /// Dequantize IQ2_XS packed bytes to F32. One 64-thread block per 256-element quant block; each thread decodes four
    /// consecutive elements with vectorized float4 stores (the previous one-thread-per-block form serialized 256 dependent dequants and wrote scalars).
    __global__ void __launch_bounds__(64)
    grim_dequant_iq2xs(
        const unsigned char* __restrict__ packed,
        float* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 74;
        float* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        float4 v;
        v.x = dequant_iq2xs_device(blk, base + 0);
        v.y = dequant_iq2xs_device(blk, base + 1);
        v.z = dequant_iq2xs_device(blk, base + 2);
        v.w = dequant_iq2xs_device(blk, base + 3);
        *reinterpret_cast<float4*>(dst + base) = v;
    }

    /// Dequantize IQ2_S packed bytes to F32. One 64-thread block per 256-element quant block; each thread decodes four
    /// consecutive elements with vectorized float4 stores (the previous one-thread-per-block form serialized 256 dependent dequants and wrote scalars).
    __global__ void __launch_bounds__(64)
    grim_dequant_iq2s(
        const unsigned char* __restrict__ packed,
        float* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 82;
        float* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        float4 v;
        v.x = dequant_iq2s_device(blk, base + 0);
        v.y = dequant_iq2s_device(blk, base + 1);
        v.z = dequant_iq2s_device(blk, base + 2);
        v.w = dequant_iq2s_device(blk, base + 3);
        *reinterpret_cast<float4*>(dst + base) = v;
    }

    /// Dequantize IQ3_XXS packed bytes to F32. One 64-thread block per 256-element quant block; each thread decodes four
    /// consecutive elements with vectorized float4 stores (the previous one-thread-per-block form serialized 256 dependent dequants and wrote scalars).
    __global__ void __launch_bounds__(64)
    grim_dequant_iq3xxs(
        const unsigned char* __restrict__ packed,
        float* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 98;  /* IQ3_XXS: 98 B per 256 */;
        float* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        float4 v;
        v.x = dequant_iq3xxs_device(blk, base + 0);
        v.y = dequant_iq3xxs_device(blk, base + 1);
        v.z = dequant_iq3xxs_device(blk, base + 2);
        v.w = dequant_iq3xxs_device(blk, base + 3);
        *reinterpret_cast<float4*>(dst + base) = v;
    }

    /// Dequantize IQ3_S packed bytes to F32. One 64-thread block per 256-element quant block; each thread decodes four
    /// consecutive elements with vectorized float4 stores (the previous one-thread-per-block form serialized 256 dependent dequants and wrote scalars).
    __global__ void __launch_bounds__(64)
    grim_dequant_iq3s(
        const unsigned char* __restrict__ packed,
        float* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 110;
        float* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        float4 v;
        v.x = dequant_iq3s_device(blk, base + 0);
        v.y = dequant_iq3s_device(blk, base + 1);
        v.z = dequant_iq3s_device(blk, base + 2);
        v.w = dequant_iq3s_device(blk, base + 3);
        *reinterpret_cast<float4*>(dst + base) = v;
    }

    /// Gather rows out of a packed IQ2_S embedding table, dequantizing on read.
    ///
    /// The alternative is materialising the whole table as f32 at load: for
    /// Qwen3.8-27B's [248320, 5120] embedding that is 5,085,593,600 B against
    /// 407,244,800 B packed — 4.74 GiB stranded on a 17.1 GB card, which is
    /// what exhausted VRAM and failed the first module load.
    ///
    /// Mirrors `grim_embedding_q4k_gather` (compute_kernels.rs) element for
    /// element; it lives HERE rather than there because this translation unit
    /// is concatenated AFTER compute_kernels in `source_asm.rs`, so a call to
    /// `dequant_iq2s_device` from that file would be a use-before-declaration.
    ///
    /// IQ2_S geometry: 256 elements per 82-byte block. Address math is
    /// `(row*dim + j)`, so `dim` must be a whole number of super-blocks; the
    /// host side rejects it otherwise rather than reading misaligned bytes.
    extern "C" __global__ void grim_embedding_iq2s_gather(
        const unsigned char* packed, float* out, const int* indices,
        int dim, int total, int rows)
    {
        const int QK_BLOCK = 256;
        const int QK_BLOCK_BYTES = 82;
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        int i = idx / dim;
        int j = idx - i * dim;
        int row = indices[i];
        if (row < 0 || row >= rows) {
            out[idx] = 0.0f;
            return;
        }
        long long e = (long long)row * (long long)dim + (long long)j;
        const unsigned char* blk = packed + (e / QK_BLOCK) * QK_BLOCK_BYTES;
        out[idx] = dequant_iq2s_device(blk, (int)(e % QK_BLOCK));
    }

    /// Gather rows out of a packed IQ3_S embedding table, dequantizing on read
    /// (110 bytes / 256 weights). Mirrors `grim_embedding_iq2s_gather`; without
    /// it a 29B-scale IQ3_S table would have to be materialized f32 in VRAM
    /// (1.79 GiB for [131072, 3584]) and the card runs out.
    extern "C" __global__ void grim_embedding_iq3s_gather(
        const unsigned char* packed, float* out, const int* indices,
        int dim, int total, int rows)
    {
        const int QK_BLOCK = 256;
        const int QK_BLOCK_BYTES = 110;
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        int i = idx / dim;
        int j = idx - i * dim;
        int row = indices[i];
        if (row < 0 || row >= rows) {
            out[idx] = 0.0f;
            return;
        }
        long long e = (long long)row * (long long)dim + (long long)j;
        const unsigned char* blk = packed + (e / QK_BLOCK) * QK_BLOCK_BYTES;
        out[idx] = dequant_iq3s_device(blk, (int)(e % QK_BLOCK));
    }

    /// Dequantize IQ4_NL packed bytes to F32. An IQ4_NL block holds QK4_NL = 32
    /// weights in 18 bytes, so one 8-thread block covers a quant block and each
    /// thread emits four consecutive elements via a float4 store. (The previous
    /// form used 64 threads per 256-element block, which does not exist in this
    /// format and overran the block by 7x.)
    __global__ void __launch_bounds__(8)
    grim_dequant_iq4nl(
        const unsigned char* __restrict__ packed,
        float* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 18;
        float* dst = out + (size_t)b * 32;
        const int base = threadIdx.x * 4;
        float4 v;
        v.x = dequant_iq4nl_device(blk, base + 0);
        v.y = dequant_iq4nl_device(blk, base + 1);
        v.z = dequant_iq4nl_device(blk, base + 2);
        v.w = dequant_iq4nl_device(blk, base + 3);
        *reinterpret_cast<float4*>(dst + base) = v;
    }

    /// Dequantize IQ4_XS packed bytes to F32. One 64-thread block per 256-element quant block; each thread decodes four
    /// consecutive elements with vectorized float4 stores (the previous one-thread-per-block form serialized 256 dependent dequants and wrote scalars).
    __global__ void __launch_bounds__(64)
    grim_dequant_iq4xs(
        const unsigned char* __restrict__ packed,
        float* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 136;
        float* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        float4 v;
        v.x = dequant_iq4xs_device(blk, base + 0);
        v.y = dequant_iq4xs_device(blk, base + 1);
        v.z = dequant_iq4xs_device(blk, base + 2);
        v.w = dequant_iq4xs_device(blk, base + 3);
        *reinterpret_cast<float4*>(dst + base) = v;
    }

    /// Dequantize IQ4_NL packed bytes directly to __half (F16) for accelerated prefill rocBLAS GEMM.
    /// Uses 64 threads per workgroup decoding 8 blocks (8 threads per 32-element block, 4 elements per thread)
    /// to eliminate launch overhead across large weight matrices (e.g. 17408x5120).
    __global__ void __launch_bounds__(64)
    grim_dequant_iq4nl_f16(
        const unsigned char* __restrict__ packed,
        __half* __restrict__ out,
        int n_blocks)
    {
        const int tid = threadIdx.x;
        const int block_in_wg = tid / 8;
        const int b = blockIdx.x * 8 + block_in_wg;
        if (b >= n_blocks) return;

        const unsigned char* blk = packed + (size_t)b * 18;
        __half* dst = out + (size_t)b * 32;
        const int base = (tid % 8) * 4;
        dst[base + 0] = __float2half(dequant_iq4nl_device(blk, base + 0));
        dst[base + 1] = __float2half(dequant_iq4nl_device(blk, base + 1));
        dst[base + 2] = __float2half(dequant_iq4nl_device(blk, base + 2));
        dst[base + 3] = __float2half(dequant_iq4nl_device(blk, base + 3));
    }

    /// Dequantize IQ4_XS packed bytes directly to __half (F16) for accelerated prefill rocBLAS GEMM.
    /// One 64-thread block per 256-element quant block; each thread decodes 4 elements.
    __global__ void __launch_bounds__(64)
    grim_dequant_iq4xs_f16(
        const unsigned char* __restrict__ packed,
        __half* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 136;
        __half* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        dst[base + 0] = __float2half(dequant_iq4xs_device(blk, base + 0));
        dst[base + 1] = __float2half(dequant_iq4xs_device(blk, base + 1));
        dst[base + 2] = __float2half(dequant_iq4xs_device(blk, base + 2));
        dst[base + 3] = __float2half(dequant_iq4xs_device(blk, base + 3));
    }

    /// Dequantize IQ3_S packed bytes directly to __half (F16) for accelerated prefill rocBLAS GEMM.
    /// One 64-thread block per 256-element quant block; each thread decodes 4 elements.
    __global__ void __launch_bounds__(64)
    grim_dequant_iq3s_f16(
        const unsigned char* __restrict__ packed,
        __half* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 110;
        __half* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        dst[base + 0] = __float2half(dequant_iq3s_device(blk, base + 0));
        dst[base + 1] = __float2half(dequant_iq3s_device(blk, base + 1));
        dst[base + 2] = __float2half(dequant_iq3s_device(blk, base + 2));
        dst[base + 3] = __float2half(dequant_iq3s_device(blk, base + 3));
    }

    /// Dequantize IQ2_XS packed bytes directly to __half (F16) for the prefill
    /// dequant + F16 WMMA GEMM route. One 64-thread block per 256-element quant
    /// block (74 B); each thread decodes 4 elements.
    __global__ void __launch_bounds__(64)
    grim_dequant_iq2xs_f16(
        const unsigned char* __restrict__ packed,
        __half* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 74;
        __half* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        dst[base + 0] = __float2half(dequant_iq2xs_device(blk, base + 0));
        dst[base + 1] = __float2half(dequant_iq2xs_device(blk, base + 1));
        dst[base + 2] = __float2half(dequant_iq2xs_device(blk, base + 2));
        dst[base + 3] = __float2half(dequant_iq2xs_device(blk, base + 3));
    }

    /// Dequantize IQ2_XXS packed bytes directly to __half (F16) for the prefill
    /// dequant + F16 WMMA GEMM route. One 64-thread block per 256-element quant
    /// block (80 B device repack); each thread decodes 4 elements.
    __global__ void __launch_bounds__(64)
    grim_dequant_iq2xxs_f16(
        const unsigned char* __restrict__ packed,
        __half* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 80;
        __half* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        dst[base + 0] = __float2half(dequant_iq2xxs_device(blk, base + 0));
        dst[base + 1] = __float2half(dequant_iq2xxs_device(blk, base + 1));
        dst[base + 2] = __float2half(dequant_iq2xxs_device(blk, base + 2));
        dst[base + 3] = __float2half(dequant_iq2xxs_device(blk, base + 3));
    }

    /// Dequantize IQ2_S packed bytes directly to __half (F16) for the prefill
    /// dequant + F16 WMMA GEMM route. One 64-thread block per 256-element quant
    /// block (82 B); each thread decodes 4 elements.
    __global__ void __launch_bounds__(64)
    grim_dequant_iq2s_f16(
        const unsigned char* __restrict__ packed,
        __half* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 82;
        __half* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        dst[base + 0] = __float2half(dequant_iq2s_device(blk, base + 0));
        dst[base + 1] = __float2half(dequant_iq2s_device(blk, base + 1));
        dst[base + 2] = __float2half(dequant_iq2s_device(blk, base + 2));
        dst[base + 3] = __float2half(dequant_iq2s_device(blk, base + 3));
    }

    /// Dequantize IQ3_XXS packed bytes directly to __half (F16) for the prefill
    /// dequant + F16 WMMA GEMM route. One 64-thread block per 256-element quant
    /// block (98 B); each thread decodes 4 elements.
    __global__ void __launch_bounds__(64)
    grim_dequant_iq3xxs_f16(
        const unsigned char* __restrict__ packed,
        __half* __restrict__ out,
        int n_blocks)
    {
        const int b = blockIdx.x;
        if (b >= n_blocks) return;
        const unsigned char* blk = packed + (size_t)b * 98;
        __half* dst = out + (size_t)b * 256;
        const int base = threadIdx.x * 4;
        dst[base + 0] = __float2half(dequant_iq3xxs_device(blk, base + 0));
        dst[base + 1] = __float2half(dequant_iq3xxs_device(blk, base + 1));
        dst[base + 2] = __float2half(dequant_iq3xxs_device(blk, base + 2));
        dst[base + 3] = __float2half(dequant_iq3xxs_device(blk, base + 3));
    }

}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq_dequant_source_contains_all_kernels() {
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq2xxs"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq2xs"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq2s"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq3xxs"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq3s"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq4nl"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq4xs"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq4nl_f16"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq4xs_f16"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_iq3s_f16"));
    }
}
