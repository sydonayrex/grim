//! Q3_K Fused Dequantization GEMM HIP kernel (Crow Tier). [see: `block_q3_K`]

/// HIP source for `grim_fused_dequant_gemm_q3k` and `grim_fused_dequant_backward_gemm_q3k`.
pub const KERNEL_SOURCE: &str = r#"
extern "C" {

/// Dequantize one Q3K element from a super-block.
/// `in_sb` is the weight index within the 256-weight super-block (0..255).
    __device__ inline float dequant_q3k_element(const unsigned char* block_ptr, int in_sb) {
        const unsigned char* hmask = block_ptr + 0;
        const unsigned char* qs    = block_ptr + 32;
        const unsigned char* scales_ptr = block_ptr + 96;
        float d = fp16_to_float_device(((const unsigned short*)(block_ptr + 108))[0]);

        // ── Decode the 12-byte scales field into 16 signed bytes ────────── Mirrors the ggml aux‑shuffle (dequantize_row_q3_K): memcpy(aux, x->scales, 12); tmp = aux[2]; aux[2] = ((aux[0]>>4) & 0x0F0F0F0F) | (((tmp>>4) & 0x03030303) << 4); aux[3]
        // = ((aux[1]>>4) & 0x0F0F0F0F) | (((tmp>>6) & 0x03030303) << 4); aux[0] = ( aux[0] & 0x0F0F0F0F) | (((tmp>>0) & 0x03030303) << 4); aux[1] = ( aux[1] & 0x0F0F0F0F) | (((tmp>>2) & 0x03030303) << 4);
        const unsigned int kmask1 = 0x03030303u;
        const unsigned int kmask2 = 0x0F0F0F0Fu;
        unsigned int aux0 = ((unsigned int)scales_ptr[0]) | (((unsigned int)scales_ptr[1]) << 8)
                          | (((unsigned int)scales_ptr[2]) << 16) | (((unsigned int)scales_ptr[3]) << 24);
        unsigned int aux1 = ((unsigned int)scales_ptr[4]) | (((unsigned int)scales_ptr[5]) << 8)
                          | (((unsigned int)scales_ptr[6]) << 16) | (((unsigned int)scales_ptr[7]) << 24);
        unsigned int tmp  = ((unsigned int)scales_ptr[8]) | (((unsigned int)scales_ptr[9]) << 8)
                          | (((unsigned int)scales_ptr[10]) << 16) | (((unsigned int)scales_ptr[11]) << 24);
        // In ggml the final two bytes of the 16-byte aux[3] are set to zero because memcpy only copied 12 bytes and aux is a 4×uint32 array.
        // Therefore aux[3]~(0) is harmless.
        unsigned int qw0 = (aux0 & kmask2) | (((tmp >>  0) & kmask1) << 4);
        unsigned int qw1 = (aux1 & kmask2) | (((tmp >>  2) & kmask1) << 4);
        unsigned int qw2 = ((aux0 >> 4) & kmask2) | (((tmp >>  4) & kmask1) << 4);
        unsigned int qw3 = ((aux1 >> 4) & kmask2) | (((tmp >>  6) & kmask1) << 4);
        // Load all back into signed byte scale array; idx = in_sb / 32 selects one of 8
        // slots used by the reference.
        signed char sc[16];
        sc[ 0] = (signed char)(qw0 & 0xFF);
        sc[ 1] = (signed char)((qw0 >> 8)  & 0xFF);
        sc[ 2] = (signed char)((qw0 >> 16) & 0xFF);
        sc[ 3] = (signed char)((qw0 >> 24) & 0xFF);
        sc[ 4] = (signed char)(qw1 & 0xFF);
        sc[ 5] = (signed char)((qw1 >> 8)  & 0xFF);
        sc[ 6] = (signed char)((qw1 >> 16) & 0xFF);
        sc[ 7] = (signed char)((qw1 >> 24) & 0xFF);
        sc[ 8] = (signed char)(qw2 & 0xFF);
        sc[ 9] = (signed char)((qw2 >> 8)  & 0xFF);
        sc[10] = (signed char)((qw2 >> 16) & 0xFF);
        sc[11] = (signed char)((qw2 >> 24) & 0xFF);
        sc[12] = (signed char)(qw3 & 0xFF);
        sc[13] = (signed char)((qw3 >> 8)  & 0xFF);
        sc[14] = (signed char)((qw3 >> 16) & 0xFF);
        sc[15] = (signed char)((qw3 >> 24) & 0xFF);

        int n     = in_sb / 128;  // 0 or 1 → outer-loop stride selector
        int _j    = (in_sb % 128) / 32;
        int lo_hi = (in_sb % 32) / 16;  // 0 = first 16, 1 = second 16
        int l     = in_sb % 16;
        int sc_idx      = n * 8 + _j * 2 + lo_hi;  // maps to ref _is++ order
        float scale_val = (float)((int)sc[sc_idx] - 32);
        float dl = d * scale_val;

        int shift    = _j * 2;
        int q_off    = n * 32 + l + lo_hi * 16;   // q_off advances by 32 per n-pass (qs is 64 bytes)
        int q_val    = (qs[q_off] >> shift) & 3;
        int hm_bit   = (hmask[l + lo_hi * 16] >> (_j + n * 4)) & 1;
        // ggml: if hm_bit == 0 → -4, else → 0
        int q_biased = q_val - (hm_bit ? 0 : 4);

        return dl * (float)q_biased;
    }

    /// M7.2f: the GROUP HEADER of a Q3_K 16-weight group, decoded once.
    ///
    /// The per-element decoder re-does the 12-byte ggml aux shuffle for EVERY
    /// weight, which is ~40 ops and 12 byte loads each. The IQ recipe
    /// (the IQ1_S D2-2 change) is to hoist the part of a group that is
    /// CONSTANT.
    ///
    /// It returns the SELECTED scale, not the 16-byte array, and that is not
    /// a detail: a per-thread array indexed by a runtime index lands in
    /// SCRATCH memory, and every weight then pays a scratch load that the 32
    /// lanes of a wave cannot coalesce (each lane has its own scratch
    /// address). Measured: the array form ran the tile at 15.3 ms against
    /// the WMMA path's 7.8 ms; the value form is one register.
    ///
    /// `in_sb` is the index of the group's FIRST weight inside the
    /// super-block. The scale index (n, _j, lo_hi) is constant across the
    /// group's 16 weights, so one shuffle serves the whole group.
    __device__ __forceinline__ void dequant_q3k_header(
        const unsigned char* block_ptr,
        int in_sb,
        float* d_out,
        float* dmin_out,
        float* s0_out,
        float* s1_out)
    {
        const unsigned char* scales_ptr = block_ptr + 96;
        *d_out    = fp16_to_float_device(((const unsigned short*)(block_ptr + 108))[0]);
        *dmin_out = 0.0f;   // Q6_K-style: Q3_K has no dmin term
        *s1_out   = 0.0f;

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
        unsigned int auxs[4] = { qw0, qw1, qw2, qw3 };

        int n     = in_sb / 128;
        int _j    = (in_sb % 128) / 32;
        int lo_hi = (in_sb % 32) / 16;
        int sc_idx = n * 8 + _j * 2 + lo_hi;
        int t = sc_idx / 4;
        int b2 = sc_idx % 4;
        unsigned int v = (auxs[t] >> (8 * b2)) & 0xFF;
        *s0_out = (float)((int)(v >= 128u ? (int)v - 256 : (int)v) - 32);
    }

    /// M7.2f: FOUR Q3_K weights from one already-decoded group header.
    ///
    /// The four codes are four nibbles of four CONSECUTIVE bytes and the four
    /// sign bits are four bits of four CONSECUTIVE hmask bytes, so each field
    /// is one wide read instead of four 1-byte reads. Q3_K's 110-byte
    /// super-block stride only guarantees 2-byte alignment, so the wide read
    /// is a pair of ushorts rather than a dword.
    __device__ __forceinline__ void dequant_q3k_quad(
        const unsigned char* block_ptr,
        int in_sb,
        float d,
        float dmin,
        float scale_val,
        float unused_s1,
        float* o0,
        float* o1,
        float* o2,
        float* o3)
    {
        const unsigned char* hmask = block_ptr + 0;
        const unsigned char* qs    = block_ptr + 32;

        int n     = in_sb / 128;
        int _j    = (in_sb % 128) / 32;
        int lo_hi = (in_sb % 32) / 16;
        int l     = in_sb % 16;
        float dl = d * scale_val;

        int shift  = _j * 2;
        int q_off  = n * 32 + l + lo_hi * 16;
        int hm_off = l + lo_hi * 16;

        unsigned short q01, q23, h01, h23;
        __builtin_memcpy(&q01, qs + q_off, 2);
        __builtin_memcpy(&q23, qs + q_off + 2, 2);
        __builtin_memcpy(&h01, hmask + hm_off, 2);
        __builtin_memcpy(&h23, hmask + hm_off + 2, 2);
        unsigned qw = (unsigned)q01 | ((unsigned)q23 << 16);
        unsigned hw = (unsigned)h01 | ((unsigned)h23 << 16);

        {
            int q_val  = (int)(((qw >> 0) & 0xFFu) >> shift) & 3;
            int hm_bit = (int)(((hw >> 0) & 0xFFu) >> (_j + n * 4)) & 1;
            *o0 = dl * (float)(q_val - (hm_bit ? 0 : 4));
        }
        {
            int q_val  = (int)(((qw >> 8) & 0xFFu) >> shift) & 3;
            int hm_bit = (int)(((hw >> 8) & 0xFFu) >> (_j + n * 4)) & 1;
            *o1 = dl * (float)(q_val - (hm_bit ? 0 : 4));
        }
        {
            int q_val  = (int)(((qw >> 16) & 0xFFu) >> shift) & 3;
            int hm_bit = (int)(((hw >> 16) & 0xFFu) >> (_j + n * 4)) & 1;
            *o2 = dl * (float)(q_val - (hm_bit ? 0 : 4));
        }
        {
            int q_val  = (int)(((qw >> 24) & 0xFFu) >> shift) & 3;
            int hm_bit = (int)(((hw >> 24) & 0xFFu) >> (_j + n * 4)) & 1;
            *o3 = dl * (float)(q_val - (hm_bit ? 0 : 4));
        }
    }

    /// M7.2g: the GROUP-HOISTED Q3_K scalar forward GEMM.
    ///
    /// `grim_fused_dequant_gemm_q3k` calls `dequant_q3k_element` once per
    /// weight, and that helper re-decodes the 12-byte ggml aux shuffle + the
    /// whole 16-scale header for EVERY weight (~40 ops + 12 byte loads). The
    /// IQ recipe (the IQ1_S D2-2 change) is to hoist the part of a group that
    /// is CONSTANT: within one 256-weight super-block the header (d + all 16
    /// scales) is identical, so it is decoded ONCE per super-block and the
    /// per-weight code only picks its scale out of the pre-decoded header.
    ///
    /// All 16 scales are packed into four u32 registers (4 bytes each) so the
    /// header state stays in registers, not scratch memory — a per-thread
    /// array indexed by runtime sc_idx would land in scratch and each weight
    /// would pay an uncoalesced scratch load.
    ///
    /// Byte-identical to `grim_fused_dequant_gemm_q3k` (same per-weight
    /// values, same ascending accumulation order over k).
    __device__ __forceinline__ void dequant_q3k_header_all(
        const unsigned char* block_ptr,
        float* d_out,
        unsigned int scales_packed[4])
    {
        const unsigned char* scales_ptr = block_ptr + 96;
        *d_out = fp16_to_float_device(((const unsigned short*)(block_ptr + 108))[0]);

        // Decode the 12-byte ggml aux shuffle into 16 signed scale bytes,
        // packed 4 per u32. Identical bit layout to dequant_q3k_element.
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
        scales_packed[0] = qw0;
        scales_packed[1] = qw1;
        scales_packed[2] = qw2;
        scales_packed[3] = qw3;
    }

    /// M7.2g: ONE Q3_K weight from an already-decoded group header.
    ///
    /// Byte-identical to the per-weight body of `dequant_q3k_element`, but
    /// reads the selected scale from the pre-decoded `scales_packed` instead
    /// of re-running the 12-byte shuffle.
    __device__ __forceinline__ float dequant_q3k_weight(
        const unsigned char* block_ptr,
        int in_sb,
        float d,
        const unsigned int scales_packed[4])
    {
        const unsigned char* hmask = block_ptr + 0;
        const unsigned char* qs    = block_ptr + 32;

        int n     = in_sb / 128;
        int _j    = (in_sb % 128) / 32;
        int lo_hi = (in_sb % 32) / 16;
        int l     = in_sb % 16;
        int sc_idx = n * 8 + _j * 2 + lo_hi;

        // Extract the selected signed scale byte from the packed header.
        unsigned int raw = (scales_packed[sc_idx >> 2] >> (8 * (sc_idx & 3))) & 0xFFu;
        int8_t sv = (int8_t)(raw & 0xFF);
        float scale_val = (float)(sv - 32);
        float dl = d * scale_val;

        int shift = _j * 2;
        int q_off = n * 32 + l + lo_hi * 16;
        int q_val = (qs[q_off] >> shift) & 3;
        int hm_bit = (hmask[l + lo_hi * 16] >> (_j + n * 4)) & 1;
        int q_biased = q_val - (hm_bit ? 0 : 4);

        return dl * (float)q_biased;
    }

    // Latent-cache embedding gather for Q3_K tables (xing4.0 token_embd):
    // mirrors grim_embedding_q4k_gather with the 110-byte Q3_K super-block.
    extern "C" __global__ void grim_embedding_q3k_gather(
        const unsigned char* packed, float* out, int* indices, int dim, int total, int rows) {
        const int QK_BLOCK = 256;
        const int QK_BLOCK_BYTES = 110;
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        int i = idx / dim;
        int j = idx % dim;
        int row = indices[i];
        if (row < 0 || row >= rows) {
            out[idx] = 0.0f;
            return;
        }
        long long e = (long long)row * (long long)dim + (long long)j;
        const unsigned char* blk = packed + (e / QK_BLOCK) * QK_BLOCK_BYTES;
        out[idx] = dequant_q3k_element(blk, (int)(e % QK_BLOCK));
    }

    __global__ void grim_fused_dequant_gemm_q3k(
        const float* __restrict__ A,
        const unsigned char* __restrict__ B_q3k,
        float* __restrict__ C,
        int M, int N, int K)
    {
        const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned long long total = (unsigned long long)M * N;
        if (idx >= total) return;

        const int row = (int)(idx / N);
        const int col = (int)(idx % N);

        const int blocks_per_row = K / 256;
        const int row_bytes = blocks_per_row * 110;   // block_q3_K = 110 bytes
        const unsigned char* row_b_ptr = B_q3k + col * row_bytes;

        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a_val = A[row * K + k];
            int sb_idx = k / 256;
            int in_sb = k % 256;
            const unsigned char* block_ptr = row_b_ptr + sb_idx * 110;
            float w_val = dequant_q3k_element(block_ptr, in_sb);
            acc += a_val * w_val;
        }

        C[row * N + col] = acc;
    }

    /// M7.2g: the GROUP-HOISTED Q3_K forward GEMM. Same grid and same
    /// per-output-element loop as `grim_fused_dequant_gemm_q3k`, but the
    /// super-block header (d + all 16 scales) is decoded once per
    /// super-block instead of once per weight.
    ///
    /// Byte-identical to `grim_fused_dequant_gemm_q3k`. Retained oracle is
    /// that kernel itself; see tests/q3k_q2k_scalar_grouped_parity.rs.
    __global__ void grim_fused_dequant_gemm_q3k_grouped(
        const float* __restrict__ A,
        const unsigned char* __restrict__ B_q3k,
        float* __restrict__ C,
        int M, int N, int K)
    {
        const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned long long total = (unsigned long long)M * N;
        if (idx >= total) return;

        const int row = (int)(idx / N);
        const int col = (int)(idx % N);

        const int blocks_per_row = K / 256;
        const int row_bytes = blocks_per_row * 110;   // block_q3_K = 110 bytes
        const unsigned char* row_b_ptr = B_q3k + col * row_bytes;

        float acc = 0.0f;
        int cur_sb = -1;
        const unsigned char* block_ptr = (const unsigned char*)0;
        float d = 0.0f;
        unsigned int scales[4] = {0u, 0u, 0u, 0u};

        for (int k = 0; k < K; ++k) {
            int sb_idx = k / 256;
            int in_sb = k % 256;
            if (sb_idx != cur_sb) {
                cur_sb = sb_idx;
                block_ptr = row_b_ptr + (long long)sb_idx * 110;
                dequant_q3k_header_all(block_ptr, &d, scales);
            }
            float a_val = A[(long long)row * K + k];
            float w_val = dequant_q3k_weight(block_ptr, in_sb, d, scales);
            acc += a_val * w_val;
        }

        C[(long long)row * N + col] = acc;
    }

    __global__ void grim_fused_dequant_backward_gemm_q3k(
        const float* __restrict__ dY,
        const unsigned char* __restrict__ B_q3k,
        float* __restrict__ dX,
        int M, int N, int K)
    {
        const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned long long total = (unsigned long long)M * K;
        if (idx >= total) return;

        const int row = (int)(idx / K);
        const int k_idx = (int)(idx % K);

        const int blocks_per_row = K / 256;
        const int row_bytes = blocks_per_row * 110;   // block_q3_K = 110 bytes

        int sb_idx = k_idx / 256;
        int in_sb = k_idx % 256;

        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            float dy_val = dY[row * N + n];
            const unsigned char* block_ptr = B_q3k + n * row_bytes + sb_idx * 110;
            float w_val = dequant_q3k_element(block_ptr, in_sb);
            acc += dy_val * w_val;
        }

        dX[row * K + k_idx] = acc;
    }

    /// Coalesced Q3_K -> F16 dequant: 1 block (256 threads) = 1 super-block (110 B -> 256 F16).
    __global__ void grim_dequant_q3k_f16(
        const unsigned char* __restrict__ packed,
        _Float16* __restrict__ out,
        int n_blocks)
    {
        int b = blockIdx.x;
        int w = threadIdx.x;
        if (b >= n_blocks || w >= 256) return;
        const unsigned char* blk = packed + (long long)b * 110;
        out[(long long)b * 256 + w] = (_Float16)dequant_q3k_element(blk, w);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3k_kernel_source_contains_entries() {
        assert!(KERNEL_SOURCE.contains("grim_fused_dequant_gemm_q3k"));
        assert!(KERNEL_SOURCE.contains("grim_fused_dequant_backward_gemm_q3k"));
        assert!(KERNEL_SOURCE.contains("dequant_q3k_element"));
        assert!(KERNEL_SOURCE.contains("grim_dequant_q3k_f16"));
    }

    #[test]
    fn q3k_dequant_f16_gpu_matches_cpu_oracle_random() {
        // 68 super-blocks = 17,408 elements (real FFN N) with deterministic PRNG weights
        let n_blocks = 68usize;
        let n_elems = n_blocks * 256;
        let mut packed = vec![0u8; n_blocks * 110];
        let mut s: u64 = 0x517cc1b727220a95;
        for b in 0..n_blocks {
            let off = b * 110;
            for i in 0..108 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                packed[off + i] = (s >> 33) as u8;
            }
            // Valid normal F16 scale d in [0.001, 0.05] at bytes 108..110
            let d = half::f16::from_f32(0.01f32 * ((b % 5 + 1) as f32));
            let db = d.to_le_bytes();
            packed[off + 108] = db[0];
            packed[off + 109] = db[1];
        }
        let cpu = grim_quant::dequant_q3k(&packed, n_elems).expect("cpu dequant_q3k");
        let dev = crate::RocmDevice::shared(0);
        let src = crate::RocmStorage::copy_from_host_raw_bytes(
            &packed,
            &grim_tensor::Shape::new(vec![packed.len()]),
            grim_tensor::DType::U8,
            &dev.allocator_handle(),
            0,
        )
        .expect("upload q3k");
        let dst = crate::RocmStorage::alloc_gpu(
            &grim_tensor::Shape::new(vec![n_elems]),
            grim_tensor::DType {
                arith: grim_tensor::ArithType::F16,
                storage: grim_tensor::Storage::Native,
            },
            &dev.allocator_handle(),
            0,
        )
        .expect("alloc f16 dst");
        let mut src_ptr = src.device_ptr_checked().unwrap();
        let mut dst_ptr = dst.device_ptr_checked().unwrap();
        let mut nb_i = n_blocks as i32;
        let _g = crate::device::util::DeviceGuard::set(0);
        dev.launch_compute_kernel(
            "grim_dequant_q3k_f16",
            crate::HipDim3::new(n_blocks as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                &mut src_ptr as *mut u64 as *mut std::ffi::c_void,
                &mut dst_ptr as *mut u64 as *mut std::ffi::c_void,
                &mut nb_i as *mut i32 as *mut std::ffi::c_void,
            ],
        )
        .expect("launch grim_dequant_q3k_f16");
        dev.synchronize();
        let gpu_bytes = dst.copy_to_host().expect("d2h f16");
        let mut max_err = 0.0f32;
        for i in 0..n_elems {
            let g = half::f16::from_le_bytes([gpu_bytes[2 * i], gpu_bytes[2 * i + 1]]).to_f32();
            let c = half::f16::from_f32(cpu[i]).to_f32();
            max_err = max_err.max((g - c).abs());
        }
        assert!(max_err <= 1e-3, "q3k_dequant_f16 max_err={max_err} > 1e-3");
    }
}
