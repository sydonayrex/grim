//! Shared HIP device helper functions for all ROCm kernel translation units. [see: `KERNEL_SOURCE`, `__device__`]

/// Shared HIP device helper source code prepended to all compute kernel assemblies.
pub const KERNEL_SOURCE: &str = r#"
extern "C" {

    __device__ inline float fp16_to_float_device(unsigned short h) {
        unsigned int sign = ((unsigned int)h >> 15) & 1u;
        unsigned int exp  = ((unsigned int)h >> 10) & 0x1Fu;
        unsigned int mant = (unsigned int)h & 0x3FFu;
        unsigned int bits;
        if (exp == 0u) {
            bits = (sign << 31) | __builtin_bit_cast(unsigned int, (float)mant * 0x1p-24f);
        } else if (exp == 31u) {
            bits = (sign << 31) | 0x7F800000u | (mant << 13);
        } else {
            bits = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
        }
        return __builtin_bit_cast(float, bits);
    }

    __device__ inline unsigned short f32_to_fp16_bits_device(float f) {
        // Round-to-nearest-even f32 -> f16 bit pattern. Subnormal results
        // (|f| < 6e-5) flush to zero — fine for KV-cache values.
        unsigned int x = __builtin_bit_cast(unsigned int, f);
        unsigned int sign = (x >> 16) & 0x8000u;
        unsigned int mant = x & 0x7fffffu;
        int exp = (int)((x >> 23) & 0xffu);
        if (exp == 255) {
            // inf / nan -> inf / canonical nan
            return (unsigned short)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
        }
        int e = exp - 127 + 15;
        if (e >= 31) return (unsigned short)(sign | 0x7c00u); // overflow -> inf
        if (e <= 0) return (unsigned short)sign;              // flush subnormals
        unsigned int mant16 = mant >> 13;
        unsigned int rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mant16 & 1u))) mant16 += 1u;
        if (mant16 == 0x800u) {
            mant16 = 0u;
            e += 1;
            if (e >= 31) return (unsigned short)(sign | 0x7c00u);
        }
        return (unsigned short)(sign | ((unsigned int)e << 10) | mant16);
    }

    __device__ inline float fp16_bits_to_float_device(unsigned short h) {
        // Bit-twiddle f16 -> f32 (no powf — this sits in the attention hot
        // loop). Subnormals flush to zero, matching the encoder.
        unsigned int sign = ((unsigned int)h & 0x8000u) << 16;
        unsigned int exp = ((unsigned int)h >> 10) & 0x1fu;
        unsigned int mant = (unsigned int)h & 0x3ffu;
        unsigned int bits;
        if (exp == 0) {
            bits = sign; // subnormal -> zero (encoder flushes too)
        } else if (exp == 31) {
            bits = sign | 0x7f800000u | (mant << 13);
        } else {
            bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
        }
        return __builtin_bit_cast(float, bits);
    }

    __device__ inline float fp8_e4m3_to_float_hip(unsigned char val) {
        int sign = (val >> 7) & 1;
        int exp = (val >> 3) & 0x0F;
        int mant = val & 0x07;
        if (exp == 0xF) {
            if (mant == 7) return 0.0f / 0.0f; // NaN
            float v = 448.0f;
            return sign ? -v : v;
        }
        float res;
        if (exp != 0) {
            res = (float)(8 + mant) * __builtin_bit_cast(float, (unsigned int)(exp - 10 + 127) << 23);
        } else {
            res = (float)mant * 0x1p-9f;
        }
        return sign ? -res : res;
    }

    __device__ inline float mxfp4_to_float_hip(unsigned char code, unsigned char shared_exp) {
        int sign = (code >> 3) & 1;
        int exp = (code >> 1) & 3;
        int mant = code & 1;
        float base_val = (exp == 0) ? (float)mant * 0.5f
                                    : (float)(2 + mant) * __builtin_bit_cast(float, (unsigned int)(exp - 2 + 127) << 23);
        if (sign) base_val = -base_val;
        float scale = (shared_exp == 0) ? 0x1p-127f
                                        : __builtin_bit_cast(float, (unsigned int)shared_exp << 23);
        return base_val * scale;
    }

    // ── Nutcracker ────────────────────────────────────────────────────────
    // E2M1 + E8M0 block scale where the scale byte's low bits are stolen as a
    // special-value selector, and the redundant E2M1 zero code is repurposed
    // to emit that value. Same idea as RaZeR (arXiv:2501.04052), but RaZeR
    // steals the *sign* bit of an E4M3 scale. Grim packs E8M0, which has no
    // sign bit and no mantissa, so the selector is taken out of exponent range
    // instead — the same argument the paper makes for E3M3 weight scales: LLM
    // weight block scales are narrow enough to not need 8 exponent bits.
    //
    // Byte layout is identical to NvFp4: 1 scale byte + 8 packed code bytes
    // per 16 values (9 bytes per sub-block), so this drops into the existing
    // unpack path with no repacking.
    //
    //   scale byte = [ exp : 6 | sel : 2 ]   scale = 2^(exp - 31)
    //   code & 0x7 == 0 (the +/-0 encodings) -> special value, sign from sel
    //
    // Consequence: Nutcracker cannot represent an exact zero. A quantizer must
    // map near-zero to +/-0.5 (code 0x1 / 0x9), the smallest non-zero code.
    #define NUTCRACKER_SEL_BITS 2
    #define NUTCRACKER_SEL_MASK 0x3
    #define NUTCRACKER_SCALE_BIAS 31

    // Two +/- pairs, ordered so the selector's high bit carries the sign and
    // the low bit selects the magnitude:
    // 0 -> +5.0, 1 -> +2.5, 2 -> -5.0, 3 -> -2.5.
    // 5.0 is the midpoint of the E2M1 codebook's widest gap (4 -> 6); 2.5
    // bridges the next widest (2 -> 3). Both are exact multiples of 0.5, so
    // decoded values stay on the FP4 grid and the MAC stays low-precision.
    __device__ inline float nutcracker_special_value_hip(int sel) {
        float mag = (sel & 0x1) ? 2.5f : 5.0f;
        return (sel & 0x2) ? -mag : mag;
    }

    __device__ inline float nutcracker_to_float_hip(unsigned char code, unsigned char scale_byte) {
        int sel = scale_byte & NUTCRACKER_SEL_MASK;
        float scale = __builtin_bit_cast(float, ((unsigned int)(scale_byte >> NUTCRACKER_SEL_BITS) + 96u) << 23);
        if ((code & 0x7) == 0) {
            return nutcracker_special_value_hip(sel) * scale;
        }
        int exp = (code >> 1) & 3;
        int mant = code & 1;
        float base_val = (exp == 0) ? (float)mant * 0.5f
                                    : (float)(2 + mant) * __builtin_bit_cast(float, (unsigned int)(exp - 2 + 127) << 23);
        if (code & 0x8) base_val = -base_val;
        return base_val * scale;
    }

    __device__ inline float dequant_q4k_element(const unsigned char* block_ptr, int in_sb) {
        const unsigned short* h_ptr = (const unsigned short*)block_ptr;
        float d = fp16_to_float_device(h_ptr[0]);
        float dmin = fp16_to_float_device(h_ptr[1]);

        const unsigned char* scales = block_ptr + 4;
        const unsigned char* qs = block_ptr + 16;

        // ggml `dequantize_row_q4_K`: four 64-weight groups.
        // Within group g, the first 32 outputs take low nibbles (q[l] & 0xF) and the.
        int group = in_sb / 64;           // 0..3
        int half  = (in_sb % 64) / 32;     // 0 = low nibble, 1 = high nibble
        int l     = in_sb % 32;           // 0..31 within the 32-byte window
        int is    = 2 * group + half;     // 0..7 scale sub-block index

        unsigned char sc, m;
        if (is < 4) {
            sc = scales[is] & 63;
            m  = scales[is + 4] & 63;
        } else {
            // High sub-blocks (4..7), per upstream ggml get_scale_min_k4 (ggml-quants.c): sc takes its top 2 bits from scales[is-4], but m takes its top 2 bits from scales[is] itself ("q[j-0]" upstream).
            // scales[is-4] here is a DIFFERENT byte; using it corrupts min values for sub-blocks 4..7 (weights.
            sc = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
            m  = (scales[is + 4] >> 4)  | ((scales[is] >> 6) << 4);
        }

        unsigned char byte = qs[group * 32 + l];
        unsigned char q = half ? (byte >> 4) : (byte & 0xF);

        return d * (float)sc * (float)q - dmin * (float)m;
    }

    // gfx12 LDS-only barrier: waits only on ds_cnt (0x0) + workgroup barrier,
    // avoiding gfx12 __syncthreads()'s s_wait_loadcnt 0 + global_inv scope:SCOPE_SE!
    __device__ inline void grim_sync_lds() {
    #if defined(__gfx1200__) || defined(__gfx1201__)
        // __builtin_amdgcn_s_wait_dscnt(0) lowered via inline asm for HIPRTC compatibility
        asm volatile("s_wait_dscnt 0x0" ::: "memory");
        __builtin_amdgcn_s_barrier();
    #else
        __syncthreads();
    #endif
    }

    // Single-instruction AMD byte permute (v_perm_b32)
    __device__ inline unsigned int grim_perm_b32(unsigned int y, unsigned int x, unsigned int s) {
        return __builtin_amdgcn_perm(y, x, s);
    }

    // Reduces 4 float accumulators across Wave32 with the transposed butterfly:
    // the xor16, xor8 and xor4 steps fold the four registers onto lane bits 3
    // and 2, then two scalar steps finish. On gfx12 the cross-lane moves are
    // VALU `v_permlanex16` / `v_dpp` row_xmask adds instead of the LDS-routed
    // `ds_bpermute_b32` that `__shfl_xor` lowers to. Every move exchanges the
    // same lane pair, with the same operand order, as the `__shfl_xor` tree it
    // replaces, so the result stays bit-identical (the parity gate is
    // tests/tsum_and_barrier_oracle.rs).
    __device__ inline void grim_tsum4_wave32(float& s0, float& s1, float& s2, float& s3) {
        const int lane = threadIdx.x & 31;
    #if defined(__gfx1200__) || defined(__gfx1201__)
        // xor 16: swap the 16-lane halves (identity byte selection).
        #define GRIM_TSUM_XOR16(v) (v += __uint_as_float(__builtin_amdgcn_permlanex16( \
            __float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xFEDCBA98u, false, false)))
        #define GRIM_TSUM_DPP(v, OP) (v += __uint_as_float((unsigned int)__builtin_amdgcn_update_dpp( \
            0, (int)__float_as_uint(v), (OP), 0xf, 0xf, true)))
        GRIM_TSUM_XOR16(s0);
        GRIM_TSUM_XOR16(s1);
        GRIM_TSUM_XOR16(s2);
        GRIM_TSUM_XOR16(s3);
        float a01 = (lane & 8) ? s1 : s0;
        float b01 = (lane & 8) ? s0 : s1;
        GRIM_TSUM_DPP(b01, 0x168);  // row_xmask xor 8
        float p01 = a01 + b01;
        float a23 = (lane & 8) ? s3 : s2;
        float b23 = (lane & 8) ? s2 : s3;
        GRIM_TSUM_DPP(b23, 0x168);
        float p23 = a23 + b23;
        float a = (lane & 4) ? p23 : p01;
        float b = (lane & 4) ? p01 : p23;
        GRIM_TSUM_DPP(b, 0x164);  // row_xmask xor 4
        float q = a + b;
        GRIM_TSUM_DPP(q, 0x162);  // row_xmask xor 2
        GRIM_TSUM_DPP(q, 0x161);  // row_xmask xor 1
        #undef GRIM_TSUM_XOR16
        #undef GRIM_TSUM_DPP
    #else
        s0 += __shfl_xor(s0, 16);
        s1 += __shfl_xor(s1, 16);
        s2 += __shfl_xor(s2, 16);
        s3 += __shfl_xor(s3, 16);
        float a01 = (lane & 8) ? s1 : s0;
        float b01 = __shfl_xor((lane & 8) ? s0 : s1, 8);
        float p01 = a01 + b01;
        float a23 = (lane & 8) ? s3 : s2;
        float b23 = __shfl_xor((lane & 8) ? s2 : s3, 8);
        float p23 = a23 + b23;
        float a = (lane & 4) ? p23 : p01;
        float b = __shfl_xor((lane & 4) ? p01 : p23, 4);
        float q = a + b;
        q += __shfl_xor(q, 2);
        q += __shfl_xor(q, 1);
    #endif
        // Column c's sum lands on lane (c & 1) * 8 + (c >> 1) * 4; broadcast so
        // lane 0 holds all four (the GEMV store is lane-0 only).
        s0 = __shfl(q, 0);
        s1 = __shfl(q, 8);
        s2 = __shfl(q, 4);
        s3 = __shfl(q, 12);
    }

}
"#;

#[cfg(test)]
mod tests {
    use super::KERNEL_SOURCE;

    fn fp16_to_f32_host(lo: u8, hi: u8) -> f32 {
        let bits = u16::from_le_bytes([lo, hi]);
        let sign: u32 = (bits >> 15) as u32;
        let exp: u32 = ((bits >> 10) & 0x1F) as u32;
        let mant: u32 = (bits & 0x3FF) as u32;
        if exp == 0 {
            // Subnormal: the sign bit still applies, matching the device fn
            // `fp16_to_float_device` which does `return sign ? -res : res;`.
            // Every golden in this file uses a normal d, which is why this
            // stayed green: a wrong oracle that its own fixtures cannot reach.
            let v = (mant as f32) * 2f32.powi(-24);
            if sign == 1 { -v } else { v }
        } else if exp == 31 {
            f32::from_bits((sign << 31) | 0x7F800000 | (mant << 13))
        } else {
            f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
        }
    }

    /// Host mirror of the DEVICE fn `dequant_q4k_element` above.
    /// The standalone-dequant kernel has its own mirror in `q4k_dequant.rs`; the GEMM-fused path used by every.
    fn dequant_q4k_element_host(blk: &[u8], in_sb: usize) -> f32 {
        let d = fp16_to_f32_host(blk[0], blk[1]);
        let dmin = fp16_to_f32_host(blk[2], blk[3]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let group = in_sb / 64;
        let half = (in_sb % 64) / 32;
        let l = in_sb % 32;
        let is = 2 * group + half;

        let (sc, m) = if is < 4 {
            (scales[is] & 63, scales[is + 4] & 63)
        } else {
            let sc = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
            let m = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4);
            (sc, m)
        };

        let byte = qs[group * 32 + l];
        let q = if half != 0 { byte >> 4 } else { byte & 0xF };

        d * (sc as f32) * (q as f32) - dmin * (m as f32)
    }

    fn assert_close(a: f32, b: f32, msg: &str) {
        assert!(
            (a - b).abs() <= 1e-5 || (a - b).abs() / b.abs().max(1e-6) <= 1e-5,
            "{msg}: gemm-element mirror {a} != cpu oracle {b}"
        );
    }

    #[test]
    fn q4k_element_mirror_matches_cpu_oracle_high_bit_scales_golden() {
        // Golden block built so the DIVERGENT bits are non-zero AND differ: for sub-block s=4 the correct m takes its top 2 bits from scales[4] (top2 = 0b10), while the historical bug read them from scales[0] (top2 = 0b01).
        // Every weight 128..255 therefore discriminates the two formulas - the older fixtures masked all scale.
        let mut buf = vec![0u8; 144];
        buf[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d   = 1.0
        buf[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // min = 0.25
        let mut scales = [0u8; 12];
        scales[0] = 0x40; // sc0 low6=0, top2=0b01 (bug bait)
        scales[4] = 0x80; // m0 low6=0, top2=0b10 (true source of m4's high bits)
        scales[8] = 0x35; // sc4 lo nibble=5, m4 hi nibble=3
        buf[4..16].copy_from_slice(&scales);
        buf[16] = 4;
        buf[80] = 10 | (7 << 4); // out[128]: s=4 lo nibble path
        buf[81] = 6 | (2 << 4); // out[129]: s=4 lo nibble 6

        let oracle = grim_quant::dequant_q4k(&buf, 256).expect("cpu dequant");

        // Hand-derived expectation via ggml get_scale_min_k4(j=4): sc4 = (scales[8]&0xF)=5 | ((scales[0]>>6)<<4)=1<<4 -> sc4 = 21 m4 = (scales[8]>>4)=3 | ((scales[4]>>6)<<4)=2<<4 -> m4 = 35 out[128] = d*sc4*q - min*m4 = 21*10 - 0.25*35 = 201.25.
        // Under the scales[is-4] bug, m4 would be 3|(1<<4)=19 → 205.25.
        assert_close(
            oracle[128],
            21.0 * 10.0 - 0.25 * 35.0,
            "oracle itself must follow ggml q[j-0]",
        );
        // Second LO-nibble weight of the same s=4 sub-block: out[128+l],
        // l in 0..32 reads the lo nibble of qs byte 64+l. buf[81] lo = 6:
        assert_close(
            oracle[129],
            21.0 * 6.0 - 0.25 * 35.0,
            "oracle second s=4 weight",
        );
        // The hi nibble of byte 80 belongs to sub-block s=5 (all-zero scales here) - documents that hi weights of a 64-group use the ODD scale index, i.e.
        // out[160..192) are s=5 weights.
        assert_close(oracle[160], 0.0, "s=5 weights are zeroed by fixture");

        let mirror: Vec<f32> = (0..256)
            .map(|w| dequant_q4k_element_host(&buf, w))
            .collect();
        for (i, (&a, &b)) in mirror.iter().zip(oracle.iter()).enumerate() {
            assert_close(a, b, &format!("q4k element golden w={i}"));
        }
    }

    #[test]
    fn q4k_element_mirror_matches_cpu_oracle_full_range_random() {
        // Unlike the standalone-kernel fixtures, scale bytes here span the
        // FULL byte range so both cross-byte terms carry live high bits.
        let mut rng_state: u64 = 0xC0FF_EE12_3456_789A;
        let next = |st: &mut u64| {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 33) as u8
        };
        for _ in 0..64 {
            let mut buf = vec![0u8; 144];
            // Normalized f16 d/min, exponents bounded so the f16 value can
            // never overflow to inf (exp field ≤ 15+13 < 31).
            let d_exp = next(&mut rng_state) % 14;
            let d_bits = 0x3C00u16 + (d_exp as u16) * 0x400;
            buf[0..2].copy_from_slice(&d_bits.to_le_bytes());
            let min_exp = next(&mut rng_state) % 10;
            let min_bits = 0x3400u16 + (min_exp as u16) * 0x400;
            buf[2..4].copy_from_slice(&min_bits.to_le_bytes());
            for v in &mut buf[4..16] {
                *v = next(&mut rng_state); // FULL RANGE: high bits live
            }
            for v in &mut buf[16..144] {
                let lo = next(&mut rng_state) & 0xF;
                let hi = next(&mut rng_state) & 0xF;
                *v = lo | (hi << 4);
            }

            let oracle = grim_quant::dequant_q4k(&buf, 256).expect("cpu dequant");
            let mirror: Vec<f32> = (0..256)
                .map(|w| dequant_q4k_element_host(&buf, w))
                .collect();
            for (i, (&a, &b)) in mirror.iter().zip(oracle.iter()).enumerate() {
                assert_close(a, b, &format!("q4k element random mirror w={i}"));
            }
        }
    }

    #[test]
    fn q4k_element_device_source_pins_the_min_byte() {
        // Structural pin: the fused-GEMM device source must take m's top bits from scales[is] (ggml "q[j-0]") - the exact line the scales[is-4] mutation changes.
        // Positive and negative assertions.
        assert!(
            KERNEL_SOURCE.contains("m  = (scales[is + 4] >> 4)  | ((scales[is] >> 6) << 4);"),
            "dequant_q4k_element m-line drifted from grim_quant::get_scale_min_k4"
        );
        assert!(
            !KERNEL_SOURCE.contains(">> 4)  | ((scales[is - 4] >> 6)"),
            "dequant_q4k_element must NOT read m's top bits from scales[is-4]"
        );
    }
}
