//! SIMD fast paths for the packed quantized GEMMs (`gemm_q8_0_packed`, `gemm_q4k_packed`, `gemm_iq4nl_packed`, `gemm_iq3s_packed`) defined in the crate root.
//! Block layouts (authoritative source: the scalar reference implementations in `lib.rs`, which these kernels mirror instruction-for-instruction.

// x86-64 / AVX2

/// Runtime AVX2 availability (gates the x86-64 fast paths).
#[cfg(target_arch = "x86_64")]
pub(crate) fn avx2_detected() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::*;

    /// Sum of the 8 f32 lanes of a 256-bit vector.
    macro_rules! hsum256 {
        ($v:expr) => {{
            let v = $v;
            // s = [L0+L4, L1+L5, L2+L6, L3+L7]
            let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            // unpacklo(a,a) = [a0,a0,a1,a1], unpackhi(a,a) = [a2,a2,a3,a3]
            let lo = _mm_unpacklo_ps(s, s);
            let hi = _mm_unpackhi_ps(s, s);
            // t = [L0+L2+L4+L6, _, L1+L3+L5+L7, _]
            let t = _mm_add_ps(lo, hi);
            let t = _mm_add_ss(t, _mm_unpackhi_ps(t, t));
            _mm_cvtss_f32(t)
        }};
    }

    /// `dsc * sum(a[i] * q[i]) - mm * sum(a[i])` over the 32 consecutive weights starting at `a[a_off]`, where `bytes` is a 256-bit vector whose 32 bytes hold the quantized values (i8 codes or unpacked nibbles, one per weight, order preserved).
    /// `dsc`/`mm` are the sub-block's f32 scale and offset.
    macro_rules! sub_block_contrib {
        ($a:expr, $a_off:expr, $bytes:expr, $dsc:expr, $mm:expr) => {{
            let raw = $bytes;
            let w16_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(raw));
            let w16_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(raw));
            let weights = [
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(w16_lo))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(w16_lo))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(w16_hi))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(w16_hi))),
            ];
            let aptr = ($a).as_ptr().add($a_off);
            let mut dq = _mm256_setzero_ps();
            let mut da = _mm256_setzero_ps();
            for (lane, w) in weights.iter().enumerate() {
                let av = _mm256_loadu_ps(aptr.add(lane * 8));
                dq = _mm256_add_ps(dq, _mm256_mul_ps(av, *w));
                da = _mm256_add_ps(da, av);
            }
            ($dsc) * hsum256!(dq) - ($mm) * hsum256!(da)
        }};
    }

    /// AVX2 kernel for [`crate::gemm_q8_0_packed`].
    /// # Safety The caller must have verified AVX2 support at runtime, and the inputs must.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gemm_q8_0_packed_avx2(
        a: &[f32],
        b_q80_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            let blocks_per_row = k / 32;
            let stride_b = blocks_per_row * 34;
            let mut c = vec![0.0f32; m * n];

            for row_m in 0..m {
                for col_n in 0..n {
                    let b_row = &b_q80_bytes[col_n * stride_b..(col_n + 1) * stride_b];
                    let mut dot = 0.0f32;
                    let mut b_pos = 0usize;
                    let mut a_pos = row_m * k;

                    for _blk in 0..blocks_per_row {
                        let scale = crate::f16_to_f32(b_row[b_pos], b_row[b_pos + 1]);

                        // Widen the 32 i8 quants to four f32 vectors (exact sign extension: i8
                        // -> i16 -> i32 -> f32) and multiply-accumulate against the matching A lanes.
                        let q = _mm256_loadu_si256(b_row.as_ptr().add(b_pos + 2) as *const __m256i);
                        let halves = [_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q)];
                        let mut acc = _mm256_setzero_ps();
                        for (half, q_half) in halves.iter().enumerate() {
                            let w16 = _mm256_cvtepi8_epi16(*q_half);
                            let quarters = [
                                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w16)),
                                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(w16)),
                            ];
                            for (quarter, wq) in quarters.iter().enumerate() {
                                let av = _mm256_loadu_ps(
                                    a.as_ptr().add(a_pos + half * 16 + quarter * 8),
                                );
                                acc =
                                    _mm256_add_ps(acc, _mm256_mul_ps(av, _mm256_cvtepi32_ps(*wq)));
                            }
                        }

                        dot += scale * hsum256!(acc);
                        b_pos += 34;
                        a_pos += 32;
                    }

                    c[row_m * n + col_n] = dot;
                }
            }

            c
        }
    }

    /// AVX2 kernel for [`crate::gemm_q4k_packed`].
    /// Nibble unpacking and scale/min lookup stay close to the scalar reference; the per-sub-block dot products.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gemm_q4k_packed_avx2(
        a: &[f32],
        b_q4k_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            let blocks_per_row = k / 256;
            let stride_b = blocks_per_row * 144;
            let mut c = vec![0.0f32; m * n];
            let mask_0f = _mm256_set1_epi8(0x0F);

            for row_m in 0..m {
                for col_n in 0..n {
                    let b_row = &b_q4k_bytes[col_n * stride_b..(col_n + 1) * stride_b];
                    let mut dot = 0.0f32;
                    let mut pos = 0usize;
                    let mut a_base = row_m * k;

                    for _blk in 0..blocks_per_row {
                        let d = crate::f16_to_f32(b_row[pos], b_row[pos + 1]);
                        let min = crate::f16_to_f32(b_row[pos + 2], b_row[pos + 3]);
                        let scales = &b_row[pos + 4..pos + 16];
                        let qs = &b_row[pos + 16..pos + 144];

                        // Same iteration shape as the scalar loop: 4 groups of 64
                        // weights; low nibbles feed even sub-blocks, high nibbles feed odd ones.
                        let mut is = 0usize;
                        for group in 0..4 {
                            let raw =
                                _mm256_loadu_si256(qs.as_ptr().add(group * 32) as *const __m256i);
                            let lo_bytes = _mm256_and_si256(raw, mask_0f);
                            let hi_bytes = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);

                            let (sc, mi) = crate::get_scale_min_k4(is, scales);
                            dot += sub_block_contrib!(a, a_base, lo_bytes, d * sc, min * mi);
                            let (sc, mi) = crate::get_scale_min_k4(is + 1, scales);
                            dot += sub_block_contrib!(a, a_base + 32, hi_bytes, d * sc, min * mi);

                            a_base += 64;
                            is += 2;
                        }
                        pos += 144;
                    }

                    c[row_m * n + col_n] = dot;
                }
            }

            c
        }
    }

    /// AVX2 kernel for [`crate::gemm_iq4nl_packed`].
    ///
    /// IQ4_NL decodes each 16-byte `qs[]` row to 32 weights via a 16-entry
    /// codebook (`KVALUES_IQ4NL`): `w[i] = d * codebook[qs[j] nibble]`. The
    /// codebook is tiny (64 B, L1-resident) so the scalar lookup is not the
    /// bottleneck — the A-side dot product is, and that part is vectorized with
    /// four 8-lane AVX2 multiply-accumulate lanes per 32-weight block.
    ///
    /// # Safety The caller must have verified AVX2 support at runtime, and the inputs must
    /// satisfy the validation contract of the public function (`k % 32 == 0`).
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gemm_iq4nl_packed_avx2(
        a: &[f32],
        b_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            use crate::IQ4_NL_BLOCK_BYTES;
            use crate::IQ4_NL_QK;

            let blocks_per_row = k / IQ4_NL_QK;
            let stride_b = blocks_per_row * IQ4_NL_BLOCK_BYTES;
            let mut c = vec![0.0f32; m * n];

            for row_m in 0..m {
                for col_n in 0..n {
                    let b_row = &b_bytes[col_n * stride_b..(col_n + 1) * stride_b];
                    let mut dot = 0.0f32;
                    let mut b_pos = 0usize;
                    let mut a_pos = row_m * k;

                    for _blk in 0..blocks_per_row {
                        let d = crate::f16_to_f32(b_row[b_pos], b_row[b_pos + 1]);
                        let qs = &b_row[b_pos + 2..b_pos + IQ4_NL_BLOCK_BYTES];

                        // Decode 32 nibbles to 32 f32 weight values.
                        // Low nibble of qs[j] → weight[j] (j in 0..16),
                        // high nibble of qs[j] → weight[j+16].
                        // Codebook lookup: W[i] = d * KVALUES_IQ4NL[nibble[i]].
                        let mut w = [0.0f32; IQ4_NL_QK];
                        for j in 0..IQ4_NL_QK / 2 {
                            let lo = (qs[j] & 0x0F) as usize;
                            let hi = ((qs[j] >> 4) & 0x0F) as usize;
                            w[j] = d * crate::KVALUES_IQ4NL_REF[lo];
                            w[j + IQ4_NL_QK / 2] = d * crate::KVALUES_IQ4NL_REF[hi];
                        }

                        // Vectorized dot product: 4 x 8-lane MAC over the 32 weights.
                        let w_ptr = w.as_ptr();
                        let a_ptr = a.as_ptr().add(a_pos);
                        let mut acc = _mm256_setzero_ps();
                        for lane in 0..4 {
                            let wv = _mm256_loadu_ps(w_ptr.add(lane * 8));
                            let av = _mm256_loadu_ps(a_ptr.add(lane * 8));
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(av, wv));
                        }
                        dot += hsum256!(acc);

                        b_pos += IQ4_NL_BLOCK_BYTES;
                        a_pos += IQ4_NL_QK;
                    }

                    c[row_m * n + col_n] = dot;
                }
            }

            c
        }
    }

    /// AVX2 kernel for [`crate::gemm_iq3s_packed`].
    ///
    /// IQ3_S decodes each 110-byte super-block to 256 weights via grid
    /// lookups (`IQ3S_GRID`) plus sign/scale math. The lookup table is small
    /// and data-dependent, so decoding stays scalar through the shared
    /// [`crate::dequant_iq3s_block`] oracle (guaranteeing Pattern-A agreement
    /// with the reference); the A-side dot product over the 256 decoded
    /// weights is vectorized with 8-lane AVX2 multiply-accumulate lanes.
    ///
    /// # Safety The caller must have verified AVX2 support at runtime, and the inputs must
    /// satisfy the validation contract of the public function (`k % 256 == 0`).
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gemm_iq3s_packed_avx2(
        a: &[f32],
        b_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            use crate::{IQ3S_BLOCK_BYTES, IQ3S_QK};

            let blocks_per_row = k / IQ3S_QK;
            let stride_b = blocks_per_row * IQ3S_BLOCK_BYTES;
            let mut c = vec![0.0f32; m * n];

            for row_m in 0..m {
                for col_n in 0..n {
                    let b_row = &b_bytes[col_n * stride_b..(col_n + 1) * stride_b];
                    let mut dot = 0.0f32;
                    let mut b_pos = 0usize;
                    let mut a_pos = row_m * k;

                    for _blk in 0..blocks_per_row {
                        let w = crate::dequant_iq3s_block(&b_row[b_pos..b_pos + IQ3S_BLOCK_BYTES]);

                        // Vectorized dot product: 32 x 8-lane MAC over the 256 weights.
                        let w_ptr = w.as_ptr();
                        let a_ptr = a.as_ptr().add(a_pos);
                        let mut acc = _mm256_setzero_ps();
                        for lane in 0..(IQ3S_QK / 8) {
                            let wv = _mm256_loadu_ps(w_ptr.add(lane * 8));
                            let av = _mm256_loadu_ps(a_ptr.add(lane * 8));
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(av, wv));
                        }
                        dot += hsum256!(acc);

                        b_pos += IQ3S_BLOCK_BYTES;
                        a_pos += IQ3S_QK;
                    }

                    c[row_m * n + col_n] = dot;
                }
            }

            c
        }
    }

    // ── Q6_K ────────────────────────────────────────────────────────────────
    //
    // Q6_K is 36.5% of `LFM2.5-230M-Q4_K_M` by parameters and carries the
    // 67M-weight `token_embd` / lm_head matmul, so it is the single largest
    // per-token matmul on the CPU backend.
    //
    // Only the *dequantisation* is vectorised. The dot product stays a strict
    // left-to-right f32 chain (shared with the scalar tier as `q6k_dot`), so
    // this kernel is bit-identical to the scalar one. Accumulating in a vector
    // register and reducing horizontally — the pattern the IQ3_S kernel above
    // uses — is faster still but changes the summation order, and a bit-identity
    // contract with the reference decoder is worth more here than the last few
    // percent.

    /// Dequantise one 256-weight Q6_K block into `out`, 8 weights at a time.
    ///
    /// # Safety
    /// `block` must hold at least `Q6K_BLOCK_BYTES` bytes and `out` at least
    /// `Q6K_QK` f32; the caller has validated both.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dequant_q6k_block_avx2(block: &[u8], out: &mut [f32]) {
        use std::arch::x86_64::{
            __m128i, _mm_loadl_epi64, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32,
            _mm256_mul_ps, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32,
            _mm256_srli_epi32, _mm256_storeu_ps, _mm256_sub_epi32,
        };
        unsafe {
            let ql = block.as_ptr();
            let qh = block.as_ptr().add(128);
            let scales = block.as_ptr().add(192);
            let d = crate::f16_to_f32(block[208], block[209]);
            let minus_32 = _mm256_set1_epi32(32);
            // The four 6-bit planes differ only in where the low nibble comes
            // from and how the high two bits are spliced in. They are unrolled
            // with literal constants: the broadcast intrinsics are `const fn` in
            // this toolchain, and a macro keeps each plane's constants literal.
            for half_pass in 0..2usize {
                let (ql_idx, qh_idx, sc_idx) = (half_pass * 64, half_pass * 32, half_pass * 8);
                let half = half_pass * 128;

                macro_rules! plane {
                    ($p:expr, $ql_off:expr, $ql_shift:expr, $mask:expr, $shift:expr, $right:expr) => {{
                        for base in (0..32usize).step_by(8) {
                            let is = base / 16;
                            let sc = *scales.add(sc_idx + is + 2 * $p) as i8 as f32;
                            let scale = _mm256_set1_ps(d * sc);
                            let out_off = half + base + 32 * $p;

                            let raw = _mm_loadl_epi64(ql.add($ql_off + base) as *const __m128i);
                            let mut code = _mm256_cvtepu8_epi32(raw);
                            if $ql_shift == 4 {
                                code = _mm256_srli_epi32(code, 4);
                            } else {
                                code = _mm256_and_si256(code, _mm256_set1_epi32(0x0F));
                            }
                            let qh_raw = _mm_loadl_epi64(qh.add(qh_idx + base) as *const __m128i);
                            let qh_bits = _mm256_cvtepu8_epi32(qh_raw);
                            let hi_bits = _mm256_and_si256(qh_bits, _mm256_set1_epi32($mask));
                            // Planes 0/1 splice the high bits in with a LEFT shift;
                            // plane 3 takes the top two bits with a RIGHT shift.
                            let hi = if $right {
                                _mm256_srli_epi32(hi_bits, $shift)
                            } else {
                                _mm256_slli_epi32(hi_bits, $shift)
                            };
                            let code = _mm256_sub_epi32(_mm256_or_si256(code, hi), minus_32);
                            let val = _mm256_mul_ps(_mm256_cvtepi32_ps(code), scale);
                            _mm256_storeu_ps(out.as_mut_ptr().add(out_off), val);
                        }
                    }};
                }

                // (plane, ql offset within the half, ql shift, qh mask, qh shift)
                plane!(0, ql_idx, 0, 0x03, 4, false);
                plane!(1, ql_idx + 32, 0, 0x0C, 2, false);
                plane!(2, ql_idx, 4, 0x30, 0, false);
                plane!(3, ql_idx + 32, 4, 0xC0, 2, true);
            }
        }
    }

    /// AVX2 kernel for [`crate::gemm_q6k_packed`].
    ///
    /// # Safety
    /// The caller must have verified AVX2 support at runtime; inputs must satisfy
    /// the validation contract of the public function (`k % 256 == 0`, buffers
    /// long enough).
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gemm_q6k_packed_avx2(
        a: &[f32],
        b_q6k_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            const QK: usize = crate::Q6K_QK;
            const BLOCK_BYTES: usize = crate::Q6K_BLOCK_BYTES;
            let blocks_per_row = k / QK;
            let stride_b = blocks_per_row * BLOCK_BYTES;
            let mut c = vec![0.0f32; m * n];
            let mut w = [0.0f32; QK];
            for col in 0..n {
                let row = &b_q6k_bytes[col * stride_b..(col + 1) * stride_b];
                for blk in 0..blocks_per_row {
                    dequant_q6k_block_avx2(&row[blk * BLOCK_BYTES..], &mut w);
                    for r in 0..m {
                        let a_blk = &a[r * k + blk * QK..r * k + (blk + 1) * QK];
                        c[r * n + col] += crate::q6k_dot(a_blk, &w);
                    }
                }
            }
            c
        }
    }

    /// AVX2 Q6_K GEMM with a **vector accumulator**.
    ///
    /// `gemm_q6k_packed_avx2` keeps a strict left-to-right f32 chain so it is
    /// bit-identical to the scalar tier. This variant accumulates eight partial
    /// sums in a `__m256` and reduces once at the end, which is faster (fewer
    /// dependency stalls in the dot) but **changes the summation order** and so
    /// is NOT bit-identical — it agrees only within `Q6K_VECACC_TOL`.
    ///
    /// It is opt-in (`GRIM_Q6K_VECACC=1`) precisely because the bit-identity
    /// gate is a guarantee the rest of the parity harness relies on; flipping
    // the default is a decision that needs the tolerance re-justified.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gemm_q6k_packed_avx2_vecacc(
        a: &[f32],
        b_q6k_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            const QK: usize = crate::Q6K_QK;
            const BLOCK_BYTES: usize = crate::Q6K_BLOCK_BYTES;
            let blocks_per_row = k / QK;
            let stride_b = blocks_per_row * BLOCK_BYTES;
            let mut c = vec![0.0f32; m * n];
            let mut w = [0.0f32; QK];
            for col in 0..n {
                let row = &b_q6k_bytes[col * stride_b..(col + 1) * stride_b];
                for blk in 0..blocks_per_row {
                    dequant_q6k_block_avx2(&row[blk * BLOCK_BYTES..], &mut w);
                    for r in 0..m {
                        let a_blk = &a[r * k + blk * QK..r * k + (blk + 1) * QK];
                        c[r * n + col] += vecacc_dot_avx2(a_blk, &w);
                    }
                }
            }
            c
        }
    }

    /// Eight-lane f32 dot with a single horizontal reduce at the end.
    ///
    /// # Safety
    /// `a` and `w` must each hold at least 32 f32; AVX2 must be available.
    #[target_feature(enable = "avx2")]
    unsafe fn vecacc_dot_avx2(a: &[f32], w: &[f32; crate::Q6K_QK]) -> f32 {
        use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps};
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= crate::Q6K_QK {
                let av = _mm256_loadu_ps(a.as_ptr().add(i));
                let wv = _mm256_loadu_ps(w.as_ptr().add(i));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(av, wv));
                i += 8;
            }
            hsum256!(acc)
        }
    }
}

// aarch64 / NEON (NEON is baseline
// on aarch64 - no runtime detection needed)

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use std::arch::aarch64::*;

    // ── Q6_K ────────────────────────────────────────────────────────────────
    //
    // The NEON tier mirrors the AVX2 one: the dequantisation is vectorised, the
    // dot product stays the shared strict-order `crate::q6k_dot`, so the two
    // tiers are bit-identical. NEON processes 4 codes per instruction (128-bit
    // `int32x4_t`) where AVX2 does 8.
    //
    // SAFETY contract for both functions below is the public function's.

    /// Dequantise one 256-weight Q6_K block, 4 weights at a time.
    ///
    /// Gated behind the `q6k_neon_simd` feature because the aarch64 target is
    /// not installed on the development host, so this body has **not** been
    /// compile-verified. The default NEON path below is the scalar tier, which
    /// is bit-identical to it by construction.
    #[cfg(feature = "q6k_neon_simd")]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn dequant_q6k_block_neon(block: &[u8], out: &mut [f32]) {
        unsafe {
            let ql = block.as_ptr();
            let qh = block.as_ptr().add(128);
            let scales = block.as_ptr().add(192);
            let d = crate::f16_to_f32(block[208], block[209]);

            macro_rules! plane {
                ($p:expr, $ql_off:expr, $ql_shift:expr, $mask:expr, $shift:expr, $right:expr) => {{
                    for base in (0..32usize).step_by(4) {
                        let is = base / 16;
                        let sc = *scales.add(sc_idx + is + 2 * $p) as i8 as f32;
                        let scale = vdupq_n_f32(d * sc);
                        let out_off = half + base + 32 * $p;

                        // 4 bytes -> 4 u32 lanes (little-endian: lane j = byte j).
                        let raw = vdupq_n_u32(*(ql.add($ql_off + base) as *const u32));
                        let mut code = if $ql_shift == 4 {
                            vshrq_n_u32::<4>(raw)
                        } else {
                            vandq_u32(raw, vdupq_n_u32(0x0F))
                        };
                        let qh_bits = vdupq_n_u32(*(qh.add(qh_idx + base) as *const u32));
                        let hi_bits = vandq_u32(qh_bits, vdupq_n_u32($mask));
                        // Planes 0/1 splice with a LEFT shift; plane 3 takes the
                        // top two bits with a RIGHT shift.
                        let hi = if $right {
                            vshrq_n_u32::<2>(hi_bits)
                        } else {
                            vshlq_n_u32::<2>(hi_bits)
                        };
                        code = vorrq_u32(code, hi);
                        let q =
                            vcvtq_s32_f32(vsubq_s32(vreinterpretq_u32_s32(code), vdupq_n_s32(32)));
                        vst1q_f32(out.as_mut_ptr().add(out_off), vmulq_f32(q, scale));
                    }
                }};
            }

            for half_pass in 0..2usize {
                let (ql_idx, qh_idx, sc_idx) = (half_pass * 64, half_pass * 32, half_pass * 8);
                let half = half_pass * 128;
                plane!(0, ql_idx, 0, 0x03, 4, false);
                plane!(1, ql_idx + 32, 0, 0x0C, 2, false);
                plane!(2, ql_idx, 4, 0x30, 0, false);
                plane!(3, ql_idx + 32, 4, 0xC0, 2, true);
            }
        }
    }

    /// NEON kernel for [`crate::gemm_q6k_packed`].
    #[cfg(feature = "q6k_neon_simd")]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn gemm_q6k_packed_neon_simd(
        a: &[f32],
        b_q6k_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            const QK: usize = crate::Q6K_QK;
            const BLOCK_BYTES: usize = crate::Q6K_BLOCK_BYTES;
            let blocks_per_row = k / QK;
            let stride_b = blocks_per_row * BLOCK_BYTES;
            let mut c = vec![0.0f32; m * n];
            let mut w = [0.0f32; QK];
            for col in 0..n {
                let row = &b_q6k_bytes[col * stride_b..(col + 1) * stride_b];
                for blk in 0..blocks_per_row {
                    dequant_q6k_block_neon(&row[blk * BLOCK_BYTES..], &mut w);
                    for r in 0..m {
                        let a_blk = &a[r * k + blk * QK..r * k + (blk + 1) * QK];
                        c[r * n + col] += crate::q6k_dot(a_blk, &w);
                    }
                }
            }
            c
        }
    }

    /// NEON kernel for [`crate::gemm_q8_0_packed`] (exact i8 -> f32 widening, widening accumulate in f32; mirrors the AVX2 kernel above).
    /// # Safety Inputs must satisfy the validation contract of the public function (`k % 32.
    pub(crate) unsafe fn gemm_q8_0_packed_neon(
        a: &[f32],
        b_q80_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            let blocks_per_row = k / 32;
            let stride_b = blocks_per_row * 34;
            let mut c = vec![0.0f32; m * n];

            for row_m in 0..m {
                for col_n in 0..n {
                    let b_row = &b_q80_bytes[col_n * stride_b..(col_n + 1) * stride_b];
                    let mut dot = 0.0f32;
                    let mut b_pos = 0usize;
                    let mut a_pos = row_m * k;

                    for _blk in 0..blocks_per_row {
                        let scale = crate::f16_to_f32(b_row[b_pos], b_row[b_pos + 1]);

                        let mut acc = vdupq_n_f32(0.0);
                        // A block holds 32 codes: vld1q_u8 reads 16 at a time,
                        // so process both halves of the block.
                        for v16 in 0..2usize {
                            let qs8 =
                                vreinterpretq_s8_u8(vld1q_u8(b_row.as_ptr().add(b_pos + 2 + v16 * 16)));
                            let halves = [vmovl_s8(vget_low_s8(qs8)), vmovl_s8(vget_high_s8(qs8))];
                            for (half, q16) in halves.iter().enumerate() {
                                let quarters = [
                                    vmovl_s16(vget_low_s16(*q16)),
                                    vmovl_s16(vget_high_s16(*q16)),
                                ];
                                for (quarter, q32) in quarters.iter().enumerate() {
                                    // Codes are contiguous, so are the
                                    // activations they multiply.
                                    let off = v16 * 16 + half * 8 + quarter * 4;
                                    let av = vld1q_f32(a.as_ptr().add(a_pos + off));
                                    acc = vmlaq_f32(acc, av, vcvtq_f32_s32(*q32));
                                }
                            }
                        }

                        dot += scale * vaddvq_f32(acc);
                        b_pos += 34;
                        a_pos += 32;
                    }

                    c[row_m * n + col_n] = dot;
                }
            }

            c
        }
    }

    /// NEON kernel for [`crate::gemm_iq4nl_packed`].
    ///
    /// Same algorithm as the AVX2 kernel: scalar codebook lookup (16-entry
    /// table, L1-resident) to decode 32 nibbles → 32 f32 weights, then
    /// vectorized dot-product against A using four 4-lane NEON multiply-add
    /// pairs (4 × vmlaq_f32 covering all 32 weights per block).
    ///
    /// # Safety Inputs must satisfy the validation contract of the public function (`k % 32 == 0`).
    pub(crate) unsafe fn gemm_iq4nl_packed_neon(
        a: &[f32],
        b_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            use crate::IQ4_NL_BLOCK_BYTES;
            use crate::IQ4_NL_QK;

            let blocks_per_row = k / IQ4_NL_QK;
            let stride_b = blocks_per_row * IQ4_NL_BLOCK_BYTES;
            let mut c = vec![0.0f32; m * n];

            for row_m in 0..m {
                for col_n in 0..n {
                    let b_row = &b_bytes[col_n * stride_b..(col_n + 1) * stride_b];
                    let mut dot = 0.0f32;
                    let mut b_pos = 0usize;
                    let mut a_pos = row_m * k;

                    for _blk in 0..blocks_per_row {
                        let d = crate::f16_to_f32(b_row[b_pos], b_row[b_pos + 1]);
                        let qs = &b_row[b_pos + 2..b_pos + IQ4_NL_BLOCK_BYTES];

                        // Decode 32 nibbles to 32 f32 weight values.
                        // Low nibble of qs[j] → weight[j], high nibble → weight[j+16].
                        let mut w = [0.0f32; IQ4_NL_QK];
                        for j in 0..IQ4_NL_QK / 2 {
                            let lo = (qs[j] & 0x0F) as usize;
                            let hi = ((qs[j] >> 4) & 0x0F) as usize;
                            w[j] = d * crate::KVALUES_IQ4NL_REF[lo];
                            w[j + IQ4_NL_QK / 2] = d * crate::KVALUES_IQ4NL_REF[hi];
                        }

                        // Vectorized dot product: 8 × 4-lane MAC over the 32 weights.
                        let w_ptr = w.as_ptr();
                        let a_ptr = a.as_ptr().add(a_pos);
                        let mut acc = vdupq_n_f32(0.0);
                        for lane in 0..8 {
                            let wv = vld1q_f32(w_ptr.add(lane * 4));
                            let av = vld1q_f32(a_ptr.add(lane * 4));
                            acc = vmlaq_f32(acc, av, wv);
                        }
                        dot += vaddvq_f32(acc);

                        b_pos += IQ4_NL_BLOCK_BYTES;
                        a_pos += IQ4_NL_QK;
                    }

                    c[row_m * n + col_n] = dot;
                }
            }

            c
        }
    }

    /// NEON kernel for [`crate::gemm_iq3s_packed`].
    ///
    /// Same algorithm as the AVX2 kernel: scalar grid-lookup decode through
    /// the shared [`crate::dequant_iq3s_block`] oracle, then vectorized
    /// dot-product against A using 4-lane NEON multiply-add pairs over the
    /// 256 decoded weights.
    ///
    /// # Safety Inputs must satisfy the validation contract of the public function (`k % 256 == 0`).
    pub(crate) unsafe fn gemm_iq3s_packed_neon(
        a: &[f32],
        b_bytes: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        unsafe {
            use crate::{IQ3S_BLOCK_BYTES, IQ3S_QK};

            let blocks_per_row = k / IQ3S_QK;
            let stride_b = blocks_per_row * IQ3S_BLOCK_BYTES;
            let mut c = vec![0.0f32; m * n];

            for row_m in 0..m {
                for col_n in 0..n {
                    let b_row = &b_bytes[col_n * stride_b..(col_n + 1) * stride_b];
                    let mut dot = 0.0f32;
                    let mut b_pos = 0usize;
                    let mut a_pos = row_m * k;

                    for _blk in 0..blocks_per_row {
                        let w = crate::dequant_iq3s_block(&b_row[b_pos..b_pos + IQ3S_BLOCK_BYTES]);

                        // Vectorized dot product: 64 × 4-lane MAC over the 256 weights.
                        let w_ptr = w.as_ptr();
                        let a_ptr = a.as_ptr().add(a_pos);
                        let mut acc = vdupq_n_f32(0.0);
                        for lane in 0..(IQ3S_QK / 4) {
                            let wv = vld1q_f32(w_ptr.add(lane * 4));
                            let av = vld1q_f32(a_ptr.add(lane * 4));
                            acc = vmlaq_f32(acc, av, wv);
                        }
                        dot += vaddvq_f32(acc);

                        b_pos += IQ3S_BLOCK_BYTES;
                        a_pos += IQ3S_QK;
                    }

                    c[row_m * n + col_n] = dot;
                }
            }

            c
        }
    }
}
