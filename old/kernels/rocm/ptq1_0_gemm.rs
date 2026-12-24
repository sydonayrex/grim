//! PTQ1_0 (GGUF tag 143) ternary decode GEMV for ROCm.
//!
//! PTQ1_0 is a 1.75-bit ternary format: 128 weights per 28-byte block =
//! `qs[24]` (five trits per byte) + `qh[2]` (four trits per byte) + one fp16
//! delta **at the end of the block**. Every weight is `digit * d` with
//! `digit in {-1, 0, +1}`, so a whole block shares one scale.
//!
//! The kernel decodes the packed trits through a small LDS table
//! (`s_digit[trit][byte] -> signed digit`), assembles four digits into one int8x4
//! operand and runs the exact signed int8 dot against Q8_0 activations
//! (`grim_ptq1_sdot4`: `V_DOT4_I32_IU8` via `sudot4` with both operands signed
//! on gfx11/12, `V_DOT4_I32_I8` on gfx10, scalar elsewhere). The integer sum is
//! exact; only the per-32-activation-block scale multiply is floating point:
//! `acc += d0 * (d_a * isum)`.
//!
//! # Scope
//!
//! Decode GEMV only. A prefill/GEMM tile is outstanding: `PTQ1_0` has no
//! loader route (grim-format maps GGUF tag 143 to `Unsupported`), so a prefill
//! path is unreachable and unmeasurable today; the multi-row weight-reuse
//! tile belongs with that route, not ahead of it. Rows are still covered -
//! the GEMV runs one wave per row via `blockIdx.y`.
//!
//! The weight order inside a block is the format contract, identical to
//! [`grim_quant::dequant_ptq1_0`]:
//!
//! | weights   | source        | trit |
//! |-----------|---------------|------|
//! | `16n + m` | `qs[m]`       | `n`  |
//! | `80+8n + m` | `qs[16 + m]` | `n`  |
//! | `120+2n + b` | `qh[b]`     | `n`  |
//!
//! A trit is `((q * 3^n) mod 256) * 3 >> 8` (the packed byte is a ceil-encoded
//! base-243 number). This module owns the GPU kernel, a host mirror of its
//! integer program, a synthetic PTQ1_0/Q8_0 harness and the oracle tests
//! against the host dequant.

/// Weights per PTQ1_0 block.
pub const PTQ1_0_BLOCK_SIZE: usize = 128;
/// Bytes per PTQ1_0 block: `qs[24] + qh[2] + fp16 delta`.
pub const PTQ1_0_BLOCK_BYTES: usize = 28;
/// `qs` bytes in a block.
pub const PTQ1_0_QS_BYTES: usize = 24;
/// `qh` bytes in a block.
pub const PTQ1_0_QH_BYTES: usize = 2;
/// Offset of the fp16 delta inside a block (the format puts it LAST).
pub const PTQ1_0_DELTA_OFFSET: usize = 26;
/// Activations per Q8_0 block.
pub const Q8_0_BLOCK_SIZE: usize = 32;
/// Bytes per Q8_0 block: fp16 scale + 32 int8 codes.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// HIP source for `grim_dot4_ptq1_0_q80_gemv`.
///
/// Grid `(ceil(N/4), M)`, block `(32, 1, 1)`: one wave per four output columns,
/// each lane owning whole 128-weight blocks strided by the wave size.
/// `A_q80` is `[M][K/32]` Q8_0 blocks, `B_ptq1_0` is `[N][K/128]` PTQ1_0 blocks,
/// `K` must be a multiple of 128.
pub const KERNEL_SOURCE: &str = r#"
// PTQ1_0 (GGUF tag 143) ternary decode GEMV.
//
// Block: qs[24] (5 trits/byte) + qh[2] (4 trits/byte) + fp16 delta LAST.
// Weight order matches grim_quant::dequant_ptq1_0:
//   j = 16n + m     (n<5, m<16) from qs[m]      trit n
//   j = 80 + 8n + m (n<5, m<8)  from qs[16 + m] trit n
//   j = 120 + 2n + b (n<4, b<2) from qh[b]      trit n
// Every weight is (trit - 1) * delta: one scale per 128 weights.

#define GRIM_PTQ1_0_QK    128
#define GRIM_PTQ1_0_BYTES 28
#define GRIM_Q8_0_QK      32
#define GRIM_Q8_0_BYTES   34

// One trit of a packed byte: the byte is a ceil-encoded base-243 number and
// the reference decode wraps the product to 8 bits before the final shift.
__device__ __forceinline__ int grim_ptq1_trit(unsigned int q, int n) {
    const unsigned int p3 = n == 0 ? 1u : n == 1 ? 3u : n == 2 ? 9u : n == 3 ? 27u : 81u;
    const unsigned int wrapped = (q * p3) & 0xFFu;
    return (int)((wrapped * 3u) >> 8);
}

// Exact 4-way int8 dot. gfx11/12 use V_DOT4_I32_IU8 with both operands signed;
// gfx10 uses V_DOT4_I32_I8; elsewhere a scalar fallback keeps the same math.
__device__ __forceinline__ int grim_ptq1_sdot4(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return (int)((signed char)(a & 0xff))        * (int)((signed char)(b & 0xff))
         + (int)((signed char)((a >> 8) & 0xff))  * (int)((signed char)((b >> 8) & 0xff))
         + (int)((signed char)((a >> 16) & 0xff)) * (int)((signed char)((b >> 16) & 0xff))
         + (int)((signed char)((a >> 24) & 0xff)) * (int)((signed char)((b >> 24) & 0xff))
         + c;
#endif
}

__device__ __forceinline__ int grim_ptq1_digit(const signed char s_digit[5][257], int n, unsigned int q) {
    return (int)(unsigned char)s_digit[n][q];
}

// Four packed bytes at the same trit -> one int8x4 dot operand. The four
// weights they carry are consecutive, so the activation operand is a plain
// 4-byte load.
__device__ __forceinline__ int grim_ptq1_word(const signed char s_digit[5][257], int n, const unsigned char* q4) {
    return grim_ptq1_digit(s_digit, n, q4[0])
         | (grim_ptq1_digit(s_digit, n, q4[1]) << 8)
         | (grim_ptq1_digit(s_digit, n, q4[2]) << 16)
         | (grim_ptq1_digit(s_digit, n, q4[3]) << 24);
}

__device__ __forceinline__ int grim_ptq1_ld4(const signed char* p) {
    int v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

extern "C" __global__ void grim_dot4_ptq1_0_q80_gemv(
    const unsigned char* __restrict__ A_q80,
    const unsigned char* __restrict__ B_ptq1_0,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;

    // Shared decode table: byte -> signed ternary digit for every trit index.
    // The 1-byte row pad keeps trit rows off a shared bank phase. It is not a
    // cross-trit conflict fix: n is wave-uniform within one instruction (all
    // lanes run the same unrolled group), and conflicts inside a row are
    // data-dependent on the q values.
    __shared__ signed char s_digit[5][257];
    for (int i = threadIdx.x; i < 5 * 256; i += blockDim.x) {
        const int n = i >> 8;
        const int q = i & 255;
        s_digit[n][q] = (signed char)(grim_ptq1_trit((unsigned int)q, n) - 1);
    }
    __syncthreads();

    // After the barrier: an early return here can never strand a wave.
    if (row >= M || col_base >= N) return;

    const int n_wblk = K / GRIM_PTQ1_0_QK;
    const int n_ablk = K / GRIM_Q8_0_QK;
    const unsigned char* a_row = A_q80 + (long long)row * n_ablk * GRIM_Q8_0_BYTES;

    const int active = (col_base + 4 <= N) ? 4 : (N - col_base);
    const unsigned char* b_col[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active)
                 ? B_ptq1_0 + (long long)(col_base + j) * n_wblk * GRIM_PTQ1_0_BYTES
                 : 0;
    }

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_wblk; blk += 32) {
        // The four Q8_0 activation blocks that pair with this 128-weight block.
        const unsigned char* ab[4];
        #pragma unroll
        for (int kk = 0; kk < 4; kk++)
            ab[kk] = a_row + (long long)(blk * 4 + kk) * GRIM_Q8_0_BYTES;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active) break;
            const unsigned char* w  = b_col[j] + blk * GRIM_PTQ1_0_BYTES;
            const unsigned char* qs = w;
            const unsigned char* qh = w + 24;
            const float d0 = fp16_to_float_device(((const unsigned short*)(w + 26))[0]);

            #pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const unsigned char* ap = ab[kk];
                const float da = fp16_to_float_device(((const unsigned short*)ap)[0]);
                const signed char* qy = (const signed char*)(ap + 2);
                int isum = 0;
                if (kk < 2) {
                    // Stage A, trits 2kk and 2kk+1: weights 16n + m.
                    #pragma unroll
                    for (int t = 0; t < 2; t++) {
                        const int n = 2 * kk + t;
                        #pragma unroll
                        for (int g = 0; g < 4; g++)
                            isum = grim_ptq1_sdot4(
                                grim_ptq1_word(s_digit, n, qs + 4 * g),
                                grim_ptq1_ld4(qy + 16 * t + 4 * g), isum);
                    }
                } else if (kk == 2) {
                    // Stage A trit 4 (64..79), then stage B trits 0,1 (80..95).
                    #pragma unroll
                    for (int g = 0; g < 4; g++)
                        isum = grim_ptq1_sdot4(
                            grim_ptq1_word(s_digit, 4, qs + 4 * g),
                            grim_ptq1_ld4(qy + 4 * g), isum);
                    #pragma unroll
                    for (int t = 0; t < 2; t++) {
                        #pragma unroll
                        for (int g = 0; g < 2; g++)
                            isum = grim_ptq1_sdot4(
                                grim_ptq1_word(s_digit, t, qs + 16 + 4 * g),
                                grim_ptq1_ld4(qy + 16 + 8 * t + 4 * g), isum);
                    }
                } else {
                    // Stage B trits 2,3 (96..111), trit 4 (112..119), qh (120..127).
                    #pragma unroll
                    for (int t = 0; t < 2; t++) {
                        #pragma unroll
                        for (int g = 0; g < 2; g++)
                            isum = grim_ptq1_sdot4(
                                grim_ptq1_word(s_digit, 2 + t, qs + 16 + 4 * g),
                                grim_ptq1_ld4(qy + 8 * t + 4 * g), isum);
                    }
                    #pragma unroll
                    for (int g = 0; g < 2; g++)
                        isum = grim_ptq1_sdot4(
                            grim_ptq1_word(s_digit, 4, qs + 16 + 4 * g),
                            grim_ptq1_ld4(qy + 16 + 4 * g), isum);
                    #pragma unroll
                    for (int b = 0; b < 2; b++) {
                        const int dw = grim_ptq1_digit(s_digit, 0, qh[b])
                                     | (grim_ptq1_digit(s_digit, 1, qh[b]) << 8)
                                     | (grim_ptq1_digit(s_digit, 2, qh[b]) << 16)
                                     | (grim_ptq1_digit(s_digit, 3, qh[b]) << 24);
                        const int aw = ((unsigned char)qy[24 + b])
                                     | ((unsigned char)qy[26 + b] << 8)
                                     | ((unsigned char)qy[28 + b] << 16)
                                     | ((unsigned char)qy[30 + b] << 24);
                        isum = grim_ptq1_sdot4(dw, aw, isum);
                    }
                }
                facc[j] += d0 * (da * (float)isum);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < 4; j++)
            if (j < active) C[(long long)row * N + col_base + j] = facc[j];
    }
}
"#;

// ── Host harness (oracle side) ───────────────────────────────────────────────
//
// Everything below runs on the CPU: a synthetic PTQ1_0/Q8_0 generator, a host
// mirror of the kernel's integer program, and the dequant-based oracle. The
// GPU parity test at the bottom launches the real kernel through the device
// API when the GPU test tier is enabled.

#[cfg(test)]
mod tests {
    use super::*;

    // ── format helpers ──────────────────────────────────────────────────────

    /// One trit of a packed byte, mirroring [`grim_quant::dequant_ptq1_0`]'s
    /// private `ptq1_0_trit` exactly (including the 8-bit wrap).
    fn ptq1_trit(q: u8, n: usize) -> i32 {
        const POW3: [u8; 5] = [1, 3, 9, 27, 81];
        let scaled = q.wrapping_mul(POW3[n]);
        (((scaled as u16) * 3) >> 8) as i32
    }

    fn f16_at(bytes: &[u8], off: usize) -> f32 {
        half::f16::from_bits(u16::from_le_bytes([bytes[off], bytes[off + 1]])).to_f32()
    }

    /// Byte value whose five trits equal `trits` (every 5-tuple is reachable).
    fn encode_trit5(trits: [i32; 5]) -> u8 {
        for q in 0..=255u8 {
            if (0..5).all(|n| ptq1_trit(q, n) == trits[n]) {
                return q;
            }
        }
        panic!("no byte encodes trits {trits:?}");
    }

    /// Four-trit encoder for the `qh` bytes (the fifth trit is unused).
    fn encode_trit4(trits: [i32; 4]) -> u8 {
        for q in 0..=255u8 {
            if (0..4).all(|n| ptq1_trit(q, n) == trits[n]) {
                return q;
            }
        }
        panic!("no byte encodes trits {trits:?}");
    }

    /// Synthetic PTQ1_0 block from 128 ternary digits and one fp16 delta.
    fn encode_block(digits: &[i8; 128], d: f32) -> [u8; PTQ1_0_BLOCK_BYTES] {
        let mut out = [0u8; PTQ1_0_BLOCK_BYTES];
        for m in 0..16 {
            out[m] = encode_trit5([
                (digits[m] + 1) as i32,
                (digits[16 + m] + 1) as i32,
                (digits[32 + m] + 1) as i32,
                (digits[48 + m] + 1) as i32,
                (digits[64 + m] + 1) as i32,
            ]);
        }
        for m in 0..8 {
            out[16 + m] = encode_trit5([
                (digits[80 + m] + 1) as i32,
                (digits[88 + m] + 1) as i32,
                (digits[96 + m] + 1) as i32,
                (digits[104 + m] + 1) as i32,
                (digits[112 + m] + 1) as i32,
            ]);
        }
        for b in 0..2 {
            out[24 + b] = encode_trit4([
                (digits[120 + b] + 1) as i32,
                (digits[122 + b] + 1) as i32,
                (digits[124 + b] + 1) as i32,
                (digits[126 + b] + 1) as i32,
            ]);
        }
        let h = half::f16::from_f32(d).to_bits();
        out[PTQ1_0_DELTA_OFFSET..PTQ1_0_DELTA_OFFSET + 2].copy_from_slice(&h.to_le_bytes());
        out
    }

    /// The weight order contract: index j -> (source byte, trit).
    fn block_digits(block: &[u8]) -> [i8; PTQ1_0_BLOCK_SIZE] {
        let mut out = [0i8; PTQ1_0_BLOCK_SIZE];
        for n in 0..5 {
            for m in 0..16 {
                out[16 * n + m] = (ptq1_trit(block[m], n) - 1) as i8;
            }
        }
        for n in 0..5 {
            for m in 0..8 {
                out[80 + 8 * n + m] = (ptq1_trit(block[16 + m], n) - 1) as i8;
            }
        }
        for n in 0..4 {
            for b in 0..2 {
                out[120 + 2 * n + b] = (ptq1_trit(block[24 + b], n) - 1) as i8;
            }
        }
        out
    }

    /// xorshift64 for deterministic synthetic data.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn digit(&mut self) -> i8 {
            match self.next() % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            }
        }
        fn i8(&mut self) -> i8 {
            (self.next() & 0xff) as u8 as i8
        }
        fn f16_scale(&mut self) -> f32 {
            // fp16-exact positive scales.
            match self.next() % 4 {
                0 => 0.5,
                1 => 0.25,
                2 => 0.125,
                _ => 1.0 / 32.0,
            }
        }
    }

    /// Synthetic weight matrix `[N][K/128]` PTQ1_0 blocks.
    fn synthetic_weights(rng: &mut Rng, n: usize, k: usize) -> Vec<u8> {
        let nblk = k / PTQ1_0_BLOCK_SIZE;
        let mut out = Vec::with_capacity(n * nblk * PTQ1_0_BLOCK_BYTES);
        for _ in 0..n * nblk {
            let mut digits = [0i8; PTQ1_0_BLOCK_SIZE];
            for d in digits.iter_mut() {
                *d = rng.digit();
            }
            out.extend_from_slice(&encode_block(&digits, rng.f16_scale()));
        }
        out
    }

    /// Synthetic Q8_0 activation matrix `[M][K/32]` blocks.
    fn synthetic_activations(rng: &mut Rng, m: usize, k: usize) -> Vec<u8> {
        let nblk = k / Q8_0_BLOCK_SIZE;
        let mut out = Vec::with_capacity(m * nblk * Q8_0_BLOCK_BYTES);
        for _ in 0..m * nblk {
            let h = half::f16::from_f32(rng.f16_scale()).to_bits();
            out.extend_from_slice(&h.to_le_bytes());
            for _ in 0..Q8_0_BLOCK_SIZE {
                out.push(rng.i8() as u8);
            }
        }
        out
    }

    // ── host mirror of the kernel's integer program ────────────────────────

    /// Four weights at one trit against four activation codes, exact integer.
    fn word_dot(q4: &[u8], n: usize, a4: &[u8]) -> i32 {
        (0..4)
            .map(|i| (ptq1_trit(q4[i], n) - 1) * (a4[i] as i8) as i32)
            .sum()
    }

    /// The 32 dot4 groups of one block, in the kernel's order, as
    /// `(activation block, activation offset, weight byte offset, trit)`.
    /// `qh` groups carry `trit = None` because they interleave two bytes.
    fn group_layout() -> Vec<(usize, usize, usize, Option<usize>)> {
        let mut g = Vec::with_capacity(32);
        for n in 0..5 {
            let kk = n / 2;
            let aoff = 16 * (n % 2);
            for grp in 0..4 {
                g.push((kk, aoff + 4 * grp, 4 * grp, Some(n)));
            }
        }
        for n in 0..5 {
            let j = 80 + 8 * n;
            let kk = j / 32;
            let aoff = j % 32;
            for grp in 0..2 {
                g.push((kk, aoff + 4 * grp, 16 + 4 * grp, Some(n)));
            }
        }
        for b in 0..2 {
            g.push((3, 0, 24 + b, None));
        }
        g
    }

    /// Host mirror of `grim_dot4_ptq1_0_q80_gemv`: same group order, same
    /// integer sums, same `d0 * (d_a * isum)` f32 accumulation per block.
    ///
    /// # Panics
    /// If `k` is not a multiple of 128. The kernel has no error channel and
    /// would silently ignore a ragged tail, so the harness refuses first.
    fn gemv_host(a_q80: &[u8], b: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
        assert_eq!(
            k % PTQ1_0_BLOCK_SIZE,
            0,
            "K must be a multiple of {} (got {k})",
            PTQ1_0_BLOCK_SIZE
        );
        let n_ablk = k / Q8_0_BLOCK_SIZE;
        let n_wblk = k / PTQ1_0_BLOCK_SIZE;
        let layout = group_layout();
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for l in 0..n_wblk {
                    let w = &b[(col * n_wblk + l) * PTQ1_0_BLOCK_BYTES..][..PTQ1_0_BLOCK_BYTES];
                    let d0 = f16_at(w, PTQ1_0_DELTA_OFFSET);
                    let mut kk_acc = [0i32; 4];
                    for &(kk, aoff, woff, trit) in &layout {
                        let qy = &a_q80[(row * n_ablk + l * 4 + kk) * Q8_0_BLOCK_BYTES + 2..]
                            [..Q8_0_BLOCK_SIZE];
                        let isum = match trit {
                            Some(t) => word_dot(&w[woff..woff + 4], t, &qy[aoff..aoff + 4]),
                            None => {
                                // qh byte b: weights 120+2n+b against activations 24+2n+b.
                                let b_idx = woff - 24;
                                (0..4)
                                    .map(|nn| {
                                        (ptq1_trit(w[woff], nn) - 1)
                                            * (qy[24 + 2 * nn + b_idx] as i8) as i32
                                    })
                                    .sum()
                            }
                        };
                        kk_acc[kk] += isum;
                    }
                    for kk in 0..4 {
                        let da = f16_at(a_q80, (row * n_ablk + l * 4 + kk) * Q8_0_BLOCK_BYTES);
                        acc += d0 * (da * kk_acc[kk] as f32);
                    }
                }
                out[row * n + col] = acc;
            }
        }
        out
    }

    /// Oracle from the host dequant: dequantize weights and activation codes,
    /// then the f64 dot.
    fn oracle(a_q80: &[u8], b: &[u8], m: usize, n: usize, k: usize) -> Vec<f64> {
        let n_ablk = k / Q8_0_BLOCK_SIZE;
        let n_wblk = k / PTQ1_0_BLOCK_SIZE;
        let mut out = vec![0.0f64; m * n];
        for row in 0..m {
            let a_row: Vec<f64> = (0..k)
                .map(|j| {
                    let blk = &a_q80[(row * n_ablk + j / 32) * Q8_0_BLOCK_BYTES..];
                    f16_at(blk, 0) as f64 * (blk[2 + j % 32] as i8) as f64
                })
                .collect();
            for col in 0..n {
                let w_bytes =
                    &b[col * n_wblk * PTQ1_0_BLOCK_BYTES..][..n_wblk * PTQ1_0_BLOCK_BYTES];
                let w = grim_quant::dequant_ptq1_0(w_bytes, k).expect("host dequant");
                out[row * n + col] = w
                    .iter()
                    .zip(&a_row)
                    .map(|(w, a)| *w as f64 * a)
                    .sum::<f64>();
            }
        }
        out
    }

    fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (g, w) in got.iter().zip(want) {
            num += (*g as f64 - w).powi(2);
            den += w * w;
        }
        (num / den.max(f64::MIN_POSITIVE)).sqrt()
    }

    /// The host-dequant inference path the decode-rate gate measures against:
    /// dequantize the weights and the Q8_0 activations, then an f32 dot. Same
    /// shapes as the kernel; this is the baseline, not the correctness oracle.
    fn gemv_host_inference(a_q80: &[u8], b: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
        let n_ablk = k / Q8_0_BLOCK_SIZE;
        let n_wblk = k / PTQ1_0_BLOCK_SIZE;
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            let a_row: Vec<f32> = (0..k)
                .map(|j| {
                    let blk = &a_q80[(row * n_ablk + j / 32) * Q8_0_BLOCK_BYTES..];
                    f16_at(blk, 0) * (blk[2 + j % 32] as i8) as f32
                })
                .collect();
            for col in 0..n {
                let w_bytes =
                    &b[col * n_wblk * PTQ1_0_BLOCK_BYTES..][..n_wblk * PTQ1_0_BLOCK_BYTES];
                let w = grim_quant::dequant_ptq1_0(w_bytes, k).expect("host dequant");
                out[row * n + col] = w.iter().zip(&a_row).map(|(w, a)| w * a).sum();
            }
        }
        out
    }

    // ── oracle tests ───────────────────────────────────────────────────────

    /// Geometry must stay in lockstep with grim-quant's format constants.
    #[test]
    fn ptq1_0_geometry_matches_grim_quant() {
        assert_eq!(PTQ1_0_BLOCK_SIZE, grim_quant::BLOCK_SIZE_PTQ1_0);
        assert_eq!(PTQ1_0_BLOCK_BYTES, grim_quant::BLOCK_BYTES_PTQ1_0);
        assert_eq!(PTQ1_0_QS_BYTES, grim_quant::PTQ1_0_QS_BYTES);
        assert_eq!(PTQ1_0_QH_BYTES, grim_quant::PTQ1_0_QH_BYTES);
        assert_eq!(PTQ1_0_DELTA_OFFSET + 2, PTQ1_0_BLOCK_BYTES);
        // 1.75 bits per weight.
        assert_eq!(PTQ1_0_BLOCK_BYTES * 8, PTQ1_0_BLOCK_SIZE * 7 / 4);
    }

    /// The digit extraction used by the kernel equals the host dequant exactly:
    /// `digit * d` for every one of the 128 weights.
    #[test]
    fn ptq1_0_digits_match_host_dequant() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for _ in 0..32 {
            let mut digits = [0i8; PTQ1_0_BLOCK_SIZE];
            for d in digits.iter_mut() {
                *d = rng.digit();
            }
            let d = rng.f16_scale();
            let block = encode_block(&digits, d);
            let deq = grim_quant::dequant_ptq1_0(&block, PTQ1_0_BLOCK_SIZE).expect("dequant");
            let d_stored = f16_at(&block, PTQ1_0_DELTA_OFFSET);
            let mirrored = block_digits(&block);
            assert_eq!(
                mirrored, digits,
                "digit order must match the format contract"
            );
            for (i, v) in deq.iter().enumerate() {
                assert_eq!(
                    *v,
                    mirrored[i] as f32 * d_stored,
                    "weight {i}: host dequant disagrees with the kernel's digit"
                );
            }
        }
    }

    /// Delta-at-the-end guard: a decoder reading `d` from offset 0 (like every
    /// front-scaled 2-bit format) must disagree with the host dequant.
    #[test]
    fn ptq1_0_delta_offset_mutation_fails_the_oracle() {
        // Zero qs/qh decode to trit 0 -> digit -1 for every weight. With the
        // delta at the END all 128 weights are -1.0; a front-read decoder sees
        // d = 0 and returns all zeros.
        let mut block = [0u8; PTQ1_0_BLOCK_BYTES];
        let h = half::f16::from_f32(1.0).to_bits();
        block[PTQ1_0_DELTA_OFFSET..PTQ1_0_DELTA_OFFSET + 2].copy_from_slice(&h.to_le_bytes());
        let deq = grim_quant::dequant_ptq1_0(&block, PTQ1_0_BLOCK_SIZE).expect("dequant");
        assert!(
            deq.iter().all(|v| *v == -1.0),
            "end-read delta must scale every weight"
        );
        let front_d = f16_at(&block, 0); // mutation: read the scale from the front
        assert_eq!(front_d, 0.0);
        assert!(
            deq.iter().any(|v| *v != 0.0),
            "front-read scale must disagree - otherwise this guard is vacuous"
        );
    }

    /// Validate one dot4 group layout against two contracts:
    ///
    /// (a) structural - each 32-activation block must consume every one of its
    ///     32 activation positions exactly once;
    /// (b) numeric - the grouped integer sum must equal the direct per-weight
    ///     sum (`block_digits` order) over several deterministic datasets.
    fn check_group_layout(layout: &[(usize, usize, usize, Option<usize>)]) -> Result<(), String> {
        for kk in 0..4 {
            let mut hits = [0usize; Q8_0_BLOCK_SIZE];
            for &(g_kk, aoff, woff, trit) in layout {
                if g_kk != kk {
                    continue;
                }
                match trit {
                    Some(_) => {
                        for i in 0..4 {
                            hits[aoff + i] += 1;
                        }
                    }
                    None => {
                        let b_idx = woff - 24;
                        for nn in 0..4 {
                            hits[24 + 2 * nn + b_idx] += 1;
                        }
                    }
                }
            }
            if let Some(pos) = (0..Q8_0_BLOCK_SIZE).find(|&i| hits[i] != 1) {
                return Err(format!(
                    "kk={kk}: activation position {pos} hit {} times",
                    hits[pos]
                ));
            }
        }

        for seed in [
            0x0123_4567_89AB_CDEF,
            0x5EED_5EED_5EED_5EED,
            0xA5A5_5A5A_1234_5678,
        ] {
            let mut rng = Rng(seed);
            let a = synthetic_activations(&mut rng, 1, 512);
            let b = synthetic_weights(&mut rng, 1, 512);
            for l in 0..4 {
                let w = &b[l * PTQ1_0_BLOCK_BYTES..][..PTQ1_0_BLOCK_BYTES];
                let digits = block_digits(w);
                for kk in 0..4 {
                    let qy = &a[(l * 4 + kk) * Q8_0_BLOCK_BYTES + 2..][..Q8_0_BLOCK_SIZE];
                    let direct: i32 = (0..32)
                        .map(|i| digits[kk * 32 + i] as i32 * (qy[i] as i8) as i32)
                        .sum();
                    let mut grouped = 0i32;
                    for &(g_kk, aoff, woff, trit) in layout {
                        if g_kk != kk {
                            continue;
                        }
                        grouped += match trit {
                            Some(t) => word_dot(&w[woff..woff + 4], t, &qy[aoff..aoff + 4]),
                            None => {
                                let b_idx = woff - 24;
                                (0..4)
                                    .map(|nn| {
                                        (ptq1_trit(w[woff], nn) - 1)
                                            * (qy[24 + 2 * nn + b_idx] as i8) as i32
                                    })
                                    .sum()
                            }
                        };
                    }
                    if grouped != direct {
                        return Err(format!(
                            "seed {seed:#x} l={l} kk={kk}: grouped {grouped} != direct {direct}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// The kernel's dot4 group order is a permutation of each 32-activation
    /// block: per-group integer sums must equal the direct per-weight sum.
    #[test]
    fn ptq1_0_group_layout_is_a_permutation() {
        check_group_layout(&group_layout()).expect("kernel group order must be a permutation");
    }

    /// Committed mutation proof for the layout gate: a shifted activation
    /// offset (caught structurally) and a wrong trit (caught numerically) must
    /// both be rejected.
    #[test]
    fn ptq1_0_group_layout_mutation_is_caught() {
        let mut shifted = group_layout();
        shifted[0] = (shifted[0].0, shifted[0].1 + 1, shifted[0].2, shifted[0].3);
        assert!(
            check_group_layout(&shifted).is_err(),
            "a shifted activation offset must be caught"
        );

        let mut wrong_trit = group_layout();
        wrong_trit[0] = (wrong_trit[0].0, wrong_trit[0].1, wrong_trit[0].2, Some(4));
        assert!(
            check_group_layout(&wrong_trit).is_err(),
            "a wrong trit must be caught"
        );
    }

    /// K must be a whole number of 128-weight blocks; the harness refuses a
    /// ragged tail instead of letting the kernel ignore it.
    #[test]
    #[should_panic(expected = "multiple of 128")]
    fn ptq1_0_host_mirror_rejects_unaligned_k() {
        let _ = gemv_host(&[], &[], 1, 1, 320);
    }

    /// Full GEMV oracle: the host mirror (kernel program) against
    /// `dequant_ptq1_0` + dequantized activations. Odd N exercises the
    /// 4-column tail; M > 1 exercises the row indexing.
    #[test]
    fn ptq1_0_gemv_matches_host_dequant_oracle() {
        let mut rng = Rng(0xA5A5_5A5A_1234_5678);
        let (m, n, k) = (3usize, 5usize, 512usize);
        let a = synthetic_activations(&mut rng, m, k);
        let b = synthetic_weights(&mut rng, n, k);
        let got = gemv_host(&a, &b, m, n, k);
        let want = oracle(&a, &b, m, n, k);
        let err = rel_l2(&got, &want);
        assert!(
            err < 1e-5,
            "rel-L2 {err} exceeds the f32 scale-rounding bound"
        );
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (*g as f64 - w).abs())
            .fold(0.0f64, f64::max);
        let scale = want.iter().fold(0.0f64, |a, w| a.max(w.abs()));
        assert!(
            max_diff <= 1e-5 * scale,
            "max abs diff {max_diff} vs output scale {scale}"
        );
    }

    /// Mutation proof for the oracle: swapping stage A's mapping
    /// (`j = 16n + m` -> `j = 5n + m`) must fail the dequant-parity test.
    #[test]
    fn ptq1_0_wrong_stage_a_order_fails_oracle() {
        let mut rng = Rng(0xFEED_FACE_CAFE_BEEF);
        let mut digits = [0i8; PTQ1_0_BLOCK_SIZE];
        for d in digits.iter_mut() {
            *d = rng.digit();
        }
        let block = encode_block(&digits, 0.5);
        let deq = grim_quant::dequant_ptq1_0(&block, PTQ1_0_BLOCK_SIZE).expect("dequant");
        // Mutated mapping: same bytes, wrong weight order.
        let mut wrong = [0i8; PTQ1_0_BLOCK_SIZE];
        for n in 0..5 {
            for m in 0..16 {
                wrong[5 * n + m] = (ptq1_trit(block[m], n) - 1) as i8;
            }
        }
        assert_ne!(wrong, block_digits(&block));
        let d = f16_at(&block, PTQ1_0_DELTA_OFFSET);
        assert!(
            deq.iter().zip(wrong).any(|(v, dig)| *v != dig as f32 * d),
            "mutated order must fail the dequant oracle"
        );
    }

    // ── kernel source contract ────────────────────────────────────────────

    const CONTRACT: &[&str] = &[
        "grim_dot4_ptq1_0_q80_gemv",
        "__shared__ signed char s_digit[5][257]",
        "grim_ptq1_sdot4",
        "grim_ptq1_trit",
        "#define GRIM_PTQ1_0_QK    128",
        "#define GRIM_PTQ1_0_BYTES 28",
        "const float d0 = fp16_to_float_device(((const unsigned short*)(w + 26))[0]);",
        "facc[j] += d0 * (da * (float)isum);",
        "__builtin_amdgcn_sudot4(true, a, true, b, c, false)",
    ];

    fn contract_violations(src: &str) -> Vec<&'static str> {
        CONTRACT
            .iter()
            .copied()
            .filter(|needle| !src.contains(needle))
            .collect()
    }

    #[test]
    fn ptq1_0_kernel_source_satisfies_the_contract() {
        assert_eq!(contract_violations(KERNEL_SOURCE), Vec::<&str>::new());
    }

    /// Mutation proof for the source gate: removing any contracted element
    /// must be caught.
    #[test]
    fn ptq1_0_kernel_source_contract_catches_mutations() {
        for needle in CONTRACT {
            let mutated = KERNEL_SOURCE.replace(needle, "");
            assert_ne!(mutated, KERNEL_SOURCE, "contract needle absent: {needle}");
            assert!(
                !contract_violations(&mutated).is_empty(),
                "contract failed to catch removal of {needle}"
            );
        }
    }

    /// The decode must never read a fifth `qh` trit: the format has four.
    #[test]
    fn ptq1_0_qh_uses_four_trits() {
        let qh_section = KERNEL_SOURCE
            .split("for (int b = 0; b < 2; b++)")
            .nth(1)
            .expect("qh dot group present");
        assert!(qh_section.contains("grim_ptq1_digit(s_digit, 3, qh[b])"));
        assert!(!qh_section.contains("grim_ptq1_digit(s_digit, 4, qh[b])"));
    }

    // ── GPU parity (deferred to the serialized matrix) ─────────────────────
    //
    // Runs only with the GPU test tier enabled; without a device it prints why
    // it skipped, so the matrix cannot read a skip as a pass. The matrix
    // command is recorded in the lane report.

    /// Device buffers for one synthetic GEMV case, kept alive so the
    /// decode-rate gate can relaunch without re-uploading.
    struct GpuCase {
        m: usize,
        n: usize,
        k: usize,
        a: Vec<u8>,
        b: Vec<u8>,
        a_buf: Box<dyn grim_tensor::BackendStorage>,
        b_buf: Box<dyn grim_tensor::BackendStorage>,
        c_buf: Box<dyn grim_tensor::BackendStorage>,
    }

    impl GpuCase {
        fn new(dev: &crate::RocmDevice, m: usize, n: usize, k: usize, seed: u64) -> Self {
            use grim_tensor::dtype::{ArithType, DType, Storage as DtypeStorage};
            use grim_tensor::{CoreTensorOps, MemoryOps, Shape};

            let mut rng = Rng(seed);
            let a = synthetic_activations(&mut rng, m, k);
            let b = synthetic_weights(&mut rng, n, k);
            let u8_dtype = DType {
                arith: ArithType::U8,
                storage: DtypeStorage::Native,
            };
            let f32_dtype = DType {
                arith: ArithType::F32,
                storage: DtypeStorage::Native,
            };
            let a_buf = dev
                .from_cpu_bytes(&a, &Shape::new(vec![a.len()]), u8_dtype.clone())
                .expect("upload activations");
            let b_buf = dev
                .from_cpu_bytes(&b, &Shape::new(vec![b.len()]), u8_dtype)
                .expect("upload weights");
            let c_buf = dev
                .from_cpu(&vec![0.0f32; m * n], &Shape::new(vec![m, n]), f32_dtype)
                .expect("alloc output");
            Self {
                m,
                n,
                k,
                a,
                b,
                a_buf,
                b_buf,
                c_buf,
            }
        }

        fn launch(&self, dev: &crate::RocmDevice) {
            let mut a_ptr = self.a_buf.device_ptr().expect("a ptr");
            let mut b_ptr = self.b_buf.device_ptr().expect("b ptr");
            let mut c_ptr = self.c_buf.device_ptr().expect("c ptr");
            let mut m = self.m as i32;
            let mut n = self.n as i32;
            let mut k = self.k as i32;
            dev.launch_compute_kernel(
                "grim_dot4_ptq1_0_q80_gemv",
                crate::HipDim3::new((self.n as u32).div_ceil(4), self.m as u32, 1),
                crate::HipDim3::new(32, 1, 1),
                &mut [
                    crate::arg(&mut a_ptr),
                    crate::arg(&mut b_ptr),
                    crate::arg(&mut c_ptr),
                    crate::arg(&mut m),
                    crate::arg(&mut n),
                    crate::arg(&mut k),
                ],
            )
            .expect("launch PTQ1_0 GEMV");
        }
    }

    #[test]
    fn ptq1_0_gemv_gpu_matches_host_oracle() {
        use crate::device::util::{gpu_test_enabled, require_gpu_device};

        if !gpu_test_enabled() {
            eprintln!("GRIM_GPU_TEST=1 not set; skipping ptq1_0_gemv_gpu_matches_host_oracle");
            return;
        }
        let Some(dev) = require_gpu_device() else {
            eprintln!("no ROCm device available; skipping ptq1_0_gemv_gpu_matches_host_oracle");
            return;
        };
        let _lock = crate::device::util::take_gpu_test_lock_logged();

        // M=1 decode, an M>1 batch, and an N tail (N % 4 != 0 -> `active` < 4).
        for (m, n, k, seed) in [
            (1usize, 512usize, 4096usize, 0x1357_9BDF_2468_ACE0u64),
            (3, 7, 512, 0x0BAD_C0DE_1234_5678),
            (2, 33, 640, 0xFACE_B00C_DEAD_BEEF),
        ] {
            let case = GpuCase::new(&dev, m, n, k, seed);
            case.launch(&dev);
            dev.synchronize();
            let got = case.c_buf.to_cpu_vec_f32().expect("readback");
            let want = oracle(&case.a, &case.b, m, n, k);
            let err = rel_l2(&got, &want);
            assert!(
                err < 1e-5,
                "shape ({m},{n},{k}): GPU rel-L2 {err} vs host dequant oracle"
            );
        }

        // Decode-rate gate on the M=1 shape: the kernel must beat the
        // host-dequant inference path (dequant weights + activations, f32
        // dot) - the f64 oracle above is for correctness only. Warm the JIT
        // first so compilation is not part of the timing.
        let case = GpuCase::new(&dev, 1, 512, 4096, 0x1357_9BDF_2468_ACE0);
        case.launch(&dev);
        dev.synchronize();
        let time = |f: &mut dyn FnMut()| {
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                f();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            best
        };
        let mut gpu = || {
            case.launch(&dev);
            dev.synchronize();
        };
        let gpu_s = time(&mut gpu);
        let mut host = || {
            std::hint::black_box(gemv_host_inference(
                &case.a, &case.b, case.m, case.n, case.k,
            ));
        };
        let host_s = time(&mut host);
        eprintln!(
            "[ptq1_0] M=1 N={} K={}: gpu {:.3} ms vs host-dequant {:.3} ms ({:.1}x)",
            case.n,
            case.k,
            gpu_s * 1e3,
            host_s * 1e3,
            host_s / gpu_s
        );
        assert!(
            gpu_s <= host_s,
            "decode gate: GPU {gpu_s:.6}s must not lose to the host-dequant path {host_s:.6}s"
        );
    }
}
