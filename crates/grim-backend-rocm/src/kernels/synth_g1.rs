//! Synthesis G1/G2/G3 kernels (bakeoff 2026-12-08, gfx1200-measured):
//! - `grim_synth_g1_q4k_gemv` / `grim_synth_g1_iq4xs_gemv`: f32-act GEMV,
//!   8 output rows per block share each dequantized weight element across an
//!   M-tile of 4 activation rows (no LDS weight staging; single LDS meet at
//!   the end). Measured +8-14% (Q4K) / 2.3x (IQ4XS) vs 1-row-block tiling at
//!   M=1..8 on gfx1200 with >32MB (above-L3) weights; collapses at M=64 like
//!   every GEMV shape (MMQ/WMMA territory) — dispatch stays env-gated.
//! - `grim_synth_g2_q4k_gemv_dpp`: same math, DPP xor butterfly final reduce
//!   (radiance `r4d_xor_lane` form) instead of shuffle-down chain.
//! - `grim_synth_g3_expert_dedup`: grouped expert mega — runs of tokens
//!   sharing one expert stream that expert's weights once (tandem pattern).
//!
//! Contract (f32 activations, unlike the q8_1 dot4 family): A is [M,K] f32,
//! B packed blocks, C [M,N] f32, row-major. M padded by caller to a multiple
//! of 4 with zero rows.
//!
//! Reuses `dequant_q4k_element` / `fp16_to_float_device` from
//! shared_device_fns (assembled first) and `dequant_iq4xs` from iq_gemm —
//! hence appended at the END of `compute_kernel_source()`.
#![allow(non_camel_case_types)]

pub const SYNTH_G1_KERNEL_SOURCE: &str = r#"
// DPP xor-lane (radiance r4d_xor_lane_u32 form): lane partner read as a VALU
// DPP modifier instead of an LDS ds_bpermute round trip. Five plain functions
// (no templates: the aggregate TU is extern "C" and N values are fixed).
__device__ __forceinline__ float grim_synth_xor1(float v) {
    return __uint_as_float((uint32_t)__builtin_amdgcn_update_dpp(
        0, (int)__float_as_uint(v), 0x160 | 1, 0xf, 0xf, true));
}
__device__ __forceinline__ float grim_synth_xor2(float v) {
    return __uint_as_float((uint32_t)__builtin_amdgcn_update_dpp(
        0, (int)__float_as_uint(v), 0x160 | 2, 0xf, 0xf, true));
}
__device__ __forceinline__ float grim_synth_xor4(float v) {
    return __uint_as_float((uint32_t)__builtin_amdgcn_update_dpp(
        0, (int)__float_as_uint(v), 0x160 | 4, 0xf, 0xf, true));
}
__device__ __forceinline__ float grim_synth_xor8(float v) {
    return __uint_as_float((uint32_t)__builtin_amdgcn_update_dpp(
        0, (int)__float_as_uint(v), 0x160 | 8, 0xf, 0xf, true));
}
__device__ __forceinline__ float grim_synth_xor16(float v) {
    return __uint_as_float((uint32_t)__builtin_amdgcn_permlanex16(
        (int)__float_as_uint(v), (int)__float_as_uint(v), 0x76543210u, 0xFEDCBA98u,
        false, false));
}

extern "C" {

__device__ __forceinline__ void grim_synth_dpp_reduce4(float (&acc)[4]) {
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += grim_synth_xor1(acc[j]);
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += grim_synth_xor2(acc[j]);
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += grim_synth_xor4(acc[j]);
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += grim_synth_xor8(acc[j]);
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += grim_synth_xor16(acc[j]);
}

// ---- G1 Q4_K: 8 rows/block, M-tile 4 ----
// W layout: [N][K/256][144B], A: [M][K] f32 (M multiple of 4), O: [M][N] f32.
__global__ void __launch_bounds__(256) grim_synth_g1_q4k_gemv(
    const unsigned char* __restrict__ W,
    const float* __restrict__ A,
    float* __restrict__ O,
    int N, int K, int M)
{
    const int r0 = blockIdx.x * 8;
    const int tid = threadIdx.x;
    const int nblk = K / 256;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ float reds[8 * 4 * 8];
    for (int m0 = 0; m0 < M; m0 += 4) {
        float acc[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int r = 0; r < 8; r++) acc[j][r] = 0.0f;
        for (int b = 0; b < nblk; b++) {
            const float* base = A + (size_t)m0 * K + b * 256 + tid;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float w = dequant_q4k_element(
                    W + ((size_t)(r0 + r) * nblk + b) * 144, tid);
                acc[0][r] += w * base[0];
                acc[1][r] += w * base[K];
                acc[2][r] += w * base[2 * K];
                acc[3][r] += w * base[3 * K];
            }
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int r = 0; r < 8; r++) acc[j][r] += __shfl_down(acc[j][r], s);
        if (lane == 0)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int r = 0; r < 8; r++) reds[(wave * 4 + j) * 8 + r] = acc[j][r];
        __builtin_amdgcn_s_barrier();
        if (tid < 8) {
            const int r = tid;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float v = 0.0f;
                for (int wv = 0; wv < 8; wv++) v += reds[(wv * 4 + j) * 8 + r];
                O[(size_t)(m0 + j) * N + r0 + r] = v;
            }
        }
        __builtin_amdgcn_s_barrier();
    }
}

// ---- G1 IQ4_XS: 8 rows/block, M-tile 4 (136B/256w codebook) ----
// W layout: [N][K/256][136B]; dequant_iq4xs from iq_gemm TU (assembled above).
__global__ void __launch_bounds__(256) grim_synth_g1_iq4xs_gemv(
    const unsigned char* __restrict__ W,
    const float* __restrict__ A,
    float* __restrict__ O,
    int N, int K, int M)
{
    const int r0 = blockIdx.x * 8;
    const int tid = threadIdx.x;
    const int nblk = K / 256;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ float reds[8 * 4 * 8];
    for (int m0 = 0; m0 < M; m0 += 4) {
        float acc[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int r = 0; r < 8; r++) acc[j][r] = 0.0f;
        for (int b = 0; b < nblk; b++) {
            const float* base = A + (size_t)m0 * K + b * 256 + tid;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float w = dequant_iq4xs(
                    W + ((size_t)(r0 + r) * nblk + b) * 136, tid);
                acc[0][r] += w * base[0];
                acc[1][r] += w * base[K];
                acc[2][r] += w * base[2 * K];
                acc[3][r] += w * base[3 * K];
            }
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int r = 0; r < 8; r++) acc[j][r] += __shfl_down(acc[j][r], s);
        if (lane == 0)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int r = 0; r < 8; r++) reds[(wave * 4 + j) * 8 + r] = acc[j][r];
        __builtin_amdgcn_s_barrier();
        if (tid < 8) {
            const int r = tid;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float v = 0.0f;
                for (int wv = 0; wv < 8; wv++) v += reds[(wv * 4 + j) * 8 + r];
                O[(size_t)(m0 + j) * N + r0 + r] = v;
            }
        }
        __builtin_amdgcn_s_barrier();
    }
}

// ---- G2 Q4_K with DPP final reduce (1 row/block) ----
// Same math as G1's per-row dot; only the wave reduction differs. Kept as the
// latency-chain variant (radiance measure: neutral BW, helps dependent chains).
__global__ void __launch_bounds__(256) grim_synth_g2_q4k_gemv_dpp(
    const unsigned char* __restrict__ W,
    const float* __restrict__ A,
    float* __restrict__ O,
    int N, int K, int M)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblk = K / 256;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ float reds[8 * 4];
    for (int m0 = 0; m0 < M; m0 += 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nblk; b++) {
            float w = dequant_q4k_element(
                W + ((size_t)row * nblk + b) * 144, tid);
            const float* base = A + (size_t)m0 * K + b * 256 + tid;
            acc[0] += w * base[0];
            acc[1] += w * base[K];
            acc[2] += w * base[2 * K];
            acc[3] += w * base[3 * K];
        }
        grim_synth_dpp_reduce4(acc);
        if (lane == 0)
            #pragma unroll
            for (int j = 0; j < 4; j++) reds[wave * 4 + j] = acc[j];
        __builtin_amdgcn_s_barrier();
        if (wave == 0) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float v = (lane < 8) ? reds[lane * 4 + j] : 0.0f;
                for (int s = 4; s > 0; s >>= 1) v += __shfl_down(v, s);
                if (lane == 0) O[(size_t)(m0 + j) * N + row] = v;
            }
        }
        __builtin_amdgcn_s_barrier();
    }
}

// ---- G3 expert-dedup mega (tandem pattern) ----
// One block per run (tokens sharing one expert). Gate/up weights dequantized
// once and applied to every token in the run (tok loop inside elem loop);
// silu(g)*u staged in LDS [8][I] (I<=2048); down likewise. Weight banks:
// Wg/Wu [E][I][H/256][144B], Wd [E][H][I/256][144B], expert e via ptr tables
// run_exp. run_toks/run_w are [total_tokens] in run order; run_off [nruns+1].
__global__ void __launch_bounds__(256) grim_synth_g3_expert_dedup(
    const unsigned char* __restrict__ Wg,
    const unsigned char* __restrict__ Wu,
    const unsigned char* __restrict__ Wd,
    const float* __restrict__ A,
    const unsigned int* __restrict__ run_toks,
    const unsigned int* __restrict__ run_off,
    const unsigned int* __restrict__ run_exp,
    const float* __restrict__ run_w,
    float* __restrict__ Out,
    int H, int I, int E)
{
    (void)E;
    const int run = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned int e = run_exp[run];
    const unsigned int off = run_off[run];
    const unsigned int nt = run_off[run + 1] - off;
    __shared__ float act[8 * 2048];
    const int nblkH = H / 256;
    for (int j = tid; j < I; j += 256) {
        const unsigned char* bg = Wg + (((size_t)e * I + j) * nblkH) * 144;
        const unsigned char* bu = Wu + (((size_t)e * I + j) * nblkH) * 144;
        float g[8] = {0,0,0,0,0,0,0,0};
        float u[8] = {0,0,0,0,0,0,0,0};
        for (int b = 0; b < nblkH; b++) {
            for (int ee = 0; ee < 256; ee++) {
                float wg = dequant_q4k_element(bg + b * 144, ee);
                float wu = dequant_q4k_element(bu + b * 144, ee);
                for (unsigned t = 0; t < nt; t++) {
                    float a = A[(size_t)run_toks[off + t] * H + b * 256 + ee];
                    g[t] += wg * a;
                    u[t] += wu * a;
                }
            }
        }
        for (unsigned t = 0; t < nt; t++)
            act[t * I + j] = (g[t] / (1.0f + expf(-g[t]))) * u[t];
    }
    __builtin_amdgcn_s_barrier();
    const int nblkI = I / 256;
    for (int j = tid; j < H; j += 256) {
        const unsigned char* bd = Wd + (((size_t)e * H + j) * nblkI) * 144;
        float a8[8] = {0,0,0,0,0,0,0,0};
        for (int b = 0; b < nblkI; b++) {
            for (int ee = 0; ee < 256; ee++) {
                float wd = dequant_q4k_element(bd + b * 144, ee);
                for (unsigned t = 0; t < nt; t++)
                    a8[t] += wd * act[t * I + b * 256 + ee];
            }
        }
        for (unsigned t = 0; t < nt; t++)
            Out[(size_t)run_toks[off + t] * H + j] += run_w[off + t] * a8[t];
    }
}

} // extern "C"
"#;

/// CPU grouping for the dedup mega: stable-sort (token, expert) slots by
/// expert and coalesce consecutive same-expert slots into runs (tandem
/// dedup pattern). Returns (run_toks, run_off, run_exp) in run order.
/// Deterministic (stable, no atomics) to match the graph-capture contract.
pub fn group_runs_by_expert(tokens: &[u32], experts: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    debug_assert_eq!(tokens.len(), experts.len());
    let mut idx: Vec<usize> = (0..tokens.len()).collect();
    idx.sort_by_key(|&i| experts[i]); // stable sort keeps slot order within expert
    let mut run_toks = Vec::with_capacity(tokens.len());
    let mut run_off = vec![0u32];
    let mut run_exp = Vec::new();
    let mut prev: Option<u32> = None;
    for (pos, &i) in idx.iter().enumerate() {
        let e = experts[i];
        if prev != Some(e) {
            if pos > 0 {
                run_off.push(pos as u32);
            }
            run_exp.push(e);
            prev = Some(e);
        }
        run_toks.push(tokens[i]);
    }
    run_off.push(run_toks.len() as u32);
    (run_toks, run_off, run_exp)
}

#[cfg(test)]
mod tests {
    use super::{group_runs_by_expert, SYNTH_G1_KERNEL_SOURCE};

    #[test]
    fn group_runs_coalesces_same_expert() {
        let toks = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let exps = vec![0, 0, 1, 2, 2, 3, 4, 4];
        let (rt, ro, re) = group_runs_by_expert(&toks, &exps);
        assert_eq!(re, vec![0, 1, 2, 3, 4]);
        assert_eq!(ro, vec![0, 2, 3, 5, 6, 8]);
        assert_eq!(rt, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn group_runs_stable_order_within_expert() {
        let toks = vec![10, 20, 30, 40];
        let exps = vec![2, 0, 2, 0];
        let (rt, ro, re) = group_runs_by_expert(&toks, &exps);
        assert_eq!(re, vec![0, 2]);
        assert_eq!(ro, vec![0, 2, 4]);
        // Stable: expert 0 slots in original order (20,40), then expert 2 (10,30).
        assert_eq!(rt, vec![20, 40, 10, 30]);
    }

    #[test]
    fn source_contains_synth_kernels() {
        assert!(SYNTH_G1_KERNEL_SOURCE.contains("grim_synth_g1_q4k_gemv"));
        assert!(SYNTH_G1_KERNEL_SOURCE.contains("grim_synth_g1_iq4xs_gemv"));
        assert!(SYNTH_G1_KERNEL_SOURCE.contains("grim_synth_g2_q4k_gemv_dpp"));
        assert!(SYNTH_G1_KERNEL_SOURCE.contains("grim_synth_g3_expert_dedup"));
        assert!(SYNTH_G1_KERNEL_SOURCE.contains("grim_synth_xor16"));
    }
}
