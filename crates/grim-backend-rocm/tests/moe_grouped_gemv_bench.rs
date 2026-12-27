//! Bandwidth microbench for the grouped MoE decode GEMV kernels
//! (`grim_dot4_{iq4nl,q3k}_q81_moe_grouped` through the production launcher
//! `inkling2_dot4_quant_q81_moe_grouped`).
//!
//! One launch serves one token: every (column tile, top-k slot) block reads its
//! expert's whole column block, so the weight bytes moved are
//! `k_top * expert_bytes`. The 64-expert pool blows past the 64 MiB Infinity
//! Cache (cold = HBM read; the corpus stream rate on gfx1201 is 580-624 GB/s)
//! and the 8-expert pool is the L2-resident control.
//!
//! Measured on gfx1201 (medians of 3, spread printed): both kernels land at
//! ~220-380 GB/s, far under the stream rate, and L2 residency only partially
//! helps (IQ4NL up to ~650 GB/s, Q3_K barely moves) - they are latency/issue
//! bound, not bandwidth bound. A shared box moves these numbers by up to 2x, so
//! treat them as bounds and use the paired e2e A/B for any decision.
//!
//! RUN: GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm \
//!      --release --test moe_grouped_gemv_bench -- --nocapture --test-threads=1

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};
use std::ffi::CString;
use std::os::raw::c_void;
use std::time::Instant;

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn upload_u8(dev: &RocmDevice, bytes: &[u8]) -> Box<dyn grim_tensor::BackendStorage> {
    MemoryOps::from_cpu_bytes(
        dev,
        bytes,
        &Shape::new(vec![bytes.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("upload u8")
}

fn upload_u32(dev: &RocmDevice, v: &[u32]) -> Box<dyn grim_tensor::BackendStorage> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    MemoryOps::from_cpu_bytes(
        dev,
        &bytes,
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("upload u32")
}

fn upload_f32(dev: &RocmDevice, v: &[f32]) -> Box<dyn grim_tensor::BackendStorage> {
    MemoryOps::from_cpu_bytes(
        dev,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("upload f32")
}

fn gpu_zeros(dev: &RocmDevice, len: usize) -> Box<dyn grim_tensor::BackendStorage> {
    upload_u8(dev, &vec![0u8; len * 4])
}

/// One timed config: kernel, shape, expert pool.
#[allow(clippy::too_many_arguments)]
fn bench_config(
    dev: &RocmDevice,
    label: &str,
    kernel: &str,
    n: usize,
    k: usize,
    k_top: usize,
    pool: usize,
    ipe: bool,
    reps: usize,
    dup_group: usize,
) -> TestResult {
    let mut rng = Lcg(0x51D_0000 ^ (n as u64) ^ ((k as u64) << 20) ^ pool as u64);
    let w: Vec<f32> = (0..n * k).map(|_| rng.f32()).collect();
    let one_expert = match kernel {
        "grim_dot4_iq4nl_q81_moe_grouped" => grim_quant::quant_iq4nl(&w).expect("quant_iq4nl"),
        "grim_dot4_q3k_q81_moe_grouped" => grim_quant::quant_q3k(&w).expect("quant_q3k"),
        other => panic!("no synthetic quant for {other}"),
    };
    let expert_bytes = one_expert.len();
    let mut bank = Vec::with_capacity(expert_bytes * pool);
    for _ in 0..pool {
        bank.extend_from_slice(&one_expert);
    }
    let b_st = upload_u8(dev, &bank);
    drop(bank);

    // Q8_1 activation: k_top rows when input_per_expert, else one row.
    let rows = if ipe { k_top } else { 1 };
    let a_f32: Vec<f32> = (0..rows * k).map(|_| rng.f32()).collect();
    let a_f32_st = upload_f32(dev, &a_f32);
    let a_q81_st = upload_u8(dev, &vec![0u8; rows * (k / 32) * 36]);
    dev.launch_quantize_q8_1(
        as_rocm(&*a_f32_st).map_err(|e| format!("a_f32 rocm: {e}"))?,
        as_rocm(&*a_q81_st).map_err(|e| format!("a_q81 rocm: {e}"))?,
        rows,
        k,
    )
    .map_err(|e| format!("quantize: {e}"))?;

    let map: Vec<u32> = (0..pool as u32).collect();
    let map_st = upload_u32(dev, &map);
    let wts = upload_f32(dev, &vec![1.0f32; k_top]);
    let out_st = gpu_zeros(dev, k_top * n);

    // Rotate the slot set per launch so the pool cannot stay L2-resident.
    // dup_group == 0: every slot a distinct expert (top-k reality).
    // dup_group == g: slots come in runs of g identical experts.
    let ids: Vec<Vec<u32>> = (0..reps)
        .map(|r| {
            (0..k_top)
                .map(|s| {
                    let idx = r * k_top + s;
                    if dup_group == 0 {
                        (idx % pool) as u32
                    } else {
                        ((idx / dup_group) % pool) as u32
                    }
                })
                .collect()
        })
        .collect();
    let ids_st: Vec<_> = ids.iter().map(|v| upload_u32(dev, v)).collect();

    let launch = |ids: &dyn grim_tensor::BackendStorage| -> TestResult {
        dev.inkling2_dot4_quant_q81_moe_grouped(
            kernel,
            a_q81_st.as_ref(),
            b_st.as_ref(),
            ids,
            wts.as_ref(),
            map_st.as_ref(),
            out_st.as_ref(),
            k_top,
            n,
            k,
            ipe,
            false,
            1.0,
        )?;
        Ok(())
    };

    // Warmup (JIT resolve + cache state), then time reps launches.
    for ids in ids_st.iter().take(2) {
        launch(ids.as_ref())?;
    }
    // Three timed repeats per config: the same kernel varies ~15% run to run
    // on a shared box, so a single sample cannot resolve a small win.
    let mut samples: Vec<f64> = Vec::with_capacity(3);
    for _ in 0..3 {
        dev.synchronize();
        let t0 = Instant::now();
        for ids in &ids_st {
            launch(ids.as_ref())?;
        }
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_us = samples[1];
    // med_us is per launch: bytes moved per launch over that time.
    let moved = (k_top * expert_bytes) as f64;
    let gbs = moved / (med_us * 1e-6) / 1e9;
    println!(
        "[moe-grouped] {label:<22} kernel={kernel:<38} n={n} k={k} k_top={k_top} pool={pool} \
         ipe={} reps={reps} med={med_us:.1} us/launch {gbs:.1} GB/s runs=[{:.1},{:.1},{:.1}]",
        ipe as u8, samples[0], samples[1], samples[2]
    );
    Ok(())
}

#[test]
fn moe_grouped_gemv_bandwidth() -> TestResult {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return Ok(());
    };
    println!("[moe-grouped] HBM read reference for gfx1201 in the corpus: 580-624 GB/s");
    // Production Inkling shapes (w13 IQ4NL / w2 Q3_K candidates).
    bench_config(
        &dev,
        "iq4nl-w2shape",
        "grim_dot4_iq4nl_q81_moe_grouped",
        2304,
        1152,
        8,
        64,
        true,
        32,
        0,
    )?;
    bench_config(
        &dev,
        "q3k-w13shape",
        "grim_dot4_q3k_q81_moe_grouped",
        2304,
        2304,
        8,
        64,
        false,
        32,
        0,
    )?;
    // Q3_K 8-column tile vs its 4-column baseline.
    // I2/I3 run-scheduled kernel: neutral at top-k (df=1), pays with duplicates.
    Ok(())
}

// ── Lane I variant arms: bitwise gates ──────────────────────────────────────
//
// The 2026-12-19 Lane I run declined the col8 tile, expert-run and
// Q3_K-restructured grouped-MoE variants. The variant kernels were never
// committed, so only their numbers survived. The col8 (IQ4NL, Q3_K) and run
// (IQ4NL) arms below are reconstructions from the surviving run log (same
// entries, same wave tiling, same scheduling), compiled from test-local HIP
// source and gated bitwise against the production kernel. The
// Q3_K-restructured arm is NOT reproducible: its source is unrecoverable
// (git dangling objects, branches/worktrees and the built binaries were all
// searched), so only its logged numbers survive in
// docs/benchmarks/ab-moe-placement-2026-12-19.md.

/// Device helpers the production grouped kernels use, copied verbatim so the
/// test-local arms compile standalone (the aggregate source is not re-JITed).
const VARIANT_PRELUDE: &str = r#"
#define GRIM_Q8_1_BLOCK_SIZE 32
#define GRIM_Q8_1_BYTES      36
#define GRIM_Q4K_SUPERBLOCK_SIZE 256

typedef struct { unsigned x, y, z, w; } __attribute__((aligned(2))) grim_u128_a2;

__device__ __forceinline__ float fp16_to_float_device(unsigned short h) {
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

__device__ __forceinline__ int grim_sdot4(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ __forceinline__ int grim_kv4_iq4xs_valu_fast(unsigned int q4) {
    const unsigned idx = q4 & 0x07070707u;
    const unsigned lo  = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, idx);
    const unsigned hi  = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, idx);
    const unsigned msk = ((q4 & 0x08080808u) >> 3) * 0xFFu;
    return (int)((lo & ~msk) | (hi & msk));
}
"#;

/// IQ4NL grouped GEMV with an 8-column wave tile (the declined col8 arm).
const IQ4NL_COL8_ARM: &str = r#"
extern "C" __global__ void __launch_bounds__(128) moe_arm_iq4nl_col8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 8;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int n_blocks = K / 32;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 8 <= N) ? 8 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8];
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[8];
        grim_u128_a2 qv[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}
"#;

/// Q3_K grouped GEMV with an 8-column wave tile (the declined col8 arm).
const Q3K_COL8_ARM: &str = r#"
extern "C" __global__ void __launch_bounds__(128) moe_arm_q3k_col8(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 8;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    const int slot = expert_map[e];
    if (slot < 0) return;

    const int sub   = lane & 7;
    const int s_id  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const unsigned char* a_row = A_q81 + (input_per_expert ? (long long)k_idx * a_row_stride : 0LL);
    const int active_cols = (col_base + 8 <= N) ? 8 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + s_id;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        unsigned short d_v[8], sc_lo_v[8], sc_hi_v[8];
        grim_u128_a2 q_own_v[8], h_own_v[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                h_own_v[j] = *(const grim_u128_a2*)(b_sb + odd * 16);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 32 + half * 32 + odd * 16);
            } else {
                d_v[j] = 0u; sc_lo_v[j] = 0u; sc_hi_v[j] = 0u;
                h_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            const grim_u128_a2 q_own = q_own_v[j];
            const grim_u128_a2 h_own = h_own_v[j];
            grim_u128_a2 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const unsigned qw[8] = {
                odd ? q_part.x : q_own.x, odd ? q_part.y : q_own.y,
                odd ? q_part.z : q_own.z, odd ? q_part.w : q_own.w,
                odd ? q_own.x : q_part.x, odd ? q_own.y : q_part.y,
                odd ? q_own.z : q_part.z, odd ? q_own.w : q_part.w
            };
            const unsigned hw[8] = {
                odd ? h_part.x : h_own.x, odd ? h_part.y : h_own.y,
                odd ? h_part.z : h_own.z, odd ? h_part.w : h_own.w,
                odd ? h_own.x : h_part.x, odd ? h_own.y : h_part.y,
                odd ? h_own.z : h_part.z, odd ? h_own.w : h_part.w
            };

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        if (scatter_add) {
            const float w = expert_weights[k_idx] * s2;
            for (int j = 0; j < active_cols; j++)
                atomicAdd(&C[col_base + j], facc[j] * w);
        } else {
            for (int j = 0; j < active_cols; j++)
                C[(long long)k_idx * N + col_base + j] = facc[j];
        }
    }
}
"#;

/// IQ4NL grouped GEMV scheduled per run of equal experts (the declined
/// expert-run arm): the first slot of a run loads the weight block once for
/// every slot in the run.
const IQ4NL_RUN_ARM: &str = r#"
extern "C" __global__ void __launch_bounds__(128) moe_arm_iq4nl_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_bank,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ expert_map,
    float* __restrict__ C,
    int k_top, int N, int K,
    int input_per_expert, int scatter_add, float s2)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = (blockIdx.x * 4 + wave) * 4;
    const int k_idx = blockIdx.y;
    if (k_idx >= k_top || col_base >= N) return;

    const unsigned int e = expert_ids[k_idx];
    if (k_idx > 0 && expert_ids[k_idx - 1] == e) return;
    int run = 1;
    while (k_idx + run < k_top && expert_ids[k_idx + run] == e) run++;
    if (run > 8) run = 8;

    const int slot = expert_map[e];
    if (slot < 0) return;

    const int n_blocks = K / 32;
    const long long a_row_stride = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const long long expert_stride = (long long)N * col_stride;
    const unsigned char* b0 = B_bank + (long long)slot * expert_stride + (long long)col_base * col_stride;

    float facc[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++)
        #pragma unroll
        for (int j = 0; j < 4; j++) facc[r][j] = 0.0f;

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_w[4];
        grim_u128_a2 qv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        for (int r = 0; r < run; r++) {
            const unsigned char* a_row =
                A_q81 + (input_per_expert ? (long long)(k_idx + r) * a_row_stride : 0LL);
            float d_a = 0.0f;
            int a4[8];
            if (blk_valid) {
                const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
                d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                __builtin_memcpy(a4, a_blk + 4, 32);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= active_cols) break;
                if (blk_valid) {
                    const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
                    int pos = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; w++) {
                        pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                        pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
                    }
                    facc[r][j] += d_w[j] * d_a * (float)pos;
                }
            }
        }
    }

    for (int r = 0; r < run; r++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                facc[r][j] += __shfl_xor(facc[r][j], off);
        }
        if (lane == 0) {
            if (scatter_add) {
                const float w = expert_weights[k_idx + r] * s2;
                for (int j = 0; j < active_cols; j++)
                    atomicAdd(&C[col_base + j], facc[r][j] * w);
            } else {
                for (int j = 0; j < active_cols; j++)
                    C[(long long)(k_idx + r) * N + col_base + j] = facc[r][j];
            }
        }
    }
}
"#;

fn argp<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

/// A test-local JIT arm loaded from source that is not in the production
/// aggregate.
struct JitArm {
    module: grim_hip_sys::hipModule_t,
    func: grim_hip_sys::hipFunction_t,
}

impl Drop for JitArm {
    fn drop(&mut self) {
        unsafe {
            let _ = grim_hip_sys::hipModuleUnload(self.module);
        }
    }
}

fn load_arm(dev: &RocmDevice, src: &str, entry: &str) -> TestResult<JitArm> {
    let (hsaco, _lowered) = dev.jit_compile_or_cache(src, entry, None)?;
    let c_path = CString::new(hsaco.to_string_lossy().as_ref())?;
    let mut module: grim_hip_sys::hipModule_t = std::ptr::null_mut();
    let st = unsafe { grim_hip_sys::hipModuleLoad(&mut module, c_path.as_ptr()) };
    if st != 0 {
        return Err(format!("hipModuleLoad({}): {st}", hsaco.display()).into());
    }
    let c_entry = CString::new(entry)?;
    let mut func: grim_hip_sys::hipFunction_t = std::ptr::null_mut();
    let st = unsafe { grim_hip_sys::hipModuleGetFunction(&mut func, module, c_entry.as_ptr()) };
    if st != 0 {
        return Err(format!("hipModuleGetFunction({entry}): {st}").into());
    }
    Ok(JitArm { module, func })
}

fn launch_arm(arm: &JitArm, grid: (u32, u32), block: u32, args: &mut [*mut c_void]) -> TestResult {
    let st = unsafe {
        grim_hip_sys::hipModuleLaunchKernel(
            arm.func,
            grid.0,
            grid.1,
            1,
            block,
            1,
            1,
            0,
            std::ptr::null_mut(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if st != 0 {
        return Err(format!("hipModuleLaunchKernel: {st}").into());
    }
    let st = unsafe { grim_hip_sys::hipDeviceSynchronize() };
    if st != 0 {
        return Err(format!("hipDeviceSynchronize: {st}").into());
    }
    Ok(())
}

fn time_launch(mut f: impl FnMut() -> TestResult, reps: usize) -> TestResult<f64> {
    for _ in 0..3 {
        f()?;
    }
    let t0 = Instant::now();
    for _ in 0..reps {
        f()?;
    }
    Ok(t0.elapsed().as_secs_f64() * 1e6 / reps as f64)
}

/// Launch the production kernel and one test-local arm on identical inputs and
/// require the outputs to be bitwise equal. Both arms are also timed, so the
/// run log carries the microbench numbers the decline was based on.
#[allow(clippy::too_many_arguments)]
fn variant_bitwise(
    dev: &RocmDevice,
    label: &str,
    baseline_kernel: &str,
    arm: &JitArm,
    col8: bool,
    n: usize,
    k: usize,
    k_top: usize,
    pool: usize,
    ipe: bool,
    dup_group: usize,
) -> TestResult {
    let mut rng = Lcg(0xAB_0000 ^ (n as u64) ^ ((k as u64) << 20) ^ pool as u64);
    let w: Vec<f32> = (0..n * k).map(|_| rng.f32()).collect();
    let one_expert = match baseline_kernel {
        "grim_dot4_iq4nl_q81_moe_grouped" => grim_quant::quant_iq4nl(&w)?,
        "grim_dot4_q3k_q81_moe_grouped" => grim_quant::quant_q3k(&w)?,
        other => return Err(format!("no synthetic quant for {other}").into()),
    };
    let expert_bytes = one_expert.len();
    let mut bank = Vec::with_capacity(expert_bytes * pool);
    for _ in 0..pool {
        bank.extend_from_slice(&one_expert);
    }
    let b_st = upload_u8(dev, &bank);
    drop(bank);

    let rows = if ipe { k_top } else { 1 };
    let a_f32: Vec<f32> = (0..rows * k).map(|_| rng.f32()).collect();
    let a_f32_st = upload_f32(dev, &a_f32);
    let a_q81_st = upload_u8(dev, &vec![0u8; rows * (k / 32) * 36]);
    dev.launch_quantize_q8_1(
        as_rocm(&*a_f32_st).map_err(|e| format!("a_f32 rocm: {e}"))?,
        as_rocm(&*a_q81_st).map_err(|e| format!("a_q81 rocm: {e}"))?,
        rows,
        k,
    )
    .map_err(|e| format!("quantize: {e}"))?;

    let map: Vec<u32> = (0..pool as u32).collect();
    let map_st = upload_u32(dev, &map);
    let wts = upload_f32(dev, &vec![1.0f32; k_top]);
    let ids: Vec<u32> = (0..k_top)
        .map(|s| {
            if dup_group == 0 {
                (s % pool) as u32
            } else {
                ((s / dup_group) % pool) as u32
            }
        })
        .collect();
    let ids_st = upload_u32(dev, &ids);

    let out_base = gpu_zeros(dev, k_top * n);
    let out_var = gpu_zeros(dev, k_top * n);
    let a_p = as_rocm(a_q81_st.as_ref())?.device_ptr_checked()?;
    let b_p = as_rocm(b_st.as_ref())?.device_ptr_checked()?;
    let i_p = as_rocm(ids_st.as_ref())?.device_ptr_checked()?;
    let w_p = as_rocm(wts.as_ref())?.device_ptr_checked()?;
    let m_p = as_rocm(map_st.as_ref())?.device_ptr_checked()?;
    let o_var = as_rocm(out_var.as_ref())?.device_ptr_checked()?;

    let base_launch = || -> TestResult {
        dev.inkling2_dot4_quant_q81_moe_grouped(
            baseline_kernel,
            a_q81_st.as_ref(),
            b_st.as_ref(),
            ids_st.as_ref(),
            wts.as_ref(),
            map_st.as_ref(),
            out_base.as_ref(),
            k_top,
            n,
            k,
            ipe,
            false,
            1.0,
        )?;
        dev.synchronize();
        Ok(())
    };
    let grid = (
        if col8 { n.div_ceil(32) } else { n.div_ceil(16) } as u32,
        k_top as u32,
    );
    let var_launch = || -> TestResult {
        let (mut a, mut b, mut i, mut w, mut mp, mut o) = (a_p, b_p, i_p, w_p, m_p, o_var);
        let (mut kt, mut nn, mut kk) = (k_top as i32, n as i32, k as i32);
        let (mut ipe_i, mut sa, mut s2) = (ipe as i32, 0i32, 1.0f32);
        let mut args: [*mut c_void; 12] = [
            argp(&mut a),
            argp(&mut b),
            argp(&mut i),
            argp(&mut w),
            argp(&mut mp),
            argp(&mut o),
            argp(&mut kt),
            argp(&mut nn),
            argp(&mut kk),
            argp(&mut ipe_i),
            argp(&mut sa),
            argp(&mut s2),
        ];
        launch_arm(arm, grid, 128, &mut args)
    };

    let base_us = time_launch(base_launch, 20)?;
    let var_us = time_launch(var_launch, 20)?;

    let base = as_rocm(out_base.as_ref())?.copy_to_host()?;
    let var = as_rocm(out_var.as_ref())?.copy_to_host()?;
    let base_amax = base
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        base_amax > 0.0,
        "{label}: baseline output is all zero - gate would be vacuous"
    );
    let ndiff = base
        .chunks_exact(4)
        .zip(var.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    let words = base.len() / 4;
    println!(
        "[moe-variant] {label:<14} base={base_us:7.1} us arm={var_us:7.1} us \
         ndiff={ndiff}/{words} ids={ids:?} ipe={} dup={dup_group}",
        ipe as u8
    );
    assert_eq!(
        ndiff, 0,
        "{label}: arm is not bitwise equal to the production kernel"
    );
    Ok(())
}

#[test]
fn moe_grouped_iq4nl_col8_bitwise() -> TestResult {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return Ok(());
    };
    let arm = load_arm(
        &dev,
        &format!("{VARIANT_PRELUDE}{IQ4NL_COL8_ARM}"),
        "moe_arm_iq4nl_col8",
    )?;
    variant_bitwise(
        &dev,
        "iq4nl-col8",
        "grim_dot4_iq4nl_q81_moe_grouped",
        &arm,
        true,
        2304,
        2304,
        8,
        64,
        false,
        0,
    )?;
    variant_bitwise(
        &dev,
        "iq4nl-col8-w2",
        "grim_dot4_iq4nl_q81_moe_grouped",
        &arm,
        true,
        2304,
        1152,
        8,
        64,
        true,
        0,
    )?;
    Ok(())
}

#[test]
fn moe_grouped_q3k_col8_bitwise() -> TestResult {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return Ok(());
    };
    let arm = load_arm(
        &dev,
        &format!("{VARIANT_PRELUDE}{Q3K_COL8_ARM}"),
        "moe_arm_q3k_col8",
    )?;
    variant_bitwise(
        &dev,
        "q3k-col8",
        "grim_dot4_q3k_q81_moe_grouped",
        &arm,
        true,
        2304,
        2304,
        8,
        64,
        false,
        0,
    )?;
    variant_bitwise(
        &dev,
        "q3k-col8-w2",
        "grim_dot4_q3k_q81_moe_grouped",
        &arm,
        true,
        2304,
        2304,
        8,
        64,
        true,
        0,
    )?;
    Ok(())
}

#[test]
fn moe_grouped_iq4nl_run_bitwise() -> TestResult {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return Ok(());
    };
    let arm = load_arm(
        &dev,
        &format!("{VARIANT_PRELUDE}{IQ4NL_RUN_ARM}"),
        "moe_arm_iq4nl_run",
    )?;
    // distinct experts (the decode case), then runs of 2 and 4 (the case the
    // run arm exists for), plus a per-expert-activation run.
    variant_bitwise(
        &dev,
        "iq4nl-run",
        "grim_dot4_iq4nl_q81_moe_grouped",
        &arm,
        false,
        2304,
        2304,
        8,
        64,
        false,
        0,
    )?;
    variant_bitwise(
        &dev,
        "iq4nl-run-dup2",
        "grim_dot4_iq4nl_q81_moe_grouped",
        &arm,
        false,
        2304,
        2304,
        8,
        64,
        false,
        2,
    )?;
    variant_bitwise(
        &dev,
        "iq4nl-run-dup4",
        "grim_dot4_iq4nl_q81_moe_grouped",
        &arm,
        false,
        2304,
        2304,
        8,
        64,
        false,
        4,
    )?;
    variant_bitwise(
        &dev,
        "iq4nl-run-w2",
        "grim_dot4_iq4nl_q81_moe_grouped",
        &arm,
        false,
        2304,
        1152,
        8,
        64,
        true,
        2,
    )?;
    Ok(())
}
