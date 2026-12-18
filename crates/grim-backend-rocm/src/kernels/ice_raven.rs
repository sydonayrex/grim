//! IceRaven: the persistent, pair-count-adaptive form of the corvid MoE
//! dispatch (owner idea 2026-12-17, borrowed from basalt's `moe_tile.cu`).
//!
//! Base: `grim_moe_fused_dispatch_whiteraven` (kernels/charon.rs) - one block
//! per (token, expert) pair over blocked-FP8 expert banks, four waves, each
//! wave owning whole groups of four N tiles. That kernel's grid is
//! `num_pairs` blocks and its wave count is fixed, so at a prefill pair
//! count it launches tens of thousands of short blocks, and at a decode pair
//! count it leaves the card half empty.
//!
//! What basalt does and what this borrows (same ideas, not its code):
//! - **persistent grid**: the grid is capped at one block per CU and each
//!   block walks pairs with a grid stride, instead of one block per pair.
//! - **pair-count-adaptive config**: the wave count is chosen from the pair
//!   count - a wide block (4 waves) when there are few pairs, so a handful of
//!   blocks still fill the card; a narrow block (2 waves) when pairs are many,
//!   so more blocks stay resident.
//!
//! The math is the base's, unchanged, so `pair_out` is bitwise equal to the
//! base kernel's for every pair - that is the parity gate in
//! `tests/ice_raven_parity.rs`, with a mutation proof that it can fail.

/// Pair-count-adaptive wave count: wide blocks for few pairs, narrow for many.
pub fn ice_raven_waves(num_pairs: usize) -> usize {
    if num_pairs < 512 { 4 } else { 2 }
}

pub const ICE_RAVEN_KERNEL_SOURCE: &str = r#"
// --- IceRaven: persistent, pair-count-adaptive corvid MoE dispatch ----------
// Fork of grim_moe_fused_dispatch_whiteraven (above) - same math, same
// accumulation order per output element; only the work mapping changed:
//   grid = min(num_pairs, one block per CU), blocks stride over pairs.
//   nwaves comes from blockDim (the launcher adapts it to the pair count).
// Declared after the WhiteRaven kernel so it reuses its helpers and includes.
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void grim_ice_raven_moe_dispatch(
    const float* __restrict__ activations,       // [batch, hidden]
    const unsigned char* __restrict__ gate_blob, // expert-strided blocked FP8
    const unsigned char* __restrict__ up_blob,
    const unsigned char* __restrict__ down_blob,
    const unsigned int* __restrict__ router_tokens,   // [num_pairs]
    const unsigned int* __restrict__ router_experts,  // [num_pairs]
    const float* __restrict__ router_weights,         // [num_pairs] (caller's reduce)
    float* __restrict__ pair_out,                     // [num_pairs, hidden]
    int hidden, int inter, int num_pairs,
    unsigned long long gate_stride,   // bytes per expert in gate/up blobs
    unsigned long long down_stride)   // bytes per expert in down blob
{
    using namespace rocwmma;
    if ((hidden & 15) || (inter & 15)) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nwaves = blockDim.x >> 5;
    (void)router_weights;

    extern __shared__ __align__(16) unsigned char ira_smem[];
    unsigned char* s_a = ira_smem;                                  // nwaves * 256
    float* s_c = (float*)(ira_smem + (unsigned)nwaves * 256u);       // nwaves * 256
    unsigned char* s_xc = (unsigned char*)(s_c + nwaves * 256);  // hidden
    float* s_act = (float*)(s_xc + hidden);                      // inter
    unsigned char* s_bc = (unsigned char*)(s_act + inter);       // inter

    const int hb = hidden / 16;  // K steps for gate/up
    const int ib = inter / 16;   // K steps for down

    unsigned char* my_a = s_a + wave * 256;
    float* my_c = s_c + wave * 256;
    // Zero the A tile once: only row 0 is rewritten per K step, and it stays
    // zero across every pair this block walks.
    for (int i = lane; i < 256; i += 32) my_a[i] = 0;

    for (int pair = blockIdx.x; pair < num_pairs; pair += gridDim.x) {
        // The shared buffers are reused across pairs: no wave may still read
        // the previous pair's staging when the next pair overwrites it.
        __syncthreads();
        const int tok = (int)router_tokens[pair];
        const int exp = (int)router_experts[pair];
        const float* a = activations + (unsigned long long)tok * hidden;
        const unsigned char* gb = gate_blob + (unsigned long long)exp * gate_stride;
        const unsigned char* ub = up_blob   + (unsigned long long)exp * gate_stride;
        const unsigned char* db = down_blob + (unsigned long long)exp * down_stride;

        // Encode the act row once; the per-K-step A staging is a 16-byte copy.
        for (int i = tid; i < hidden; i += blockDim.x) s_xc[i] = grim_wr_f32_to_fp8(a[i]);
        __syncthreads();

        // gate|up: N = inter, K = hidden, interleaved (shared A fragment).
        {
            const int groups = (inter + 63) / 64;
            for (int grp = wave; grp < groups; grp += nwaves) {
                fragment<accumulator, 16, 16, 16, float> ag[4];
                fragment<accumulator, 16, 16, 16, float> au[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    fill_fragment(ag[t], 0.0f);
                    fill_fragment(au[t], 0.0f);
                }
                for (int kb = 0; kb < hb; ++kb) {
                    if (lane < 4) {
                        ((unsigned int*)my_a)[lane] =
                            ((const unsigned int*)s_xc)[kb * 4 + lane];
                    }
                    __builtin_amdgcn_wave_barrier();
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)my_a, 16);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int nt = grp * 4 + t;
                        if (nt * 16 >= inter) continue;
                        fragment<matrix_b, 16, 16, 16, float8_t, col_major> fb;
                        load_matrix_sync(fb, (const float8_t*)(gb + (unsigned long long)nt * hb * 256 + kb * 256), 16);
                        mma_sync(ag[t], fa, fb, ag[t]);
                        load_matrix_sync(fb, (const float8_t*)(ub + (unsigned long long)nt * hb * 256 + kb * 256), 16);
                        mma_sync(au[t], fa, fb, au[t]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int nt = grp * 4 + t;
                    if (nt * 16 >= inter) continue;
                    float gv = 0.0f;
                    store_matrix_sync(my_c, ag[t], 16, layout_t::mem_row_major);
                    __builtin_amdgcn_wave_barrier();
                    if (lane < 16) gv = my_c[lane];
                    __builtin_amdgcn_wave_barrier();
                    store_matrix_sync(my_c, au[t], 16, layout_t::mem_row_major);
                    __builtin_amdgcn_wave_barrier();
                    if (lane < 16) {
                        const float u = my_c[lane];
                        s_act[nt * 16 + lane] = (gv / (1.0f + expf(-gv))) * u;
                    }
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < inter; i += blockDim.x) s_bc[i] = grim_wr_f32_to_fp8(s_act[i]);
        __syncthreads();

        // down: N = hidden, K = inter.
        {
            const int groups = (hidden + 63) / 64;
            for (int grp = wave; grp < groups; grp += nwaves) {
                fragment<accumulator, 16, 16, 16, float> acc[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) fill_fragment(acc[t], 0.0f);
                for (int kb = 0; kb < ib; ++kb) {
                    if (lane < 4) {
                        ((unsigned int*)my_a)[lane] =
                            ((const unsigned int*)s_bc)[kb * 4 + lane];
                    }
                    __builtin_amdgcn_wave_barrier();
                    fragment<matrix_a, 16, 16, 16, float8_t, row_major> fa;
                    load_matrix_sync(fa, (const float8_t*)my_a, 16);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int nt = grp * 4 + t;
                        if (nt * 16 >= hidden) continue;
                        fragment<matrix_b, 16, 16, 16, float8_t, col_major> fb;
                        load_matrix_sync(fb, (const float8_t*)(db + (unsigned long long)nt * ib * 256 + kb * 256), 16);
                        mma_sync(acc[t], fa, fb, acc[t]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int nt = grp * 4 + t;
                    if (nt * 16 >= hidden) continue;
                    store_matrix_sync(my_c, acc[t], 16, layout_t::mem_row_major);
                    __builtin_amdgcn_wave_barrier();
                    if (lane < 16) {
                        pair_out[(unsigned long long)pair * hidden + nt * 16 + lane] = my_c[lane];
                    }
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }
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

impl RocmDevice {
    /// IceRaven: the persistent, pair-count-adaptive corvid MoE dispatch.
    ///
    /// Same arguments and same `pair_out` contract as
    /// `moe_fused_dispatch_whiteraven_into`: unweighted per-pair rows
    /// `[num_pairs, hidden]`, the caller applies the routing weight.
    /// The grid is capped at one block per CU and `nwaves` adapts to the pair
    /// count (`ice_raven_waves`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ice_raven_moe_dispatch(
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
    ) -> Result<*mut c_void> {
        use crate::quantization::{GcnArch, gcn_arch};
        if !matches!(gcn_arch(self.gcn_arch()), GcnArch::RDNA4) {
            return Err(Error::Backend(format!(
                "ice raven: FP8 WMMA needs gfx1200/gfx1201, got {}",
                self.gcn_arch()
            )));
        }
        if hidden % 16 != 0 || inter % 16 != 0 {
            return Err(Error::Backend(format!(
                "ice raven: hidden={hidden} inter={inter} must be multiples of 16"
            )));
        }
        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        let nwaves = ice_raven_waves(num_pairs);
        let smem = nwaves * 256          // per-wave A tiles (16x16 fp8)
            + nwaves * 256 * 4          // per-wave C tiles (16x16 f32)
            + hidden                    // x codes
            + inter * 4                 // act f32
            + inter; // act fp8
        // Persistent grid: every block the CUs can hold resident, never more
        // blocks than pairs. The LDS per CU is 64 KiB on RDNA (the spec has no
        // field for it) and a CU holds at most 2048 threads.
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
        self.launch_compute_kernel_with_solution(
            "grim_ice_raven_moe_dispatch",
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
            ],
            None,
            smem,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::ice_raven_waves;

    #[test]
    fn waves_adapt_to_the_pair_count() {
        assert_eq!(ice_raven_waves(1), 4);
        assert_eq!(ice_raven_waves(511), 4);
        assert_eq!(ice_raven_waves(512), 2);
        assert_eq!(ice_raven_waves(16384), 2);
    }
}
