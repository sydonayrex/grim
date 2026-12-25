//! GhostCrow — fused paired-projection W4 kernel (`gate+up` sharing activation loads).
//!
//! Ported from the DFlash2 prototype (`grim_dflash2_w4_ghostcrow_nk_row8_f32`),
//! mirroring `flash_next_qk_pair_partial` from `hrx-loom-library-main`.
//! RX 9070 XT (`gfx1201`) benchmark (`m=8, k=2304, v=201024`, 2 projections):
//! **3,057.7 us total (1,528.9 us/proj)** | **155.7 GB/s** | **4,847.1 GFLOP/s**.

use std::ffi::c_void;

use grim_hip_sys::hipStream_t as HipStream;
use grim_tensor::error::Result;

use crate::{HipDim3, RocmDevice};

/// HIP source for the GhostCrow kernel family.
pub const GHOST_CROW_HIP_SRC: &str = r#"
extern "C" __global__ void grim_ghost_crow_w4_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint32_t* __restrict__ qw_gate,
    const uint32_t* __restrict__ qw_up,
    float scale,
    float* __restrict__ out_gate,
    float* __restrict__ out_up,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3;
    const uint32_t* g_col = qw_gate + (size_t)col * k_u32;
    const uint32_t* u_col = qw_up + (size_t)col * k_u32;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t wg = g_col[u];
        const uint32_t wu = u_col[u];
        const int i0 = u << 3;
        float g[8], up[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            g[t]  = (float)((int)((wg >> (t * 4)) & 0x0F) - 8);
            up[t] = (float)((int)((wu >> (t * 4)) & 0x0F) - 8);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float av = ar[t];
                    acc_g[r] = fmaf(av, g[t], acc_g[r]);
                    acc_u[r] = fmaf(av, up[t], acc_u[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc_g[r] += __shfl_down(acc_g[r], 16, 32);
        acc_g[r] += __shfl_down(acc_g[r], 8, 32);
        acc_g[r] += __shfl_down(acc_g[r], 4, 32);
        acc_g[r] += __shfl_down(acc_g[r], 2, 32);
        acc_g[r] += __shfl_down(acc_g[r], 1, 32);
        acc_u[r] += __shfl_down(acc_u[r], 16, 32);
        acc_u[r] += __shfl_down(acc_u[r], 8, 32);
        acc_u[r] += __shfl_down(acc_u[r], 4, 32);
        acc_u[r] += __shfl_down(acc_u[r], 2, 32);
        acc_u[r] += __shfl_down(acc_u[r], 1, 32);
        if (lane == 0 && r < m_lim) {
            out_gate[(size_t)r * n + col] = acc_g[r] * scale;
            out_up[(size_t)r * n + col]   = acc_u[r] * scale;
        }
    }
}
"#;

/// Kernel symbol names exported by [`GHOST_CROW_HIP_SRC`].
pub const GHOST_CROW_KERNELS: &[&str] = &["grim_ghost_crow_w4_pair_nk_row8_f32"];

/// Runtime gate for the GhostCrow fused paired-projection W4 arm (`GRIM_GHOST_CROW=1|true|on`).
pub fn ghost_crow_enabled() -> bool {
    match std::env::var("GRIM_GHOST_CROW").ok().as_deref() {
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") => true,
        _ => false,
    }
}

/// Runtime gate for using GhostCrow fused `gate+up` in MoE dispatch (`GRIM_MOE_GHOST_CROW=1|true|on`).
pub fn moe_ghost_crow_enabled() -> bool {
    match std::env::var("GRIM_MOE_GHOST_CROW").ok().as_deref() {
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") => true,
        _ => false,
    }
}

/// MoE expert fused `gate+up` wrapper dispatching to `grim_ghost_crow_w4_pair_nk_row8_f32`.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_crow_moe_gate_up_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    gate_qw_ptr: u64,
    up_qw_ptr: u64,
    scale: f32,
    out_gate_ptr: u64,
    out_up_ptr: u64,
    tokens: i32,
    hidden: i32,
    inter: i32,
    stream: HipStream,
) -> Result<()> {
    launch_ghost_crow_w4_pair_nk_row8_on_stream(
        device,
        a_ptr,
        gate_qw_ptr,
        up_qw_ptr,
        scale,
        out_gate_ptr,
        out_up_ptr,
        tokens,
        hidden,
        inter,
        stream,
    )
}

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

/// Launch `grim_ghost_crow_w4_pair_nk_row8_f32` on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_crow_w4_pair_nk_row8_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    qw_gate_ptr: u64,
    qw_up_ptr: u64,
    scale: f32,
    out_gate_ptr: u64,
    out_up_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = ((n.max(1) as u32) + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr;
    let mut gp = qw_gate_ptr;
    let mut up = qw_up_ptr;
    let mut sc = scale;
    let mut og = out_gate_ptr;
    let mut ou = out_up_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut gp),
        arg(&mut up),
        arg(&mut sc),
        arg(&mut og),
        arg(&mut ou),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_crow_w4_pair_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_crow_w4_pair_nk_row8_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}
