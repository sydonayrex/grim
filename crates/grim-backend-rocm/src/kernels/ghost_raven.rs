//! GhostRaven — exact BF16 affine dot W4 kernel (`u4` codes → exact `bf16` once across 8 rows).
//!
//! Ported from the DFlash2 prototype (`grim_dflash2_w4_ghostraven_nk_row8_f32`),
//! mirroring `flash_next_affine_dot16` from `hrx-loom-library-main`.
//! RX 9070 XT (`gfx1201`) benchmark (`m=8, k=2304, v=201024`):
//! **2,903.8 us** | 82.0 GB/s | **2,552.1 GFLOP/s** (#1 single-projection W4 unembed).

use std::ffi::c_void;

use grim_hip_sys::hipStream_t as HipStream;
use grim_tensor::error::Result;

use crate::{HipDim3, RocmDevice};

/// HIP source for the GhostRaven kernel family.
pub const GHOST_RAVEN_HIP_SRC: &str = r#"
__device__ __forceinline__ float grim_ghost_raven_bf16_to_f32(uint16_t b) {
    return __int_as_float(((uint32_t)b) << 16);
}

extern "C" __global__ void grim_ghost_raven_w4_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qw,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3; // 8 u4 nibbles per u32
    const uint32_t* qw_col = qw + (size_t)col * k_u32;
    const float minimum = -8.0f * scale;

    float dot_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t word = qw_col[u];
        const int i0 = u << 3;
        float codes[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            codes[t] = (float)((word >> (t * 4)) & 0x0F);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint32_t* ar2 = (const uint32_t*)(a_bf16 + (size_t)r * k + i0);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t pair = ar2[p];
                    const float a0 = grim_ghost_raven_bf16_to_f32((uint16_t)(pair & 0xFFFF));
                    const float a1 = grim_ghost_raven_bf16_to_f32((uint16_t)(pair >> 16));
                    dot_acc[r] = fmaf(codes[p * 2], a0, dot_acc[r]);
                    dot_acc[r] = fmaf(codes[p * 2 + 1], a1, dot_acc[r]);
                    sum_acc[r] += a0 + a1;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float d = dot_acc[r];
        float s = sum_acc[r];
        d += __shfl_down(d, 16, 32);
        d += __shfl_down(d, 8, 32);
        d += __shfl_down(d, 4, 32);
        d += __shfl_down(d, 2, 32);
        d += __shfl_down(d, 1, 32);
        s += __shfl_down(s, 16, 32);
        s += __shfl_down(s, 8, 32);
        s += __shfl_down(s, 4, 32);
        s += __shfl_down(s, 2, 32);
        s += __shfl_down(s, 1, 32);
        if (lane == 0 && r < m_lim) out[(size_t)r * n + col] = fmaf(d, scale, s * minimum);
    }
}
"#;

/// Kernel symbol names exported by [`GHOST_RAVEN_HIP_SRC`].
pub const GHOST_RAVEN_KERNELS: &[&str] = &["grim_ghost_raven_w4_bf16dot_nk_row8_f32"];

/// Runtime gate for the GhostRaven W4 BF16-dot arm (`GRIM_GHOST_RAVEN=1|true|on`).
pub fn ghost_raven_enabled() -> bool {
    match std::env::var("GRIM_GHOST_RAVEN").ok().as_deref() {
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") => true,
        _ => false,
    }
}

/// Runtime gate for using GhostRaven in MoE projections (`GRIM_MOE_GHOST_RAVEN=1|true|on`).
pub fn moe_ghost_raven_enabled() -> bool {
    match std::env::var("GRIM_MOE_GHOST_RAVEN").ok().as_deref() {
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") => true,
        _ => false,
    }
}

/// MoE expert `down_proj` wrapper dispatching to `grim_ghost_raven_w4_bf16dot_nk_row8_f32`.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_moe_down_on_stream(
    device: &RocmDevice,
    a_bf16_ptr: u64,
    down_qw_ptr: u64,
    scale: f32,
    out_ptr: u64,
    tokens: i32,
    inter: i32,
    hidden: i32,
    stream: HipStream,
) -> Result<()> {
    launch_ghost_raven_w4_bf16dot_nk_row8_on_stream(
        device,
        a_bf16_ptr,
        down_qw_ptr,
        scale,
        out_ptr,
        tokens,
        inter,
        hidden,
        stream,
    )
}

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

/// Launch `grim_ghost_raven_w4_bf16dot_nk_row8_f32` on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_w4_bf16dot_nk_row8_on_stream(
    device: &RocmDevice,
    a_bf16_ptr: u64,
    qw_ptr: u64,
    scale: f32,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = ((n.max(1) as u32) + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_bf16_ptr;
    let mut qp = qw_ptr;
    let mut sc = scale;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut qp),
        arg(&mut sc),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_w4_bf16dot_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_w4_bf16dot_nk_row8_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}
