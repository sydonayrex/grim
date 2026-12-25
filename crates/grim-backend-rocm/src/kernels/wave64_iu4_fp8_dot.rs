//! Wave64-oriented IU4 x FP8(E4M3) decode+dot matvec kernel (RDNA4/gfx12 target).
//!
//! Novel-to-grim prototype: unsigned 4-bit weights dotted with FP8 E4M3
//! activations, row8 tiled, wave64-friendly 256-thread blocks.

pub const KERNEL_SOURCE: &str = r#"
// IU4 x FP8(E4M3) decode+dot matvec.
// - w_u4: [n, k/2] packed unsigned nibbles (low nibble = element 2*i)
// - scales: [n] f32 per output column
// - a_fp8: [m, k] FP8 E4M3 bytes
// - out: [m, n] f32
extern "C" __global__ void grim_novel_iu4_fp8e4m3_dot_row8_wave64_f32(
    const unsigned char* __restrict__ w_u4,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ a_fp8,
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
    const int k_u32 = k >> 3; // 8 nibbles per u32
    const unsigned int* w_row = (const unsigned int*)(w_u4 + (size_t)col * (k >> 1));
    const float scale = scales[col];

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    for (int u = lane; u < k_u32; u += 32) {
        const unsigned int wp = w_row[u];
        const int i0 = u << 3;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float wv = (float)((wp >> (t * 4)) & 0x0Fu) * scale;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_lim) {
                    const unsigned char ab = a_fp8[(size_t)r * k + i0 + t];
                    const float av = grim_novel_e4m3_to_f32((unsigned int)ab);
                    acc[r] = fmaf(av, wv, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = acc[r];
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (lane == 0 && r < m_lim) {
            out[(size_t)r * n + col] = v;
        }
    }
}
"#;

/// Launch `grim_novel_iu4_fp8e4m3_dot_row8_wave64_f32` on an explicit stream
/// (warming up via `launch_compute_kernel` if the handle is not yet pre-resolved).
#[allow(clippy::too_many_arguments)]
pub fn launch_novel_iu4_fp8e4m3_dot_row8_on_stream(
    device: &crate::RocmDevice,
    w_u4_ptr: u64,
    scales_ptr: u64,
    a_fp8_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: grim_hip_sys::hipStream_t,
) -> grim_tensor::error::Result<()> {
    use std::ffi::c_void;
    let block = crate::HipDim3::new(256, 1, 1);
    let grid = crate::HipDim3::new(((n.max(1) as u32) + 7) / 8, 1, 1);
    let mut wp = w_u4_ptr;
    let mut sp = scales_ptr;
    let mut ap = a_fp8_ptr;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        (&mut wp as *mut u64).cast::<c_void>(),
        (&mut sp as *mut u64).cast::<c_void>(),
        (&mut ap as *mut u64).cast::<c_void>(),
        (&mut op as *mut u64).cast::<c_void>(),
        (&mut mm as *mut i32).cast::<c_void>(),
        (&mut kk as *mut i32).cast::<c_void>(),
        (&mut nn as *mut i32).cast::<c_void>(),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_novel_iu4_fp8e4m3_dot_row8_wave64_f32",
        grid,
        block,
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_novel_iu4_fp8e4m3_dot_row8_wave64_f32",
                grid,
                block,
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::KERNEL_SOURCE;
    #[test]
    fn iu4_fp8_dot_source_has_entrypoint() {
        assert!(KERNEL_SOURCE.contains("grim_novel_iu4_fp8e4m3_dot_row8_wave64_f32"));
    }

    #[test]
    #[ignore]
    fn gpu_bench_iu4_fp8e4m3_dot_row8_rocm0() {
        use std::time::Instant;
        use grim_tensor::{DType, MemoryOps};
        if !crate::gpu_test_enabled() { eprintln!("GRIM_GPU_TEST not set; skipping"); return; }
        let dev = std::sync::Arc::new(crate::device::roc_device::RocmDevice::new(0));
        let m:i32=8; let k:i32=4096; let n:i32=4096;
        let w_host=vec![0x12u8;(n as usize)*(k as usize/2)];
        let scales_host=vec![1.0f32;n as usize];
        let a_host=vec![0x3Cu8;(m as usize)*(k as usize)]; // FP8 1.0-ish
        let out_host=vec![0.0f32;(m as usize)*(n as usize)];
        let scales_bytes: &[u8]=unsafe{std::slice::from_raw_parts(scales_host.as_ptr() as *const u8,scales_host.len()*4)};
        let out_bytes: &[u8]=unsafe{std::slice::from_raw_parts(out_host.as_ptr() as *const u8,out_host.len()*4)};
        let w=dev.from_cpu_bytes(&w_host,&grim_tensor::shape::Shape::new(vec![w_host.len()]),DType::U8).unwrap();
        let scales=dev.from_cpu_bytes(scales_bytes,&grim_tensor::shape::Shape::new(vec![scales_host.len()]),DType::F32).unwrap();
        let a=dev.from_cpu_bytes(&a_host,&grim_tensor::shape::Shape::new(vec![a_host.len()]),DType::U8).unwrap();
        let out=dev.from_cpu_bytes(out_bytes,&grim_tensor::shape::Shape::new(vec![out_host.len()]),DType::F32).unwrap();
        let mut w_ptr=crate::device::util::dev_ptr_dyn(w.as_ref()).unwrap() as u64;
        let mut sc_ptr=crate::device::util::dev_ptr_dyn(scales.as_ref()).unwrap() as u64;
        let mut a_ptr=crate::device::util::dev_ptr_dyn(a.as_ref()).unwrap() as u64;
        let mut out_ptr=crate::device::util::dev_ptr_dyn(out.as_ref()).unwrap() as u64;
        let mut mm=m; let mut kk=k; let mut nn=n;
        let threads=256u32; let warps_per_block=threads/32; let blocks=((n as u32)+warps_per_block-1)/warps_per_block;
        let grid=crate::HipDim3::new(blocks,1,1); let block=crate::HipDim3::new(threads,1,1);
        let mut args=[crate::device::util::arg(&mut w_ptr),crate::device::util::arg(&mut sc_ptr),crate::device::util::arg(&mut a_ptr),crate::device::util::arg(&mut out_ptr),crate::device::util::arg(&mut mm),crate::device::util::arg(&mut kk),crate::device::util::arg(&mut nn)];
        for _ in 0..10 { dev.launch_compute_kernel("grim_novel_iu4_fp8e4m3_dot_row8_wave64_f32",grid,block,&mut args).unwrap(); }
        dev.synchronize();
        let iters=100; let t0=Instant::now();
        for _ in 0..iters { dev.launch_compute_kernel("grim_novel_iu4_fp8e4m3_dot_row8_wave64_f32",grid,block,&mut args).unwrap(); }
        dev.synchronize();
        let dt=t0.elapsed().as_secs_f64();
        let bytes=((n as usize)*(k as usize/2) + (n as usize)*4 + (m as usize)*(k as usize) + (m as usize)*(n as usize)*4) as f64 * iters as f64;
        eprintln!("iu4_fp8e4m3_dot_row8_wave64_f32: {:.2} GB/s ({:.4}s) m={} k={} n={}", bytes/dt/1e9, dt, m,k,n);
    }
}
