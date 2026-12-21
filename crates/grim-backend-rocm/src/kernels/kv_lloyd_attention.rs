//! KVQ-1 & KVQ-2: Native ROCm HIP kernels for Hadamard + Lloyd-Max `KV4` / `KV5` / `KV6`
//! pack, unpack, and graph-capture-safe decode attention (`head_dim D in {64, 128, 256}`).
//!
//! Mathematical invariants:
//! - Both K and V rows are stored Hadamard-rotated (`H k`, `H v`).
//! - Decode attention pre-rotates `q` once via `FWHT-D` (`<H q, H k> = <q, k>`),
//!   accumulates rotated `V` in online softmax (`sum p_t (H v_t) = H(sum p_t v_t)`),
//!   and applies ONE final inverse `FWHT-D` to normalized output `O` before storing.
//! - Reads `kv_seq_len` from device pointer `total_dev` (HIP graph capture safe!).

pub const KERNEL_SOURCE: &str = r#"
__device__ __constant__ signed char KVQ_LV4[8]  = { 6, 18, 30, 43, 58, 74, 95, 126 };
__device__ __constant__ signed char KVQ_LV5[16] = { 3, 8, 13, 18, 23, 28, 34, 40, 46, 53, 60, 68, 77, 88, 102, 124 };
__device__ __constant__ signed char KVQ_LV6[32] = {
    1, 3, 6, 8, 10, 12, 15, 17, 19, 22, 24, 27, 29, 32, 34, 37,
    40, 43, 46, 49, 52, 55, 59, 63, 67, 72, 77, 83, 89, 97, 108, 125
};

__device__ __forceinline__ float kvq_unit_per_sigma(int bits) {
    return bits == 4 ? 46.0f : (bits == 5 ? 37.81f : 33.68f);
}

__device__ __forceinline__ signed char kvq_level(int bits, int idx) {
    return bits == 4 ? KVQ_LV4[idx] : (bits == 5 ? KVQ_LV5[idx] : KVQ_LV6[idx]);
}

__device__ __forceinline__ int kvq_block_bytes(int head_dim, int bits) {
    return 4 + (head_dim * bits) / 8;
}

__device__ __forceinline__ void fwht_lds(float* smem, int head_dim, int tid) {
    for (int h = 1; h < head_dim; h <<= 1) {
        __syncthreads();
        if (tid < head_dim) {
            int partner = tid ^ h;
            float u = smem[tid];
            float v = smem[partner];
            float out = ((tid & h) == 0) ? (u + v) : (v - u);
            __syncthreads();
            smem[tid] = out;
        } else {
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid < head_dim) {
        smem[tid] *= rsqrtf((float)head_dim);
    }
    __syncthreads();
}

__device__ __forceinline__ float unpack_code_val(const unsigned char* qs, int qs_len, int i, int bits, float d) {
    int nl = 1 << (bits - 1);
    unsigned int mask = (1u << bits) - 1u;
    int bit = i * bits;
    int byte_idx = bit >> 3;
    int sh = bit & 7;
    unsigned int lo = (unsigned int)qs[byte_idx];
    unsigned int hi = (byte_idx + 1 < qs_len) ? ((unsigned int)qs[byte_idx + 1] << 8) : 0u;
    unsigned int code = ((lo | hi) >> sh) & mask;
    int neg = (code & (unsigned int)nl) != 0u;
    int idx = (int)(code & (unsigned int)(nl - 1));
    float val = d * (float)kvq_level(bits, idx);
    return neg ? -val : val;
}

// Grid: (num_rows), Block: (head_dim) where head_dim in {64, 128, 256}.
extern "C" __global__ void grim_kvq_lloyd_pack_f32(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int num_rows,
    int src_stride,
    int nkv,
    int head_dim,
    int bits
) {
    // One block per (token row, kv head): the arena source is a dense
    // [rows, nkv*head_dim] f32 tensor, the destination packs each row.
    const int row_head = blockIdx.x;
    const int row = row_head / nkv;
    const int head = row_head % nkv;
    int tid = threadIdx.x;
    if (row >= num_rows || tid >= head_dim) return;

    __shared__ float smem[256];
    __shared__ float red[256];
    __shared__ unsigned int codes[256];

    smem[tid] = src[(size_t)row * src_stride + (size_t)head * head_dim + tid];
    fwht_lds(smem, head_dim, tid);

    float x = smem[tid];
    red[tid] = x * x;
    __syncthreads();
    for (int s = head_dim >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float rms = sqrtf(red[0] / (float)head_dim);
    float is = (rms > 0.0f) ? (kvq_unit_per_sigma(bits) / rms) : 0.0f;

    int nl = 1 << (bits - 1);
    float a = fabsf(x) * is;
    int idx = 0;
    for (int t = 0; t + 1 < nl; ++t) {
        float mid = 0.5f * ((float)kvq_level(bits, t) + (float)kvq_level(bits, t + 1));
        if (a > mid) idx += 1;
    }
    float l = (float)kvq_level(bits, idx);
    codes[tid] = (unsigned int)idx | (x < 0.0f ? (unsigned int)nl : 0u);

    __shared__ float red_xc[256];
    __shared__ float red_cc[256];
    red_xc[tid] = fabsf(x) * l;
    red_cc[tid] = l * l;
    __syncthreads();
    for (int s = head_dim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            red_xc[tid] += red_xc[tid + s];
            red_cc[tid] += red_cc[tid + s];
        }
        __syncthreads();
    }
    float d = (red_cc[0] > 0.0f) ? (red_xc[0] / red_cc[0]) : 0.0f;

    int bs = kvq_block_bytes(head_dim, bits);
    unsigned char* out = dst + (size_t)row_head * bs;
    if (tid == 0) {
        union { float f; unsigned char b[4]; } u;
        u.f = d;
        out[0] = u.b[0]; out[1] = u.b[1]; out[2] = u.b[2]; out[3] = u.b[3];
        int qs_len = bs - 4;
        for (int b = 0; b < qs_len; ++b) out[4 + b] = 0;
        for (int i = 0; i < head_dim; ++i) {
            int bit = i * bits;
            int byte_idx = bit >> 3;
            int sh = bit & 7;
            unsigned int v = codes[i] << sh;
            out[4 + byte_idx] |= (unsigned char)(v & 0xFFu);
            if ((v >> 8) != 0u) {
                out[4 + byte_idx + 1] |= (unsigned char)((v >> 8) & 0xFFu);
            }
        }
    }
}

// Grid: (num_rows), Block: (head_dim)
extern "C" __global__ void grim_kvq_lloyd_unpack_f32(
    const unsigned char* __restrict__ src,
    float* __restrict__ dst,
    int num_rows,
    int head_dim,
    int bits
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= num_rows || tid >= head_dim) return;

    __shared__ float smem[256];
    int bs = kvq_block_bytes(head_dim, bits);
    const unsigned char* blk = src + (size_t)row * bs;
    union { float f; unsigned char b[4]; } u;
    u.b[0] = blk[0]; u.b[1] = blk[1]; u.b[2] = blk[2]; u.b[3] = blk[3];
    smem[tid] = unpack_code_val(blk + 4, bs - 4, tid, bits, u.f);
    fwht_lds(smem, head_dim, tid);
    dst[(size_t)row * head_dim + tid] = smem[tid];
}

// Graph-capture-safe single-pass GQA decode attention over packed KV4/KV5/KV6 arenas.
// Reads `kv_seq_len` from device pointer `total_dev` (never baked host scalar).
// Grid: (num_heads), Block: (head_dim) where head_dim in {64, 128, 256}.
// Rows handled per KV pass. The whole verify window (<= 8) fits one group;
// longer sequences (prefill) repeat the KV pass once per group, still reading
// each KV tile once per group instead of once per row.
#define KVQ_MAX_ROWS 8

extern "C" __global__ void grim_kvq_lloyd_flash_decode(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_packed,
    const unsigned char* __restrict__ v_packed,
    float* __restrict__ out,
    const int* __restrict__ total_dev,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int bits,
    float inv_sqrt_d,
    int rows
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= num_heads || tid >= head_dim) return;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    int kv_seq_len = *total_dev;
    const int n_rows = (rows > 0) ? rows : 1;
    // Causal limit per row: row r sits at the last `rows` positions of the
    // cache, so it attends t < kv_seq_len - (rows - 1 - r). Same rule as the
    // q81 gqa kernel's q_hi. Without it every row would see the later draft
    // tokens.
    const int q_hi_base = (kv_seq_len > n_rows) ? kv_seq_len - n_rows : 0;

    int group = num_heads / num_kv_heads;
    int kv_h = h / group;
    int bs = kvq_block_bytes(head_dim, bits);
    int qs_len = bs - 4;

    __shared__ float q_rot[256];
    // Per (row, wave) partial dots; blockDim <= head_dim <= 256 keeps waves <= 8.
    __shared__ float red[KVQ_MAX_ROWS * 8];
    __shared__ float o_rot[256];
    const int n_waves = (blockDim.x + 31) >> 5;

    for (int r0 = 0; r0 < n_rows; r0 += KVQ_MAX_ROWS) {
        const int rg = min(KVQ_MAX_ROWS, n_rows - r0);
        float q_val[KVQ_MAX_ROWS];
        float m_acc[KVQ_MAX_ROWS];
        float l_acc[KVQ_MAX_ROWS];
        float o_val[KVQ_MAX_ROWS];
        #pragma unroll
        for (int r = 0; r < KVQ_MAX_ROWS; ++r) {
            m_acc[r] = -3.402823466e+38f;
            l_acc[r] = 0.0f;
            o_val[r] = 0.0f;
        }
        // Rotate each row's Q via FWHT-D (<H q, H k> == <q, k>), reusing the
        // one shared buffer; the rotated values live in registers.
        for (int r = 0; r < rg; ++r) {
            q_rot[tid] = q[((size_t)(r0 + r) * num_heads + h) * head_dim + tid];
            fwht_lds(q_rot, head_dim, tid);
            q_val[r] = q_rot[tid];
        }

        for (int t = 0; t < kv_seq_len; ++t) {
            size_t row_idx = (size_t)t * (size_t)num_kv_heads + (size_t)kv_h;
            const unsigned char* k_blk = k_packed + row_idx * (size_t)bs;
            const unsigned char* v_blk = v_packed + row_idx * (size_t)bs;

            union { float f; unsigned char b[4]; } uk, uv;
            uk.b[0] = k_blk[0]; uk.b[1] = k_blk[1]; uk.b[2] = k_blk[2]; uk.b[3] = k_blk[3];
            uv.b[0] = v_blk[0]; uv.b[1] = v_blk[1]; uv.b[2] = v_blk[2]; uv.b[3] = v_blk[3];

            float k_val = unpack_code_val(k_blk + 4, qs_len, tid, bits, uk.f);
            float v_val = unpack_code_val(v_blk + 4, qs_len, tid, bits, uv.f);

            // Wave-shuffle reduction: each wave folds its 32 lanes with shfl
            // (no barrier), one partial per (row, wave) lands in LDS, and every
            // thread sums the <= 8 partials after ONE barrier. The LDS tree
            // this replaces cost log2(head_dim) barriers per key.
            for (int r = 0; r < rg; ++r) {
                if (t > q_hi_base + r0 + r) continue; // past this row's causal limit
                float part = q_val[r] * k_val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) part += __shfl_xor(part, off);
                if (lane == 0) red[r * n_waves + wave] = part;
            }
            __syncthreads();
            for (int r = 0; r < rg; ++r) {
                if (t > q_hi_base + r0 + r) continue;
                float dot = 0.0f;
                for (int w_idx = 0; w_idx < n_waves; ++w_idx) dot += red[r * n_waves + w_idx];
                float score = dot * inv_sqrt_d;
                float m_new = fmaxf(m_acc[r], score);
                float corr = (l_acc[r] > 0.0f) ? expf(m_acc[r] - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_acc[r] = l_acc[r] * corr + p;
                o_val[r] = o_val[r] * corr + p * v_val;
                m_acc[r] = m_new;
            }
            __syncthreads(); // red[] is reused by the next key
        }

        for (int r = 0; r < rg; ++r) {
            o_rot[tid] = (l_acc[r] > 0.0f) ? (o_val[r] / l_acc[r]) : 0.0f;
            // ONE final inverse FWHT-D per row: V accumulated in the rotated basis.
            fwht_lds(o_rot, head_dim, tid);
            out[((size_t)(r0 + r) * num_heads + h) * head_dim + tid] = o_rot[tid];
        }
    }
}
"#;

/// KVQ-2 production launcher: invoke `grim_kvq_lloyd_flash_decode` on `dev` for
/// `bits ∈ {4, 5, 6}` and `head_dim ∈ {64, 128, 256}`.
#[cfg(feature = "rocm")]
pub fn launch_kvq_lloyd_flash_decode_rocm(
    dev: &crate::RocmDevice,
    q_ptr: *const std::ffi::c_void,
    k_ptr: *const std::ffi::c_void,
    v_ptr: *const std::ffi::c_void,
    out_ptr: *mut std::ffi::c_void,
    total_kv: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    bits: u32,
    rows: u32,
    stream: *mut std::ffi::c_void,
) -> grim_tensor::Result<()> {
    // Hold the device across the JIT lookup, module load and launch. The code
    // object is per-arch (gfx1201 vs gfx1200) and `jit_compile_or_cache` drops
    // its own guard before returning, so without this the module is loaded
    // against whatever GPU is ambient in a multi-device process and
    // `hipModuleLoad` fails with 209 (hipErrorNoBinaryForGpu).
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    let (hsaco_path, lowered) = dev.jit_compile_or_cache(
        KERNEL_SOURCE,
        "grim_kvq_lloyd_flash_decode",
        None,
    )?;
    let hsaco_c = std::ffi::CString::new(hsaco_path.to_string_lossy().as_ref())
        .map_err(|e| grim_tensor::Error::Backend(format!("hsaco path: {e}")))?;
    let name_c = std::ffi::CString::new(lowered.as_str())
        .map_err(|e| grim_tensor::Error::Backend(format!("kernel name: {e}")))?;
    let mut module: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut func: *mut std::ffi::c_void = std::ptr::null_mut();
    let rc = unsafe { crate::device::handles::hipModuleLoad(&mut module, hsaco_c.as_ptr()) };
    if rc != 0 {
        return Err(grim_tensor::Error::Backend(format!(
            "hipModuleLoad(kvq_lloyd) failed: {rc}"
        )));
    }
    let rc = unsafe {
        crate::device::handles::hipModuleGetFunction(&mut func, module, name_c.as_ptr())
    };
    if rc != 0 {
        let _ = unsafe { crate::device::handles::hipModuleUnload(module) };
        return Err(grim_tensor::Error::Backend(format!(
            "hipModuleGetFunction(kvq_lloyd) failed: {rc}"
        )));
    }

    // Device-side total_kv scalar so the kernel signature stays 100% graph-capturable.
    let mut total_dev: *mut std::ffi::c_void = std::ptr::null_mut();
    let rc = unsafe { crate::device::handles::hipMalloc(&mut total_dev, 4) };
    if rc != 0 {
        let _ = unsafe { crate::device::handles::hipModuleUnload(module) };
        return Err(grim_tensor::Error::Backend(format!(
            "hipMalloc(total_dev) failed: {rc}"
        )));
    }
    let _ = unsafe {
        crate::device::handles::hipMemcpy(
            total_dev,
            (&total_kv as *const u32).cast(),
            4,
            crate::device::handles::HipMemcpyKind::HostToDevice,
        )
    };

    let scale: f32 = 1.0 / (head_dim as f32).sqrt();
    // This launch bypasses launch_compute_kernel (raw hipModuleLaunchKernel),
    // so the route counter would never see the KVQ arm without this line.
    crate::device::compute::kernel_infra::record_kernel_route("grim_kvq_lloyd_flash_decode");
    let mut args: [*mut std::ffi::c_void; 11] = [
        (&q_ptr as *const _ as *mut std::ffi::c_void),
        (&k_ptr as *const _ as *mut std::ffi::c_void),
        (&v_ptr as *const _ as *mut std::ffi::c_void),
        (&out_ptr as *const _ as *mut std::ffi::c_void),
        (&total_dev as *const _ as *mut std::ffi::c_void),
        (&num_heads as *const u32 as *mut std::ffi::c_void),
        (&num_kv_heads as *const u32 as *mut std::ffi::c_void),
        (&head_dim as *const u32 as *mut std::ffi::c_void),
        (&bits as *const u32 as *mut std::ffi::c_void),
        (&scale as *const f32 as *mut std::ffi::c_void),
        (&rows as *const u32 as *mut std::ffi::c_void),
    ];
    let launch_rc = unsafe {
        crate::device::handles::hipModuleLaunchKernel(
            func,
            num_heads,
            1,
            1,
            head_dim,
            1,
            1,
            0,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let _ = unsafe { crate::device::handles::hipStreamSynchronize(stream) };
    let _ = unsafe { crate::device::handles::hipFree(total_dev) };
    let _ = unsafe { crate::device::handles::hipModuleUnload(module) };
    if launch_rc != 0 {
        return Err(grim_tensor::Error::Backend(format!(
            "hipModuleLaunchKernel(grim_kvq_lloyd_flash_decode) failed: {launch_rc}"
        )));
    }
    Ok(())
}

/// Pack dense f32 KV rows into a KVQ Lloyd arena.
///
/// One block per (token row, kv head). `src_off` is in f32 ELEMENTS of the
/// dense `[rows, nkv*head_dim]` source and `dst_off` in BYTES of the packed
/// arena; both are folded into the pointers here, so the kernel itself only
/// deals with dense strides. Called once for K and once for V.
#[allow(clippy::too_many_arguments)]
pub fn launch_kvq_lloyd_pack_rows(
    dev: &crate::RocmDevice,
    src: &dyn grim_tensor::BackendStorage,
    src_off: usize,
    dst: &dyn grim_tensor::BackendStorage,
    dst_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    bits: usize,
) -> Result<*mut std::ffi::c_void, grim_tensor::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let src_s = src.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        grim_tensor::Error::Backend("kvq_pack_rows: src must be RocmStorage".into())
    })?;
    if src_s.dtype.arith != ArithType::F32 {
        return Err(grim_tensor::Error::Backend(
            "kvq_pack_rows: src must be F32".into(),
        ));
    }
    let dst_s = dst.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        grim_tensor::Error::Backend("kvq_pack_rows: dst must be RocmStorage".into())
    })?;
    if dst_s.dtype.arith != ArithType::U8 {
        return Err(grim_tensor::Error::Backend(
            "kvq_pack_rows: dst must be U8".into(),
        ));
    }
    // UNIT: f32 source offset is in elements (4 bytes), arena offset in bytes.
    let mut sptr = src_s
        .device_ptr
        .ok_or_else(|| grim_tensor::Error::Backend("kvq_pack_rows: src has no device ptr".into()))?
        + (src_off as u64) * 4;
    let mut dptr = dst_s
        .device_ptr
        .ok_or_else(|| grim_tensor::Error::Backend("kvq_pack_rows: dst has no device ptr".into()))?
        + dst_off as u64;
    let mut n_rows_i = n_rows as i32;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let mut bits_i = bits as i32;
    let grid = crate::HipDim3::new((n_rows * nkv_heads) as u32, 1, 1);
    let block = crate::HipDim3::new(head_dim as u32, 1, 1);
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    dev.launch_compute_kernel(
        "grim_kvq_lloyd_pack_f32",
        grid,
        block,
        &mut [
            crate::arg(&mut sptr),
            crate::arg(&mut dptr),
            crate::arg(&mut n_rows_i),
            crate::arg(&mut stride_i),
            crate::arg(&mut nkv_i),
            crate::arg(&mut hd_i),
            crate::arg(&mut bits_i),
        ],
    )
}
