//! Decode-shaped F16 GEMM HIP kernel (WI 2.4.4-2, Rust-centric rewrite). [see: `ck_tile`, `src/device/ck_gemm.cpp`, `hipcc`, `KERNEL_SOURCE`]

extern crate alloc;

/// HIP source for `grim_decode_gemm_f16`. [see: `COMPUTE_KERNEL_SOURCE`, `extern "C" __global__`, `hipModuleGetFunction`, `RocmDevice`]
pub const KERNEL_SOURCE: &str = r#"
extern "C" __global__ void grim_decode_gemm_f16(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    _Float16* __restrict__ C,
    int M, int N, int K,
    int stride_a, int stride_b, int stride_c)
{
    // Decode-shape F16 GEMM: C[M,N] = A[M,K] @ B[N,K]^T (SPEED-ROC-16 contract:
    // B is the natural weight [N, K] row-major, stride_b = K), f32 accumulate,
    // F16 out. Simple, correct, single-buffer implementation.
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;

    const int row = idx / N;
    const int col = idx % N;

    const _Float16* a_row = A + row * stride_a;
    const _Float16* b_col = B + col * stride_b;
    float acc = 0.0f;

    for (int k = 0; k < K; ++k) {
        float a_val = (float)a_row[k];
        float b_val = (float)b_col[k];
        acc += a_val * b_val;
    }

    C[row * stride_c + col] = (_Float16)acc;
}

extern "C" __global__ void grim_decode_gemm_f16_f32(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    int stride_a, int stride_b, int stride_c)
{
    // Same scalar decode GEMM as grim_decode_gemm_f16, but writes f32 C - the
    // universal fallback for F16 x F16 -> F32 on arches without a WMMA tile.
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;

    const int row = idx / N;
    const int col = idx % N;

    const _Float16* a_row = A + row * stride_a;
    const _Float16* b_col = B + col * stride_b;
    float acc = 0.0f;

    for (int k = 0; k < K; ++k) {
        acc += (float)a_row[k] * (float)b_col[k];
    }

    C[row * stride_c + col] = acc;
}
"#;

#[cfg(test)]
mod self_tests {
    use super::*;

    #[test]
    fn source_contains_kernel_entry_and_decoding_constants() {
        assert!(
            KERNEL_SOURCE.contains("extern \"C\" __global__ void grim_decode_gemm_f16"),
            "Decode GEMM kernel entry must be JIT-discoverable by name"
        );
        // The kernel signature must use _Float16 (the ABI-compatible f16 type
        assert!(
            KERNEL_SOURCE.contains("_Float16"),
            "kernel must use _Float16 type"
        );
        // The kernel must do a K-loop dot-product accumulation in f32.
        assert!(
            KERNEL_SOURCE.contains("float acc = 0.0f"),
            "must accumulate in f32"
        );
        assert!(
            KERNEL_SOURCE.contains("for (int k = 0; k < K"),
            "must loop over K"
        );
        // The f32-output twin is the non-WMMA fallback for F16 x F16 -> F32.
        assert!(
            KERNEL_SOURCE.contains("extern \"C\" __global__ void grim_decode_gemm_f16_f32"),
            "the f32-output fallback entry must be JIT-discoverable by name"
        );
    }
}
