# grim-backend-cpu

## Purpose

`grim-backend-cpu` provides the host CPU compute backend and mathematical reference implementation for Grim. It executes tensor operations, fused activation kernels, host GEMV matrix-vector products for concurrent MoE expert offloading, and the packed quantized GEMMs that live in `grim-quant`.

The SIMD story is split across two crates, and the split matters when reasoning about performance:

- **This crate** carries the op implementations. Its only hand-written intrinsics are the AVX2 `gemm_f32_simd` / `gemm_f32_lora_fused` entry points in `simd_gemm.rs`, which are currently **not wired into any op**: `CoreTensorOps::matmul` goes through the scalar `gemm_b_transposed`, and `gemm_dispatch` (M=1 GEMV, then `matrixmultiply::sgemm`) is reached from `quantized_matmul` and the MoE dispatcher.
- **`grim-quant`** carries the real SIMD: `packed_gemm.rs` has AVX2 and NEON kernels for `gemm_q8_0_packed`, `gemm_q4k_packed`, `gemm_iq4nl_packed` and `gemm_iq3s_packed`.

There is no AVX-512 kernel in either crate yet. `CpuIsa` probes `avx512vl` / `avx512dq` / `avx512vnni` / `avx512bf16` (and `sve` on aarch64) so the Phase 3 dispatch table has the inputs it needs.

## Boundaries

`grim-backend-cpu` does **not**:
- Dispatch operations to GPU devices or accelerator hardware (delegated to `grim-backend-rocm`, `grim-backend-cuda`, etc.).
- Parse model container files from disk (delegated to `grim-format`).
- Manage continuous batching or paged KV cache allocation (delegated to `grim-scheduler` and `grim-memory`).

## Dependency Graph

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#2b2d42', 'edgeLabelBackground':'#ffffff', 'tertiaryColor': '#edf2f4'}}}%%
flowchart TD
    subgraph Sibling Dependents
        grim_engine["grim-engine"]
        grim_nn["grim-nn"]
        grim_models["grim-models/*"]
        grim_memory["grim-memory"]
    end

    subgraph Focal Node
        grim_backend_cpu["grim-backend-cpu"]
    end

    subgraph Workspace Dependencies
        grim_tensor["grim-tensor"]
        grim_format["grim-format"]
        grim_quant["grim-quant"]
    end

    subgraph External Dependencies
        thiserror["thiserror"]
        matrixmultiply["matrixmultiply (optional)"]
    end

    grim_engine --> grim_backend_cpu
    grim_nn --> grim_backend_cpu
    grim_models --> grim_backend_cpu
    grim_memory --> grim_backend_cpu

    grim_backend_cpu --> grim_tensor
    grim_backend_cpu --> grim_format
    grim_backend_cpu --> grim_quant
    grim_backend_cpu --> thiserror
    grim_backend_cpu -.-> matrixmultiply

    classDef focal fill:#d90429,stroke:#ef233c,stroke-width:2px,color:#ffffff;
    classDef workspace fill:#2b2d42,stroke:#8d99ae,stroke-width:1px,color:#edf2f4;
    classDef sibling fill:#4a4e69,stroke:#9a8c98,stroke-width:1px,color:#f2e9e4;
    classDef external fill:#1f2421,stroke:#495867,stroke-width:1px,color:#f0f3f4;

    class grim_backend_cpu focal;
    class grim_tensor,grim_format,grim_quant workspace;
    class grim_engine,grim_nn,grim_models,grim_memory sibling;
    class thiserror,matrixmultiply external;
```

## Public API Overview

Exposed from `src/lib.rs`:

```rust
/// Primary CPU device implementation of the BackendDevice trait.
pub struct CpuDevice {
    // ...
}

/// Host CPU memory tensor buffer.
pub struct CpuStorage {
    // ...
}

/// Fast CPU GEMV matrix-vector multiplication kernel for MoE offloading.
pub fn cpu_gemv(a: &[f32], x: &[f32], m: usize, n: usize) -> Result<Vec<f32>, Error>;

/// Helper constructing an in-memory CPU tensor with explicit shape.
pub fn cpu_tensor(data: Vec<f32>, shape: grim_tensor::Shape) -> grim_tensor::Tensor;
```

## Usage Example

```rust
use grim_backend_cpu::gemv::cpu_gemv;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Matrix A [2, 3], Vector x [3] -> Vector y [2]
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = vec![0.5, 1.0, 2.0];

    let y = cpu_gemv(&a, &x, 2, 3)?;
    assert_eq!(y, vec![8.5, 19.0]);
    Ok(())
}
```

## Use Cases

- Executing reference tensor mathematics on systems without discrete GPU accelerators.
- Computing offloaded MoE expert layers concurrently in host system RAM to overlap PCIe transfer latency.
- Strict deterministic mathematical verification and fuzz testing of quantization and dequantization kernels.

## Edge Cases, Limitations, and Quirks

1. **Matrix Size Contract**: `cpu_gemv` strictly validates `a.len() == m * n` and `x.len() == n`, returning an explicit error upon shape mismatches.
2. **SIMD Availability**: High-throughput matrix multiplication relies on the `oxiblas` feature (`matrixmultiply` crate). In pure scalar fallback mode, throughput is bandwidth- and ALU-bound.
3. **Capability surface is declared, not implied**: `CpuDevice::capabilities()` returns the `CapabilitySet` this backend actually serves. `grim-backend-tests::backend_capability_matrix` asserts the declaration matches observed behaviour, so the list cannot drift. Anything not declared refuses with an error naming the format or storage.
4. **Mutating copies require a unique destination**: `copy_slice_range` / `copy_bytes_into` / `delta_rule_decode` refuse a destination whose `Arc` buffer is shared, because they write through the allocation. Clone the storage first.
5. **`quantized_matmul` dispatches on `Storage` first**: a storage with no host decode (`Awq`, `GroupInt`, `WNA16`, `CompressedTensors*`, `W8A8Mxfp8`, `Unsupported`) fails by name rather than being reinterpreted under whatever `QuantFormat` was passed.

## Build Flags, Feature Flags, and Environment Variables

- `default`: Enables `oxiblas`.
- `oxiblas`: Pure-Rust SIMD-accelerated SGEMM/DGEMM without requiring C/Fortran compilers.
