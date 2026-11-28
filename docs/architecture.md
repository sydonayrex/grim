# Architecture Overview

Grim is a pure-Rust neural network inference and fine-tuning engine supporting autoregressive language models, state-space models, vision encoders, audio encoders, and diffusion architectures across CPU, ROCm, CUDA, Vulkan, and Metal backends.

## Workspace Structure

The workspace is organized into five functional layers:

- **Foundation Layer** (`grim-tensor`, `grim-tensor-graph`, `grim-quant`, `grim-format`): Tensors, quantization codecs (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, FP8, MXFP4, AWQ, W8A8 Int8/FP8, WNA16, W4A16), and container file I/O (GGUF, SafeTensors, `.grim`, native AWQ).
- **Backend Layer** (`grim-backend-cpu`, `grim-backend-rocm`, `grim-backend-cuda`, `grim-backend-vulkan`, `grim-backend-metal`): Hardware execution engines, vendor runtime bindings, Charon fused grouped MoE kernels, and dequant GEMMs.
- **Model Layer** (`grim-nn`, `grim-models-transformer`, `grim-models-mamba`, `grim-models-vision`, `grim-models-audio`, `grim-models-diffusion`): Neural network building blocks, expert bank partitioning, weight loaders, and architecture implementations.
- **Runtime Layer** (`grim-core`, `grim-engine`, `grim-scheduler`, `grim-memory`, `grim-kvquant`, `grim-kvtransport`, `grim-autograd`, `grim-speculative`, `grim-constrain`): Inference orchestration, continuous batching, paged memory management, speculative execution, grammar-constrained decoding, and adapter autograd.
- **Service Layer** (`grim-server`, `grim-cli`, `grim-plugin`, `grim-disagg`, `grim-garage`): HTTP/REST API endpoints, command-line interface, WASM plugin sandbox, disaggregated serving, and training telemetry dashboard.

## Workspace Dependency Graph

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#2b2d42', 'edgeLabelBackground':'#ffffff', 'tertiaryColor': '#edf2f4'}}}%%
flowchart TD
    subgraph Foundation Layer
        tensor["grim-tensor"]
        graph["grim-tensor-graph"]
        quant["grim-quant"]
        format["grim-format"]
    end

    subgraph Backend Layer
        cpu["grim-backend-cpu"]
        rocm["grim-backend-rocm"]
        cuda["grim-backend-cuda"]
        vulkan["grim-backend-vulkan"]
        metal["grim-backend-metal"]
    end

    subgraph Model Layer
        nn["grim-nn"]
        transformer["grim-models-transformer"]
        mamba["grim-models-mamba"]
        vision["grim-models-vision"]
        audio["grim-models-audio"]
        diffusion["grim-models-diffusion"]
    end

    subgraph Runtime Layer
        core["grim-core"]
        engine["grim-engine"]
        scheduler["grim-scheduler"]
        memory["grim-memory"]
        kvquant["grim-kvquant"]
        kvtransport["grim-kvtransport"]
        autograd["grim-autograd"]
        speculative["grim-speculative"]
        constrain["grim-constrain"]
    end

    subgraph Service Layer
        server["grim-server"]
        cli["grim-cli"]
        plugin["grim-plugin"]
        disagg["grim-disagg"]
        garage["grim-garage"]
    end

    tensor --> quant
    tensor --> format
    tensor --> cpu
    tensor --> rocm
    tensor --> cuda
    tensor --> vulkan
    tensor --> metal

    format --> quant
    nn --> tensor
    nn --> transformer
    nn --> mamba
    nn --> vision
    nn --> audio
    nn --> diffusion

    core --> tensor
    core --> format
    memory --> core
    kvquant --> core
    kvtransport --> core
    constrain --> core
    constrain --> format

    engine --> core
    engine --> memory
    engine --> autograd
    engine --> speculative
    engine --> rocm
    engine --> cpu

    scheduler --> core
    scheduler --> memory

    server --> engine
    server --> scheduler
    server --> constrain
    server --> plugin

    cli --> engine
    cli --> server
    cli --> autograd
    cli --> format
    cli --> quant

    garage --> autograd
    disagg --> core

    classDef foundation fill:#2b2d42,stroke:#8d99ae,stroke-width:1px,color:#edf2f4;
    classDef backend fill:#1d3557,stroke:#457b9d,stroke-width:1px,color:#f1faee;
    classDef model fill:#4a4e69,stroke:#9a8c98,stroke-width:1px,color:#f2e9e4;
    classDef runtime fill:#3d5a80,stroke:#98c1d9,stroke-width:1px,color:#e0fbfc;
    classDef service fill:#d90429,stroke:#ef233c,stroke-width:1px,color:#ffffff;

    class tensor,graph,quant,format foundation;
    class cpu,rocm,cuda,vulkan,metal backend;
    class nn,transformer,mamba,vision,audio,diffusion model;
    class core,engine,scheduler,memory,kvquant,kvtransport,autograd,speculative,constrain runtime;
    class server,cli,plugin,disagg,garage service;
```

## Key Types and Traits

### Data Flow Pipeline

1. **Model Ingestion** (`grim-format`): Reads GGUF, SafeTensors, or `.grim` files; exposes tensors via `TensorProvider`.
2. **Weight Instantiation** (`grim-nn`): Loads tensors into model layers using `WeightSource`.
3. **Execution Scheduling** (`grim-scheduler`): Coordinates request queues (waiting, running, swapped) and continuous batching.
4. **Token Generation** (`grim-engine` / `grim-speculative`): Computes forward passes, evaluates draft tokens, and updates KV cache states.
5. **Sampling & Constraint** (`grim-core` / `grim-constrain`): Applies temperature, top-k/top-p, and FSM token masking for structured JSON outputs.
6. **API Delivery** (`grim-server` / `grim-cli`): Streams Server-Sent Events (SSE) or returns complete JSON responses.

### Core Abstractions

- **`BackendDevice`** (`grim-tensor`): Hardware-agnostic compute contract (dense matmul, quantized matmul, RMSNorm, RoPE, SiLU-Mul, softmax).
- **`BackendStorage`** (`grim-tensor`): Device-allocated memory buffer.
- **`ComputeHandle`** (`grim-tensor`): Asynchronous stream and event tracker.
- **`KvCache`** (`grim-core`): Key-value state cache abstraction.
- **`SessionT`** (`grim-core`): Request context tracking token history and PRNG state.
- **`Sampler`** (`grim-core`): Logit transformation and token selection interface.
- **`Tape`** (`grim-autograd`): Differentiable execution tape for parameter-efficient adapter fine-tuning.

## Backend Architecture

### Device Abstraction

Hardware devices are identified via the `Device` enum:

```rust
pub enum Device {
    Cpu,
    Rocm(usize),
    Cuda(usize),
    Vulkan,
    Metal(usize),
}
```

### Backend Implementations

- **`grim-backend-cpu`**: Host reference backend and the always-compiled portability floor (the other backends are feature-gated). Op coverage is declared through `BackendDevice::capabilities()`, not implied by compilation; the SIMD split is documented in its README (op kernels here, packed quantized GEMM kernels in `grim-quant`).
- **`grim-backend-rocm`**: Primary GPU backend with rocBLAS bindings, HIP runtime FFI, Wave32/Wave64 kernel specialization, and JIT kernel compilation.
- **`grim-hip-sys`**: The single HIP FFI boundary — vendored per-patch bindgen bindings (from tracel-ai/cubecl-hip, MIT OR Apache-2.0; see its PROVENANCE.md). Static-link by default (lib discovery via `build_rocm_detect.rs`, include!-ed without duplication); the `dynamic` feature swaps in runtime `libloading` resolution. `grim-backend-rocm/src/device/handles.rs` is the adapter layer keeping grim's loose `c_void`/`i32` convention over the typed bindgen signatures; no HIP symbol is declared anywhere else (except `hipGraphExtendFromGlobalStream`, absent from the 7.16 headers).
- **`grim-backend-cuda`**: NVIDIA GPU backend with cuBLAS GEMM dispatch and runtime PTX compilation.
- **`grim-backend-vulkan`**: Platform-portable compute shader backend dispatching SPIR-V pipelines.
- **`grim-backend-metal`**: Apple Silicon GPU backend using Metal Performance Shaders and MSL shaders.

## Backend Parity Contract

The ops traits (`CoreTensorOps` … `GraphCaptureOps`, bundled into `BackendDevice`) have default bodies for the methods a backend may legitimately skip. Those defaults are either a real implementation or `Err("... not implemented for this backend")`, so **compilation proves nothing about coverage** — a backend can satisfy the whole trait and still refuse half of it at runtime. That is exactly how the CPU backend sat at 58 of 96 usable ops with nothing recording the number, and how a Q4_K misroute survived two sessions behind a green suite whose only test compared a value against itself.

The contract is therefore:

1. **Declare.** Every backend overrides `BackendDevice::capabilities()` and returns the `CapabilitySet` it serves. The default reports `unknown`, which is deliberately distinct from "serves nothing" — an un-audited backend must not be mistaken for an empty one.
2. **Verify.** `grim-backend-tests::backend_capability_matrix` probes every `AttentionKind`, every `RecurrentKind`, the nine non-quant families and all 30 `QuantFormat` values, and asserts declared == observed. A probe calls the op with minimal dummy storage: an implemented op fails *shape validation*, an unimplemented one fails with `Error::Unimplemented` before it looks at the shapes. That difference is the discriminator.
3. **Refuse by name.** A backend that cannot serve an op returns an error naming the format, storage or width. Silent reinterpretation — decoding bytes under a scheme they were not packed with, or treating an unrecognised quant width as 4-bit — is a defect, not a fallback.
4. **Port the reference.** Every new ROCm kernel that is reachable through `BackendDevice` ships with a CPU reference and a case in `grim-backend-tests::cpu_rocm_op_parity`, which instantiates both backends and compares outputs on byte-identical inputs. This is what makes the CPU backend the correctness oracle rather than a second opinion. The obligation is scoped to the trait surface, not to the ~600 `__global__` kernels: most of those are arch-bound (WMMA/MFMA, VOP3 `dot4`, LDS tiling, hipBLASLt solution tables) or internal fusions with no trait entry point.
5. **Justify the tolerance.** One ladder, documented in `cpu_rocm_op_parity`: 1e-5 elementwise, 1e-4 attention, 1e-3 quantized. A case needing a looser number is a finding.

## Error Handling Conventions

The workspace uses `thiserror` for library error definitions:

- `grim-tensor::Error`: Tensor allocation, dimension mismatch, and backend execution errors.
- `grim-core::Error`: Engine session, KV cache, and configuration errors.
- `grim-format::Error`: File header corruption, missing tensors, and tokenizer errors.
- `grim-autograd::Error`: Gradient tape shape mismatches and optimizer numerical errors.

## Non-Obvious Design Decisions

1. **Self-Contained FSM Masking**: `grim-constrain` implements finite-state JSON parsing in pure Rust without external C grammar engines.
2. **Reverse-Mode Adapter Scoping**: `grim-autograd` only records operations that mutate trainable adapter weights, keeping base model parameters immutable in VRAM.
3. **Implicit Vulkan Layer Suppression**: `grim-backend-vulkan` suppresses display-compositor-dependent layers to avoid headless hangs in CI environments.
4. **Paged Memory Allocation**: `grim-memory` uses block tables and prefix hashing to eliminate memory fragmentation during long-context generation.
