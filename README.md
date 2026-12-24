# Grim

Grim is a pure-Rust neural network inference and fine-tuning engine supporting language models, state-space models, vision encoders, audio encoders, and diffusion architectures across CPU, ROCm, CUDA, Vulkan, and Metal backends.

## Problem Solved and Target Audience

Grim provides execution and fine-tuning of neural network models without reliance on C/C++ runtime dependencies or vendor-locked frameworks. It targets machine learning researchers, systems software developers, and platform engineers who require configurable inference serving, continuous batching, and local adapter fine-tuning.

## Prerequisites

- **Rust toolchain**: Edition 2024, version 1.86.0 or higher (`rustup update 1.86.0`)
- **System C compiler / LLVM**: `clang` and `llvm-dev` (required for ROCm JIT kernel compilation)
- **ROCm runtime**: `libhipblas.so` and `librocblas.so` (required for AMD GPU execution)
- **CUDA toolkit**: Version 11.8 or higher (optional, for NVIDIA GPU support)
- **Vulkan SDK**: Optional, for Vulkan compute execution
- **macOS SDK**: Metal framework (optional, for Apple Silicon GPU execution)

**Hardware support status.** RDNA4 (gfx1200/gfx1201) is the primary, measured
target: performance claims in this repository come from those cards. RDNA3
(gfx11) kernels compile and dispatch but have not been measured on hardware.
CUDA, Vulkan, and Metal are compatibility backends; the CPU backend is the
reference oracle. Check your setup with `grim doctor` before loading a model.

## Quick Start

```bash
# 1. Build (artifact: target/release/grim-cli; install it as `grim` per
#    docs/howto/install-grim.md: cp target/release/grim-cli /usr/local/bin/grim)
git clone https://github.com/sydonayrex/grim.git
cd grim
cargo build --release

# 2. Check your GPU is visible before loading anything
./target/release/grim-cli doctor

# 3. Get a model (pull from the registry, or point at a local GGUF path)
./target/release/grim-cli pull llama3

# 4. Serve the OpenAI-compatible API
./target/release/grim-cli serve --port 8080
```

Then chat over HTTP:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"llama3","messages":[{"role":"user","content":"Hello, world!"}]}'
```

Local GGUF files in the working directory or `models/` resolve by filename, so
`--model models/MyModel-Q4_K_M.gguf` works without a registry pull. Run the test
suite with `cargo test --workspace` (CPU tier; GPU tests are env-gated, see
`crates/grim-backend-rocm/tests/README.md`).

## Workspace Map

| Crate | Scope |
|---|---|
| [`grim-tensor`](crates/grim-tensor/README.md) | Core tensor structures, shape handling, data types (including AWQ, CompressedTensors W8A8 Int8/Fp8, W4A16, GPTQ, MXFP4), and device storage traits. |
| [`grim-graph`](crates/grim-graph/README.md) | Computation graph representation and subgraph optimization passes. |
| [`grim-backend-cpu`](crates/grim-backend-cpu/README.md) | CPU compute backend using SIMD vector primitives and scalar execution fallback. |
| [`grim-backend-rocm`](crates/grim-backend-rocm/README.md) | AMD ROCm/HIP primary GPU backend with JIT kernel compilation, rocBLAS integration, Charon grouped fused MoE kernels (AWQ, W8A8, MXFP4, IQK), and fused dequant-GEMMs. |
| [`grim-backend-cuda`](crates/grim-backend-cuda/README.md) | NVIDIA CUDA compatibility backend using cuBLAS and CUDA runtime APIs. |
| [`grim-backend-vulkan`](crates/grim-backend-vulkan/README.md) | Vulkan compute backend executing SPIR-V compute pipelines. |
| [`grim-backend-metal`](crates/grim-backend-metal/README.md) | Apple Metal compute backend using Metal Performance Shaders and MSL shaders. |
| [`grim-nn`](crates/grim-nn/README.md) | Neural network layer building blocks, expert bank partitioning, and weight loader traits. |
| [`grim-core`](crates/grim-core/README.md) | Core model traits, session execution, error definitions, and sampler interfaces. |
| [`grim-models/transformer`](crates/grim-models/transformer/README.md) | Dense transformer model family implementations (LLaMA, Mistral, Qwen). |
| [`grim-models/mamba`](crates/grim-models/mamba/README.md) | Mamba and Mamba2 state-space model architecture implementations. |
| [`grim-models/vision`](crates/grim-models/vision/README.md) | Vision transformer and CLIP patch encoder architecture implementations. |
| [`grim-models/audio`](crates/grim-models/audio/README.md) | Whisper audio encoder and decoder model architecture implementations. |
| [`grim-models/diffusion`](crates/grim-models/diffusion/README.md) | UNet and DDIM/Euler diffusion sampling pipeline implementations. |
| [`grim-format`](crates/grim-format/README.md) | GGUF reader and writer, safetensors parser, native AWQ provider, and native `.grim` metadata I/O. |
| [`grim-quant`](crates/grim-quant/README.md) | Weight quantization schemes (AWQ, Q8_0, Q4_K, Q5_K, NF4, FP8, MXFP, W8A8, WNA16) and calibration routines. |
| [`grim-memory`](crates/grim-memory/README.md) | Paged KV cache allocator, prefix caching index, and SSM state pools. |
| [`grim-scheduler`](crates/grim-scheduler/README.md) | Continuous batching scheduler with admission control and priority queues. |
| [`grim-engine`](crates/grim-engine/README.md) | Top-level execution orchestrator linking model, memory, scheduler, and backends. |
| [`grim-server`](crates/grim-server/README.md) | Axum HTTP server delivering OpenAI-compatible and Ollama-compatible REST APIs. |
| [`grim-cli`](crates/grim-cli/README.md) | Command-line interface entry points for serving, inference, testing, and administration. |
| [`grim-speculative`](crates/grim-speculative/README.md) | Speculative decoding execution algorithms including draft models and n-gram heads. |
| [`grim-kvquant`](crates/grim-kvquant/README.md) | KV cache compression and quantization algorithms. |
| [`grim-plugin`](crates/grim-plugin/README.md) | WASM plugin runtime sandbox and dynamic library loader. |
| [`grim-kvtransport`](crates/grim-kvtransport/README.md) | Tiered KV cache transfer between GPU VRAM, system RAM, and NVMe storage. |
| [`grim-disagg`](crates/grim-disagg/README.md) | Disaggregated serving split for separate prefill and decode execution clusters. |
| [`grim-autograd`](crates/grim-autograd/README.md) | Reverse-mode automatic differentiation engine for parameter-efficient fine-tuning. |
| [`grim-garage`](crates/grim-garage/README.md) | Embedded web dashboard backend for monitoring training and engine status. |
| [`grim-constrain`](crates/grim-constrain/README.md) | Grammar-based and schema-constrained token masking and sampling for JSON and structured generation. |

## Top-Level Directories

| Directory / File | Description |
|---|---|
| `crates/` | Workspace crate source implementations. |
| `dist/` | Distribution installation scripts and systemd service configuration files. |
| `docs/` | Technical documentation: architecture, configuration, CLI reference, howtos, benchmark records. |
| `mutants.toml` | Mutation testing configuration file for `cargo-mutants`. |
| `plugins/` | Native and WebAssembly plugin artifacts. |
| `third-party/` | Vendor-patched third-party dependency source crates. |

## Dashboards & Web UI

Grim provides built-in, local-first web dashboards for real-time inference telemetry and local adapter training.

### Grim Engine Server Dashboard (`grim-server`)

The `grim-server` crate serves an OpenAI- and Ollama-compatible REST API accompanied by a live multi-GPU telemetry dashboard at `http://127.0.0.1:11434/` (or custom configured port). It monitors generation speed, time-to-first-token, inter-token latency, speculative acceptance rates, per-GPU VRAM usage, paged KV cache saturation, and admission queue states in real time.

![Grim Server Live Dashboard](docs/assets/server_dashboard.png)

### Grim's Garage Training Control Room (`grim-garage`)

`grim-garage` provides a browser-based training and quantization control center at `http://127.0.0.1:8741`. It supports hardware-aware autotuning, QLoRA fine-tuning, quantization repack workflows (including RDNA 4 Raven FP8 and RDNA 5 Jay MXFP4), dataset tokenization inspection, and multi-GPU FSDP orchestration.

![Grim's Garage Training Dashboard](docs/assets/garage_dashboard.png)

## Documentation Links

- [Onboarding Guide](docs/onboarding.md)
- [Architecture Overview](docs/architecture.md)
- [CLI Reference](docs/cli.md)
- [Configuration Reference](docs/configuration.md)
- [Data Model Reference](docs/data-model.md)
- [External Integrations](docs/integrations.md)
- [Observability Reference](docs/observability.md)
- [Troubleshooting Guide](docs/troubleshooting.md)
- [Glossary](docs/glossary.md)
- [Release and Deployment](docs/release.md)
- [How-To: Install Grim](docs/howto/install-grim.md)
- [How-To: Run Inference](docs/howto/run-inference.md)
- [How-To: Download Model](docs/howto/download-model.md)
- [How-To: Convert Model](docs/howto/convert-model.md)
- [How-To: Train Adapter](docs/howto/train-adapter.md)
