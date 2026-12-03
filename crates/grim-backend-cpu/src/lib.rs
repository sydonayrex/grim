//! CPU reference backend: host buffers, SIMD GEMM, scalar fallback routines.

pub mod cache;
pub mod canonical_attn;
pub mod dequant_gemm;
pub mod deterministic_rng;
pub mod device;
pub mod gemv;
pub mod graph_capture;
pub mod hardware_spec;
pub mod moe_dispatch;
pub mod perf_gate;
/// SIMD GEMM kernel (AVX2/SSE on x86_64).
pub mod simd_gemm;
pub mod storage;
/// Strict-mode primitives for [`grim_core::DeterminismMode::Strict`] (§5.8).
pub mod strict_kernels;
pub mod topology;

pub use cache::{CpuCacheKey, CpuKernelTier, DispatchCache};
pub use dequant_gemm::dequant_row;
pub use deterministic_rng::DeterministicRng;
pub use device::{CpuDevice, add_tensors, attn_logit_softcap, cpu_tensor, set_attn_logit_softcap};
pub use gemv::cpu_gemv;
pub use graph_capture::{CpuCapturedGraph, CpuGraphRegistry};
pub use hardware_spec::CpuHardwareSpec;
pub use moe_dispatch::{PersistentMoeWorkerPool, moe_cpu_partial_dispatch, moe_fused_dispatch};
pub use perf_gate::{BaselineEntry, BaselineTable, Measurement, PerfGate, Verdict};
pub use simd_gemm::{gemm_f32_lora_fused, gemm_f32_simd};
pub use storage::CpuStorage;
pub use topology::{CpuNumaPool, CpuNumaTopology};
