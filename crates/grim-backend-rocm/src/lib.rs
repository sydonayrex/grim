//! ROCm backend for Grim — primary GPU target per architecture §4.
#![deny(dead_code)]
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::not_unsafe_ptr_arg_deref
)]
//! Replicates core architectural design concepts from the `rocm-rs` library ecosystem: - Safe RAII allocation handles (Drop-on-scope, zero leaks) mimicking `DeviceMemoryExt`.
//! - Modular FFI layer designed for drop-in bindings to AMD's rocBLAS and HIP runtime.

pub use grim_tensor::Shape;
use grim_tensor::dtype::{DType, QuantProvenance};
pub use grim_tensor::error::Error;
pub use grim_tensor::error::Result;

pub use device::attention::{
    QSA_DEVICE_SELECT_MAX_SEQ_LEN, launch_ghost_raven_qsa_append_pool_devlen,
    launch_ghost_raven_qsa_block_topk_devlen, launch_ghost_raven_qsa_index_score_devlen,
    launch_ghost_raven_qsa_norm_rope_q, launch_qsa_topk_select,
};
pub use grim_tensor::Storage as DTypeStorage;
pub use grim_tensor::backend::{BackendDevice, ComputeHandle};
pub use grim_tensor::{
    ArithType, AttentionOps, AutogradOps, BackendStorage, CollectiveOps, CoreTensorOps,
    ElementwiseOps, FusionOps, GraphCaptureOps, MemoryOps, OptimizerOps, QuantOps, RecurrentOps,
    SamplingOps,
};
pub use std::ffi::c_void;
pub use std::sync::Arc;

// ----- Crate-wide module declarations --------------------------- Per spec: lib.rs holds the cross-cutting re-export surface plus sub-module decls.
// Each sub-module owns its own implementation.

#[cfg(target_vendor = "apple")]
pub(crate) mod apple_dl;
pub mod autotune;
pub mod cu_mask;
pub mod decode_capture;
pub mod decode_graph_buffers;
pub mod device;
pub mod fsdp;
pub mod fusion;
pub mod gptq_kernel;
pub mod graph_capture;
pub mod kernels;
pub mod memory;
pub use device::compute::kernel_infra::trace_capture_state;
pub use memory::storage::{capture_scratch_arm, capture_scratch_disarm};
#[cfg(feature = "multi-gpu-kernel")]
pub mod multi_gpu_launch;
pub mod p2p_route;

pub mod peer_access;
pub mod peer_collective;
pub mod perf_gate;
pub mod precision_ab;
pub mod quantization;
pub mod rccl;
pub mod rocm_detect;
pub mod scythe2_placement;
pub mod scythe_task_descriptors;
pub mod task_graph;
pub mod task_graph_exec;
pub use crate::scythe_task_descriptors::{
    MoETaskDescriptor, MoeQuantMode, ScytheTaskDescriptor, moe_quant_mode,
};
pub mod speculative;
pub mod trace;
pub mod wait_mode;

/// SCYTHE-2 WI-2: capability profiler re-export.
pub use device::capability_profiler::{
    CAPABILITY_EPOCH, CapabilityProfiler, bump_epoch, compute_utilization, current_epoch,
    free_device_memory, vram_info, vram_info_detailed,
};
pub use device::moe_hybrid_exec::{
    AstrumMoeResidencyConfig, AstrumMoeResidencyState, MoeGraphSyncFlag, MoeHybridExecutionPlan,
    MoeHybridExecutor,
};
pub use device::util::{
    arm_rocm_watchdog, disarm_rocm_watchdog, ensure_rocm_watchdog_started,
    notify_model_loading_bytes, report_rocm_progress, watchdog_armed,
};

// S4: the dispatch route counter. Re-exported at the crate root because the T2
// journey tests that consume it live in `tests/`, and an integration test can
// only reach `pub` items on the crate root -- `device::compute::kernel_infra` is
// `pub` all the way down, so without this the counter would be unreachable from
// exactly the place it exists to serve.
pub use device::compute::gemm_launchers::BLASLT_ROUTE;
pub use device::compute::kernel_infra::{
    kernel_route_snapshot, kernel_times_snapshot, record_kernel_route, reset_kernel_route_counters,
    rocm_kernel_route_counter,
};

// ----- Crate-root re-exports ------------------------------------ Existing callers (lib_internal_tests.rs + external crates) see
// these names without needing to know which sub-module they live in.

pub use crate::device::handles::{
    HIP_DEVICE_ATTRIBUTE_COHERENT_DEVICE_ALLOC, HIP_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
    HIP_DEVICE_ATTRIBUTE_WARP_SIZE, HIP_MEM_ADVISE_SET_ACCESSED_BY,
    HIP_MEM_ADVISE_SET_COARSE_GRAIN, HIP_MEM_ADVISE_SET_PREFERRED_LOCATION,
    HIP_MEM_ADVISE_SET_READ_MOSTLY, HIP_MEM_ADVISE_UNSET_ACCESSED_BY,
    HIP_MEM_ADVISE_UNSET_COARSE_GRAIN, HIP_MEM_ADVISE_UNSET_PREFERRED_LOCATION,
    HIP_MEM_ADVISE_UNSET_READ_MOSTLY, HipDim3, HipErrorT, HipGraphKernelNodeParams,
    HipGraphMemcpyNodeParams, HipMemcpyKind, HiprtcProgram, RocmDeviceProps, RocmHandle,
    WavefrontSize, hipDeviceGetAttribute, hipDeviceSynchronize, hipErrorNotReady, hipEventCreate,
    hipEventDestroy, hipEventElapsedTime, hipEventRecord, hipEventSynchronize, hipFree,
    hipFreeAsync, hipGetDeviceCount, hipGetDeviceProperties, hipGraphAddKernelNode, hipGraphCreate,
    hipGraphDestroy, hipGraphExecDestroy, hipGraphExecKernelNodeSetParams,
    hipGraphExtendFromGlobalStream, hipGraphGetKernelNodes, hipGraphGetNodes, hipGraphInstantiate,
    hipGraphLaunch, hipGraphUpload, hipHostFree, hipHostMalloc, hipMalloc, hipMallocManaged,
    hipMemAdvise, hipMemGetInfo, hipMemPrefetchAsync, hipMemcpy, hipMemcpyAsync, hipMemset,
    hipMemsetAsync, hipModuleGetFunction, hipModuleLaunchKernel, hipModuleLoad, hipModuleUnload,
    hipSetDevice, hipStreamBeginCapture, hipStreamCreate, hipStreamCreateWithFlags,
    hipStreamDestroy, hipStreamEndCapture, hipStreamQuery, hipStreamSynchronize,
    hipStreamWaitEvent, hipSuccess, hiprtcAddNameExpression, hiprtcCompileProgram,
    hiprtcCreateProgram, hiprtcDestroyProgram, hiprtcGetCode, hiprtcGetCodeSize,
    hiprtcGetErrorString, hiprtcGetLoweredName, hiprtcGetProgramLog, hiprtcGetProgramLogSize,
};

pub use crate::device::blaslt::{
    BlasLtProbe, BlasLtSelection, blaslt_prefill_enabled, launch_col_major_to_row_major,
    matmul_col_major_f32, probe_blaslt, select_blaslt_candidate,
};
pub use crate::device::rocblas::{
    ROCBLAS_GEMM_FLAGS_NONE,
    RocblasAtomicsMode,
    RocblasHandle,
    RocblasInt,
    RocblasOperation,
    Rocblstatus,
    arith_to_compute_dtype,
    arith_to_rocblas_dtype,
    rocblas_atomics_allowed,
    rocblas_atomics_not_allowed,
    rocblas_create_handle,
    rocblas_datatype,
    rocblas_destroy_handle,
    rocblas_gemm_algo,
    rocblas_gemm_ex,
    rocblas_gemm_flags,
    rocblas_gemm_strided_batched_ex,
    rocblas_get_atomics_mode,
    rocblas_set_atomics_mode,
    rocblas_set_stream,
    rocblas_sgemm,
    rocblas_status_success,
    // gemm-tuning dispatch helper - picks the right `algo` enum from a non-zero
    // `solution_index` lookup table entry, falling back to `rocblas_gemm_algo::standard` for `solution_index == 0`.
    select_gemm_algo,
};

pub use crate::device::layout::{
    KvLayout, WavefrontTiledLayout, WeightLayout, align_quantized_tensor_for_rocm_gemm,
    align_tensor_for_rocm_gemm, attention_min_bpw, enforce_attention_precision,
    is_attention_projection, kv_from_block_major, kv_to_block_major, resolve_weight_layout,
    select_kv_layout,
};

pub use crate::device::gemm_tuning::{GemmTileConfig, lookup_gemm_config, lookup_solution_index};

// Prism/Bonsai FWHT-1024 Hadamard transform (Task 4 consumes this path).
pub use crate::device::hadamard_launch::launch_fwht_signed;

pub use crate::graph_capture::{CapturedGraph, HipGraphExecutor, hip_graph_launch};

pub use crate::gptq_kernel::wavefront_size_for_gcn;

pub use crate::kernels::compute_kernels::OTHER_KERNEL_SOURCE;
pub use crate::kernels::fused_linear_ce::FUSED_LINEAR_CE_KERNEL_SOURCE;
pub use crate::kernels::jit_cache::HsacoKernelCache;
pub use crate::kernels::qkv_attention::{kv_arena_format, kv_f16_enabled};
pub use crate::kernels::source_asm::compute_kernel_source;

pub use crate::device::compute::{FusedGateUpQ4KWeights, FusedGateUpWeights, FusedQkvWeights};
pub use crate::memory::allocator::RocmCachingAllocator;
pub use crate::memory::hugepage::HugePagePinnedBuffer;
pub use crate::memory::pinned::RocmPinnedBuffer;
pub use crate::memory::storage::RocmStorage;
pub use crate::memory::storage::{
    blocking_d2h_count, copy_ledger_snapshot, reset_blocking_d2h_count,
};
pub use crate::memory::view::RocmStorageView;

pub use crate::device::helpers::{
    check_hip, hip_stream_synchronize, hip_stream_synchronize_after_copy, jit_compile_hsaco,
    memcpy_with_xnack_fallback, upload_device_buffer,
};
pub use crate::device::probe::{
    probe_host_gpu, probe_rebar_host_writable, probe_system_rocm, probe_xnack,
};

pub use crate::device::util::{
    DeviceGuard, ROCM_COMPUTE_BLOCK, arg, as_rocm, detect_gpu_arch, dev_ptr, dtype_byte_size,
    dtype_f32, gpu_require_enabled, gpu_target_arch, gpu_target_flag, gpu_test_enabled,
    gpu_test_lock, linear_launch, prefill_in_flight, raw_set_device, require_gpu_device,
    set_prefill_in_flight, skip_unless_arch, take_gpu_test_lock_logged, warp_rows_launch,
};
pub use crate::peer_access::{enable_peer_access, enumerate_devices, p2p_memcpy_async};

/// Save autotune cache for all enumerated ROCm devices.
/// Safe to call on shutdown; logs warnings rather than panicking.
///
/// ```rust,no_run
/// use grim_backend_rocm::save_all_autotune_caches;
///
/// fn on_shutdown() {
///     save_all_autotune_caches();
/// }
/// ```
pub fn save_all_autotune_caches() {
    let count = enumerate_devices().unwrap_or(0);
    for ord in 0..count {
        if let Ok(dev) = RocmDevice::try_new(ord) {
            if let Err(e) = dev.save_default_autotune_cache() {
                eprintln!("[grim-backend-rocm] Failed saving autotune cache for device {ord}: {e}");
            }
        }
    }
}

// ROCmDevice itself: large struct + every impl lives in `device::roc_device`.
// Re-exported here so existing callers can keep using `RocmDevice::new(...)` etc.
#[cfg(feature = "training")]
pub use crate::device::roc_device::CharonBackwardResult;
pub use crate::device::roc_device::{
    FUSED_BACKWARD_DISPATCH_STATS, FUSED_FORWARD_DISPATCH_STATS, RocmDevice,
};

pub use crate::decode_graph_buffers::DecodeGraph as FullDecodeGraph;
pub use crate::decode_graph_buffers::{
    DecodeGraphBuffers, EagerKvSource, KV_ARENA_BITS_K6V4, KV_ARENA_BITS_K8V4, KV_ARENA_BITS_Q8_1,
    KV_ARENA_BITS_WHITECROW, check_layer_topology, decode_graph_enabled, launch_attention,
    launch_attention_ring, launch_qkv_gemv, launch_qkv_gemv_ring, write_embedding_to_buffer,
    write_embeddings_to_buffer_batch,
};
#[cfg(any(test, feature = "gpu-test-shims"))]
pub use crate::device::parallel_comm::{
    CommBackendType, HostStagingRing, ParallelCommunicator, ParallelTopology,
};
pub use crate::graph_capture::{
    DecodeBatchBucket, DecodeBucketGraphPool, DecodeGraph, DecodeGraphKey, GraphCaptureManager,
};
pub use crate::rccl::{RcclAllReduce, RocmMultiNodeGroup};

pub use fusion::{
    DecodeGemmConfig, FusedDequantGemmConfig, HipKernelLaunch, KvDequantAttentionConfig,
    KvQuantFormat, QkvAttentionFusionConfig, RmsNormMatMulFusionConfig, SplitKGemmConfig,
    WmmaGemmConfig, concat_qkv_weights, hipDim3,
};

pub use kernels::qkv_attention::{
    BlockTableEntry,
    KvArenaFormat,
    KvCacheQuantFormat,
    KvRingPolicy,
    build_k8v4_quest_minmax,
    f16_kv_explicitly_disabled,
    launch_bump_i32,
    launch_bump_i32_slots,
    launch_bump_i32_slots_signed,
    launch_clamp_layer_total,
    launch_kv_append,
    launch_kv_append_batch,
    launch_kv_append_i4,
    launch_kv_append_i8,
    launch_kv_append_k6,
    launch_kv_append_q41,
    launch_kv_append_q81,
    launch_kv_append_whitecrow,
    launch_kv_gather_f32,
    launch_kv_gather_k8v4,
    launch_kv_gather_q81,
    launch_kv_quantize_rows_i2,
    launch_kv_quantize_rows_i4,
    launch_kv_quantize_rows_i8,
    launch_kv_quantize_rows_k6,
    launch_kv_quantize_rows_q41,
    launch_kv_quantize_rows_q81,
    launch_kv_quantize_rows_whitecrow,
    launch_paged_attention,
    launch_paged_attention_quant,
    launch_paged_attention_quant_split,
    launch_qkv_attention_dev,
    launch_qkv_attention_dev_batch,
    // CR lane: re-exported so grim-models-transformer's decode_graph.rs (another
    // lane's in-flight call) resolves; the function itself is in qkv_attention.rs.
    launch_qkv_attention_dev_batch_gated,
    launch_qkv_attention_dev_batch_i4,
    launch_qkv_attention_dev_batch_i8,
    launch_qkv_attention_dev_batch_k6v4,
    launch_qkv_attention_dev_batch_k8v4,
    launch_qkv_attention_dev_batch_q81,
    launch_qkv_attention_dev_batch_whitecrow,
    launch_qkv_attention_dev_batch_whitecrow_split,
    launch_qkv_attention_wmma,
    launch_qsa_index_score,
    launch_qsa_index_score_rows,
    launch_qsa_prefill_gather_attend,
    launch_qsa_prefill_gather_attend_k8v4,
    launch_rope_append_whitecrow_k,
    launch_tree_attention,
    parse_f16_kv_env,
    parse_kv_arena_env,
};
pub use kernels::tile_picker::run_install_tune;

/// WI-X3: GPU-native stochastic sampling (`grim_sample_logits_stochastic`, defined in `kernels::device_sampler`).
/// Single-block JIT kernel applying temperature scaling, top-k and top-p filtering entirely on device, then drawing.
pub use crate::kernels::device_sampler::{
    DEVICE_REPEAT_PENALTY_SOURCE, DEVICE_SAMPLER_KERNEL_SOURCE, MAX_DEVICE_SAMPLER_VOCAB,
    PinnedLogitsBuf, apply_repeat_penalty_on_device, apply_repeat_penalty_on_device_stream,
    sample_logits_on_device, sample_logits_on_device_at, sample_logits_on_device_storage_at,
    sample_logits_on_device_storage_penalty_at, sample_logits_on_device_with_penalty,
    sample_logits_on_device_with_penalty_at, sample_logits_on_device_with_penalty_at_stream,
    storage_device_span,
};

pub use quantization::QuantMode;

/// WI-2: arch-gate helpers re-exported so callers outside `grim-backend-rocm` (e.g.
/// `grim-cli::doctor`) can classify a `WeightFormat` against detected hardware without reimplementing the capability table.
pub use quantization::{arch_capability, gcn_arch, resolve_quant_mode};

/// WI-2: coarse-grained arch bin, re-exported so callers outside `grim-backend-rocm` (e.g.
/// `grim-cli::doctor`) can classify a model against detected hardware without reaching into the `quantization` module.
pub use quantization::GcnArch;

#[cfg(test)]
mod lib_internal_tests;

// WI-M3: context-correctness gates for the multi-GPU HIP context-drift
// fault (gguf_multigpu_context_plan.md). Device-gated; needs >=2 GPUs.
#[cfg(test)]
mod context_drift_tests;
