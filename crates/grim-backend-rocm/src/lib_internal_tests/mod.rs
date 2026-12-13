//! Internal `lib.rs` unit tests, split by concern (Phase 4 of
//! plans/PLAN-monolithic-refactor-execution.md). Each submodule is `#[cfg(test)]`.

#[cfg(test)]
mod attention_precision_tests;
#[cfg(test)]
mod builtin_name_oracle_tests;
#[cfg(test)]
mod citycrow_dispatch_tests;
#[cfg(test)]
mod common;
#[cfg(test)]
mod device_lifecycle_tests;
#[cfg(test)]
mod elementwise_norm_tests;
#[cfg(test)]
#[cfg(test)]
mod fault_probe_tests;
#[cfg(test)]
mod fp8_gemv_hoist_tests;
#[cfg(test)]
mod gemm_matmul_tests;
#[cfg(test)]
mod iq1_kernel_bench_tests;
mod graph_capture_tests;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod memory_cache_tests;
#[cfg(test)]
mod native_epilogue_tests;
#[cfg(test)]
mod precision_ab_tests;
#[cfg(test)]
mod quant_kernel_compile_tests;
mod route_counter_tests;
#[cfg(test)]
mod w4a4_arch_gate_tests;
mod white_raven_launcher_tests;
#[cfg(test)]
mod white_raven_purity_tests;
