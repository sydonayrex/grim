//! CUDA device tests, split by concern (Phase 4 of plans/PLAN-monolithic-refactor-execution.md).

mod attention_parity_tests;
mod audit_regression_tests;
mod autograd_parity_tests;
mod collective_tests;
mod common;
mod device_basics_tests;
mod moe_dispatch_tests;
mod quantized_matmul_tests;
mod recurrent_parity_tests;
mod rope_kernel_tests;
mod sampling_parity_tests;
