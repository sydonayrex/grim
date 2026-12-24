//! Grouped fp32 GEMV for the per-layer small projections (WS2a T2.7).
//!
//! The router / gate / alpha / beta / hc projections of a hybrid layer are all
//! skinny fp32 GEMVs (`n x k` weights, one activation row each). Launched one
//! by one they dominate the post-fusion launch mix; this kernel runs them as
//! one launch, one block-row per task and column tile.
//!
//! Exactness: every output element accumulates over `k` in the same serial
//! order a single GEMV launch uses (`acc += w[i] * x[i]`, i ascending), so the
//! grouped result is BITWISE equal to N individual launches - not merely
//! close. The CPU fake in `shared_moe.rs` pins that equality.
//!
//! Registration: this module must be declared in `src/kernels/mod.rs`
//! (`pub mod moe_grouped_run;`) and the launcher lives beside the other GEMM
//! launchers (`device/compute/gemm_launchers.rs`) - both files belong to WS1,
//! so this lane filed a contract request instead of editing them.

/// HIP-C source for `grim_fp32_gemv_grouped`.
///
/// Task descriptors are SoA arrays so the kernel reads them uniformly:
/// `task_n`/`task_k` give each GEMV's shape, and `task_wo`/`task_xo`/`task_yo`
/// are element offsets into the packed weight / activation / output buffers.
/// One block covers one `(task, column tile)`; each column is one thread, so a
/// task with `n <= blockDim.x` is a single block.
pub const KERNEL_SOURCE: &str = r#"
// w: packed [tasks][n][k] fp32; x: packed [tasks][k]; y: packed [tasks][n].
extern "C" __global__ void grim_fp32_gemv_grouped(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int* __restrict__ task_n,
    const int* __restrict__ task_k,
    const int* __restrict__ task_wo,
    const int* __restrict__ task_xo,
    const int* __restrict__ task_yo,
    int tasks)
{
    const int t = blockIdx.y;
    if (t >= tasks) return;
    const int n = task_n[t];
    const int k = task_k[t];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    const float* __restrict__ wt = w + task_wo[t] + (long)col * k;
    const float* __restrict__ xt = x + task_xo[t];
    float acc = 0.0f;
    // Same serial order as a single-task GEMV launch: bitwise-equal output.
    for (int i = 0; i < k; ++i) {
        acc += wt[i] * xt[i];
    }
    y[task_yo[t] + col] = acc;
}
"#;

/// Launch geometry for [`KERNEL_SOURCE`]: one block per `(task, column tile)`.
/// `block` is the column tile (a wave); grid is `(ceil(max_n / block), tasks)`.
pub fn grouped_gemv_launch(
    tasks: usize,
    max_n: usize,
    block: usize,
) -> ((usize, usize, usize), (usize, usize, usize)) {
    let block = block.max(1);
    let grid_x = max_n.div_ceil(block).max(1);
    ((grid_x, tasks.max(1), 1), (block, 1, 1))
}
