//! Device-side router top-k histogram for `Inkling2Loop` (C3).
//!
//! One atomic increment per routed slot into `hist[base + expert_id]`, so the
//! routing record is accumulated entirely on the device: no per-layer D2H, and
//! the launch stays a plain kernel on the active stream (legal under graph
//! capture). The host reads the histogram back once, at the end.

pub const KERNEL_SOURCE: &str = r#"
// ids: [n_ids] U32 expert ids (router top-k, flattened rows); hist: [layers*experts]
// U32; base = layer_idx * n_experts. Capture-safe: no sync, no host access.
extern "C" __global__ void grim_inkling2_route_hist(
    const unsigned int* __restrict__ ids,
    unsigned int* __restrict__ hist,
    int n_ids, int base)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_ids) return;
    atomicAdd(&hist[base + ids[j]], 1u);
}
"#;
