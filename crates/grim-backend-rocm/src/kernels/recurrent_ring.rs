//! Fork-safe `T`-slot device state ring for speculative/MTP recurrent verification.
//!
//! Targets:
//! - Target A (LFM2 ShortConv): `grim_short_conv1d_fused_step_ring` (separate
//!   `conv_state_in` and `conv_state_out` pointers).
//! - Target B (Qwen35 GDN/KDA): `grim_kda_gated_delta_rule_batched_ring`
//!   (separate `S_in` and `S_out` pointers).
//!
//! Multi-token verify (`T` draft tokens) writes step `t` from `ring[slot(t)]` to
//! `ring[slot(t + 1)]`. Accepting `k` tokens (`0 <= k <= T`) advances the
//! committed slot pointer in O(1) with zero D2D state copies; rejected suffixes
//! remain beyond the frontier and are overwritten by the next verify pass.

/// Pure-Rust `T`-slot device ring index manager (mirrors `ReplayRing<T>` semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceStateRing {
    /// Number of slots in the device ring (`>= max_draft_len + 1`).
    pub ring_slots: usize,
    /// Byte size of one state slot (`slot_elems * sizeof(f32)`).
    pub slot_bytes: usize,
    /// Index of the committed frontier slot (`0..ring_slots`).
    pub committed_slot: usize,
}

impl DeviceStateRing {
    pub fn new(ring_slots: usize, slot_bytes: usize) -> Self {
        Self {
            ring_slots: ring_slots.max(2),
            slot_bytes,
            committed_slot: 0,
        }
    }

    /// Total GPU buffer bytes required for all slots in this ring.
    pub fn total_bytes(&self) -> usize {
        self.ring_slots.saturating_mul(self.slot_bytes)
    }

    /// Byte offset of slot `slot_idx % ring_slots` within the ring buffer.
    pub fn slot_byte_offset(&self, slot_idx: usize) -> u64 {
        ((slot_idx % self.ring_slots) * self.slot_bytes) as u64
    }

    /// Slot index read by step `t` (`0..T`) during a speculative verify pass.
    pub fn read_slot_for_step(&self, step: usize) -> usize {
        (self.committed_slot + step) % self.ring_slots
    }

    /// Slot index written by step `t` (`0..T`) during a speculative verify pass.
    pub fn write_slot_for_step(&self, step: usize) -> usize {
        (self.committed_slot + step + 1) % self.ring_slots
    }

    /// O(1) commit of `accepted` tokens (`0 <= accepted < ring_slots`).
    /// Rejected draft slots remain past the frontier and are overwritten next pass.
    pub fn commit(&mut self, accepted: usize) {
        self.committed_slot = (self.committed_slot + accepted) % self.ring_slots;
    }

    /// VRAM-budget gate: require at least 2x headroom so tight-VRAM cards
    /// stay on `Qwen35LayerCacheSnapshot` fallback.
    pub fn fits_vram_budget(free_vram_bytes: usize, total_ring_bytes: usize) -> bool {
        free_vram_bytes >= total_ring_bytes.saturating_mul(2)
    }
}

/// Isolated HIP source for Target A (`grim_short_conv1d_fused_step_ring`) and
/// Target B (`grim_kda_gated_delta_rule_batched_ring`).
pub const RECURRENT_RING_SOURCE: &str = r#"
#include <hip/hip_runtime.h>

// Target A (LFM2 ShortConv): non-aliasing read/write slot sibling of
// `grim_short_conv1d_fused_step` (`compute_kernels.rs:2058`).
extern "C" __global__ void grim_short_conv1d_fused_step_ring(
    const float* __restrict__ proj,
    const float* __restrict__ weight,
    const float* __restrict__ conv_state_in,
    float* __restrict__ conv_state_out,
    float* __restrict__ y_out,
    int batch, int channels, int kernel_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;
    int b = idx / channels;
    int c = idx % channels;
    const float* row = proj + (long long)b * 3 * channels;

    float b_v = row[c];
    float c_v = row[channels + c];
    float x_v = row[2 * channels + c];
    float bx = b_v * x_v;

    int state_offset = (b * channels + c) * (kernel_size - 1);
    float sum = bx * weight[c * kernel_size + (kernel_size - 1)];
    for (int k = 0; k < kernel_size - 1; ++k) {
        sum += conv_state_in[state_offset + k] * weight[c * kernel_size + k];
    }
    y_out[idx] = sum * c_v;

    for (int k = 0; k < kernel_size - 2; ++k) {
        conv_state_out[state_offset + k] = conv_state_in[state_offset + k + 1];
    }
    if (kernel_size > 1) {
        conv_state_out[state_offset + kernel_size - 2] = bx;
    }
}

__device__ __forceinline__ float kda_ring_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Target B (Qwen35 GDN/KDA): non-aliasing read/write slot sibling of
// `grim_kda_gated_delta_rule_batched` (`compute_kernels.rs:2606`).
extern "C" __global__ void grim_kda_gated_delta_rule_batched_ring(
    const float* __restrict__ conv_out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ S_in,
    float* __restrict__ S_out,
    float* __restrict__ acc,
    int num_v, int num_k, int head_dim, float eps)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_v * head_dim) return;

    int h = idx / head_dim;
    int j = idx % head_dim;
    int k_head = (num_k > 0) ? (h % num_k) : 0;
    int key_dim = num_k * head_dim;

    const float* q_raw = conv_out + (long long)k_head * head_dim;
    const float* k_raw = conv_out + (long long)key_dim + (long long)k_head * head_dim;
    const float* v_raw = conv_out + (long long)(2 * key_dim) + (long long)h * head_dim;

    float a_in = alpha[h] + dt_bias[h];
    float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    float decay = expf(ssm_a[h] * sp);
    float beta_val = 1.0f / (1.0f + expf(-beta[h]));

    float kss = 0.0f, qss = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        float kk = kda_ring_silu(k_raw[i]);
        float qq = kda_ring_silu(q_raw[i]);
        kss += kk * kk;
        qss += qq * qq;
    }
    float kden = sqrtf(kss + eps);
    float qden = sqrtf(qss + eps);

    const float* s_row = S_in + ((long long)h * head_dim + j) * head_dim;
    float* s_row_out   = S_out + ((long long)h * head_dim + j) * head_dim;

    float pred = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        float kk = (kden > 0.0f) ? kda_ring_silu(k_raw[i]) / kden : kda_ring_silu(k_raw[i]);
        pred += kk * (decay * s_row[i]);
    }
    float delta = beta_val * (kda_ring_silu(v_raw[j]) - pred);

    float a = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        float kk = (kden > 0.0f) ? kda_ring_silu(k_raw[i]) / kden : kda_ring_silu(k_raw[i]);
        float qq = (qden > 0.0f) ? kda_ring_silu(q_raw[i]) / qden : kda_ring_silu(q_raw[i]);
        float s = decay * s_row[i] + kk * delta;
        s_row_out[i] = s;
        a += qq * s;
    }
    acc[idx] = a * rsqrtf((float)head_dim);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_state_ring_commit_and_rollback_invariants() {
        let mut ring = DeviceStateRing::new(8, 1024);
        assert_eq!(ring.read_slot_for_step(0), 0);
        assert_eq!(ring.write_slot_for_step(0), 1);
        assert_eq!(ring.read_slot_for_step(3), 3);
        assert_eq!(ring.write_slot_for_step(3), 4);
        // Accept 2 of 4 draft tokens -> committed_slot advances to 2 in O(1); slots 3..4 abandoned.
        ring.commit(2);
        assert_eq!(ring.committed_slot, 2);
        assert_eq!(ring.read_slot_for_step(0), 2);
        assert_eq!(ring.write_slot_for_step(0), 3);
        // Wrap-around check.
        ring.commit(7);
        assert_eq!(ring.committed_slot, 1);
        assert!(DeviceStateRing::fits_vram_budget(4 * 1024 * 1024, 1024 * 1024));
        assert!(!DeviceStateRing::fits_vram_budget(1024 * 1024, 1024 * 1024));
    }
}
