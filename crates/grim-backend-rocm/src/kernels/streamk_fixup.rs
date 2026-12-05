//! Stream-K work decomposition and its deterministic fixup reduction.
//!
//! The flattened iteration space is `tile_id * k_iters + k`, assigned to CTAs
//! in contiguous runs so every CTA does the same amount of work within one
//! iteration. The schedule is the host-side decomposition only: it decides how
//! many segments the reduction consumes and where each segment starts.
//!
//! Determinism: the fixup reduces partials in ascending segment order, one
//! element at a time. Atomics are forbidden here - an atomic reduction makes
//! the float sum depend on CTA completion order, which is not reproducible
//! run-to-run.

/// A tile grid must hold at least this many tiles per CTA before Stream-K is
/// worth its extra reduction: below it the grid underfills the device.
pub const STREAMK_MIN_TILES_PER_CTA: u32 = 2;

/// One segment per CTA run: `(tile_id, k_begin)` where the run starts.
///
/// Runs are `ceil(total / ctas)` iterations long (the last one is shorter), so
/// no CTA exceeds its fair share by more than one iteration. Starts are
/// strictly increasing in the flattened space and together cover every
/// `(tile, k)` iteration exactly once.
pub fn streamk_schedule(total_tiles: u32, k_iters: u32, ctas: u32) -> Vec<(u32, u32)> {
    if total_tiles == 0 || k_iters == 0 || ctas == 0 {
        return Vec::new();
    }
    let total = total_tiles as u64 * k_iters as u64;
    let per = total.div_ceil(ctas as u64);
    let mut out = Vec::with_capacity(ctas as usize);
    let mut pos = 0u64;
    while pos < total {
        out.push(((pos / k_iters as u64) as u32, (pos % k_iters as u64) as u32));
        pos += per;
    }
    out
}

/// HIP source of the deterministic fixup reduction.
///
/// `partial` is `[splits][total]` in segment order; each element of `out` is
/// the sum of its column in ascending split order. The loop is fixed, so the
/// output is a pure function of the partials: two runs on the same input are
/// bitwise identical. No atomics.
pub const STREAMK_FIXUP_KERNEL_SOURCE: &str = r#"
extern "C" __global__ void grim_streamk_fixup_f32(
    const float* __restrict__ partial, // [splits][total]
    float* __restrict__ out,           // [total]
    int total, int splits)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float sum = 0.0f;
    // Fixed ascending order. Do not parallelise this across segments: a
    // workgroup-ordered or atomic sum would not be bitwise reproducible.
    for (int s = 0; s < splits; ++s) {
        sum += partial[(long long)s * total + idx];
    }
    out[idx] = sum;
}
"#;

/// Host reference for [`STREAMK_FIXUP_KERNEL_SOURCE`]: the exact loop the
/// kernel runs, used by the parity gate to compare bitwise.
pub fn streamk_fixup_reference_f32(partials: &[f32], total: usize, splits: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; total];
    for (idx, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for s in 0..splits as usize {
            sum += partials[s * total + idx];
        }
        *slot = sum;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_reduces_in_ascending_order() {
        // 1e16 absorbs the following 1.0 in f32; the reversed order does not.
        let partials = [1.0e16f32, 1.0, -1.0e16, 1.0];
        let forward = streamk_fixup_reference_f32(&partials, 1, 4);
        assert_eq!(forward[0], 1.0);
        let mut reversed = 0.0f32;
        for s in (0..4).rev() {
            reversed += partials[s];
        }
        assert_eq!(reversed, 0.0);
        assert_ne!(forward[0], reversed);
    }
}
