//! Backend-agnostic trait surface and device capabilities.

use crate::dtype::{DType, QuantFormat, QuantProvenance};
use crate::error::Result;
use crate::shape::Shape;

/// Per-GPU live capability snapshot and performance metrics.
#[derive(Debug, Clone, Default)]
pub struct GpuCapability {
    /// Effective FP16 TFLOPS at this instant (may drop under throttle).
    pub tflops_fp16: f32,
    /// Effective FP8 TFLOPS — 0.0 if arch < RDNA 4 or un-measured.
    pub tflops_fp8: f32,
    /// Measured device-memory bandwidth in GB/s.
    ///
    /// Named for DRAM rather than HBM because consumer RDNA parts (gfx1200/gfx1201)
    /// carry GDDR6/GDDR7. The value is an achieved figure from a timed
    /// device-to-device copy, not a spec-sheet lookup.
    pub dram_bandwidth_gbps: f32,
    /// Free VRAM in bytes at the time of the last profiler sweep.
    pub vram_free_bytes: u64,
    /// Current thermal throttle fraction (0.0 = none, 1.0 = fully throttled).
    /// Sampled from `hipDeviceGetAttribute`/SMI at the profiler cadence.
    pub throttle_pct: f32,
    /// HIP ordinal of this GPU.
    pub ordinal: usize,
}

/// GPU inter-connect link type (PeerDirect, PCIe, or Host).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScytheLink {
    /// Direct peer DMA (xGMI / Instinct class).  Maps to `RouteLink::PeerDirect`.
    PeerDirect,
    /// Peer-enabled PCIe (consumer RDNA). Maps to `RouteLink::HostBounce` for
    /// large transfers but the controller may still choose it for latency.
    Pcie,
    /// No peer access; must bounce through host pinned memory.
    Host,
}

impl Default for ScytheLink {
    /// Conservative default: assume host-bounce until a probe confirms otherwise.
    fn default() -> Self {
        ScytheLink::Host
    }
}

/// Output of the C²PLR controller for one (layer, shape) pair.
/// A `ScythePlacement` is produced by `C2plrController::decide()` on a cache miss and then stored in `PlacementCache`.
#[derive(Debug, Clone)]
pub struct ScythePlacement {
    /// Which GPU ordinals participate in this layer's forward pass (vector r).
    /// May be a strict subset of all GPUs when some are off the critical path.
    pub ranks: Vec<usize>,
    /// Partition ratios p — parallel to `ranks`. Does NOT have to sum to 1.0:
    /// replicated layers (RMSNorm, RoPE) sum to K; offloaded layers sum to 1.
    pub partition: Vec<f32>,
    /// Route matrix q (flattened K×K, row-major).
    /// `routes[i * K + j]` is the link from rank i to rank j.
    pub routes: Vec<ScytheLink>,
}

/// A handle to an asynchronous compute operation.
/// CPU backends resolve immediately (`synchronize` returns `Ok(())`).
pub trait ComputeHandle: Send {
    fn synchronize(&self) -> Result<()>;
    fn is_ready(&self) -> bool;
}

/// A trivially-ready handle for synchronous backends.
#[derive(Debug)]
pub struct ReadyHandle;

impl ComputeHandle for ReadyHandle {
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
    fn is_ready(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct YaRNParams {
    pub factor: f32,
    pub original_max_pos: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub attention_factor: f32,
    /// Multiplier the RoPE kernel applies to the extrapolated (low-frequency)
    /// cos/sin — llama.cpp's `ggml_rope_ext` `attn_factor` argument.
    ///
    /// This is NOT the same number as `attention_factor`: llama.cpp splits them
    /// (`cparams.yarn_attn_factor` feeds the rope; the model builds a separate
    /// `mscale` for `kq_scale`), and for the Xing4.0 metadata they are
    /// RECIPROCALSM of each other (0.70626 vs 1.41589), so one field cannot
    /// carry both. `None` means "use `attention_factor`", which is every
    /// pre-existing checkpoint's behaviour and keeps them identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_mscale: Option<f32>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RopeConfig {
    pub dim: usize,
    pub base: f32,
    pub rotary_dim: usize,
    pub yarn: Option<YaRNParams>,
    /// Pairing convention for rotated pairs. `true` (default) = interleaved GPT-J style
    /// (x[2i], x[2i+1]) - matches the CPU reference implementation and the LFM2 family.
    #[serde(default = "default_true")]
    pub interleaved: bool,
}

fn default_true() -> bool {
    true
}

impl RopeConfig {
    pub fn new(dim: usize, base: f32) -> Self {
        Self {
            dim,
            base,
            rotary_dim: dim,
            yarn: None,
            interleaved: true,
        }
    }

    /// Whether this config deviates from plain full-rotary RoPE.
    /// Backends that only implement the legacy path use this to return `Err(Unimplemented)` rather than silently.
    pub fn is_plain(&self) -> bool {
        self.rotary_dim == self.dim && self.yarn.is_none()
    }
}

/// Unified memory-advice options matching `madvise` and `hipMemAdvise`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemAdvice {
    // OS-level hints (madvise equivalents)
    Sequential,
    Random,
    WillNeed,
    DontNeed,

    // ROCm/HIP unified-memory hints (hipMemAdvise equivalents)
    ReadMostly,
    PreferredLocation { device_id: u32 },
    AccessedBy { device_id: u32 },
    CoarseGrain,
    FineGrain,
}
/// Core tensor primitives every backend MUST implement: allocation, GEMM, elementwise
/// add/mul, activation/norm/softmax kernels, embedding gather, host upload, and memory advice.
pub trait CoreTensorOps {
    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>>;

    /// 2-D matmul. `a` is `(M, K)`; `b` is the natural weight `(N, K)`
    /// (out_features × in_features, the on-disk layout) and the implementation
    /// computes `C = A @ B^T`, returning `(M, N)`.
    /// SPEED-ROC-16: the contract was widened from `b = (K, N)` / `C = A @ B` so
    /// the ROCm WMMA decode path (`grim_wmma_gemm_b_transposed`) can be fed the
    /// un-transposed weight and avoid a silent layout mismatch.
    fn matmul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)>;

    /// 2-D matmul with explicit `solution_index` (passed through to rocBLAS).
    /// Default implementation falls back to `matmul` (solution_index = 0).
    fn matmul_with_solution(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
        solution_index: i32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = solution_index;
        self.matmul(a, b, out)
    }

    /// 2-D transpose: `[rows, cols] -> [cols, rows]`.
    /// Added for audit finding B5: `lora_accumulate` previously shipped its A/B operands through `to_cpu_vec_f32` + `from_cpu`.
    fn transpose_2d(
        &self,
        x: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        if x.shape().elem_count() != rows * cols {
            return Err(crate::error::Error::Shape(format!(
                "transpose_2d: storage holds {} elements, expected {rows}×{cols}",
                x.shape().elem_count()
            )));
        }
        let v = x.to_cpu_vec_f32()?;
        let mut out = vec![0.0f32; v.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = v[r * cols + c];
            }
        }
        let storage = self.from_cpu(&out, out_shape, x.dtype())?;
        Ok((storage, Box::new(ReadyHandle)))
    }

    /// Elementwise add of two equally-shaped tensors (with broadcast).
    fn add(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)>;

    /// Elementwise multiply.
    fn mul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)>;

    /// `y = silu(x) * gate` — for LLaMA-style swiglu, fold here for now.
    fn silu_mul(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)>;

    /// RMSNorm: `y = x * rsqrt(mean(x^2) + eps) * weight`.
    fn rms_norm(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)>;

    /// In-place RMSNorm: operates directly on `x` storage when supported, avoiding extra allocation.
    /// Default implementation falls back to `rms_norm`.
    fn rms_norm_inplace(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        let (_storage, handle) = self.rms_norm(x, weight, eps, out)?;
        Ok(handle)
    }

    /// Softmax along the last dim.
    fn softmax(
        &self,
        x: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)>;

    /// Embedding gather: `out[i] = weight[indices[i], :]`.
    /// `indices` is a host-side u32 vector of the same length as the leading dim of.
    ///
    /// Implementations must reject an out-of-range index rather than reading past
    /// the table: a bad token id otherwise faults, or silently returns another
    /// token's row.
    fn embedding(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)>;

    /// Embedding gather from a Q4_K block-quantized table: `out[i]` is row
    /// `indices[i]`, dequantized on the read.
    ///
    /// This exists so a large-vocabulary table can stay packed on device. A
    /// 248320 x 5120 table is 715 MB as Q4_K but 5.09 GB if dequantized to f32 —
    /// a 7.1x blowup, plus a transient host buffer of the same size during the
    /// dequant. Gathering one row at a time is O(dim) instead of O(vocab * dim).
    ///
    /// `weight` must be the raw packed bytes of a quantized embedding table;
    /// the backend picks the decoder from the storage's own scheme. `out` is
    /// `[n, dim]` f32. The row width must be a whole number of that scheme's
    /// super-blocks so every row is block-aligned.
    ///
    /// Named for the CAPABILITY, not one format. This was `embedding_q4k`, and
    /// a table in any other scheme silently fell back to a full f32
    /// materialization at load — 5,085,593,600 B against 407,244,800 B packed
    /// for Qwen3.8-27B's [248320, 5120] IQ2_S table. That 4.74 GiB stranded on
    /// a 17.1 GB card is what exhausted VRAM and failed the first module load.
    /// A backend advertises a format by accepting it here, not by having a
    /// method named after it.
    ///
    /// `Unimplemented` by default; backends without an on-device decoder for
    /// the table's scheme should fall back to dequantizing once on the host.
    fn embedding_packed(
        &self,
        _weight: &dyn BackendStorage,
        _indices: &[u32],
        _out: &Shape,
        _dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "embedding_packed not implemented for this backend".into(),
        ))
    }

    /// Copy a slice of F32 values from host memory to the device storage.
    /// `from_cpu` is the established workspace-wide device-API name ("construct this backend's storage from host data"); renaming.
    #[allow(clippy::wrong_self_convention)]
    fn from_cpu(
        &self,
        data: &[f32],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>>;

    /// Provide hints about memory usage/advice patterns to the device/system.
    /// Maps to OS-level `madvise` or backend-specific APIs like `hipMemAdvise`.
    fn advise(&self, storage: &dyn BackendStorage, advice: MemAdvice) -> Result<()>;
}

/// Scalar and binary elementwise ops plus device reductions.
/// All methods have defaults (mostly `Err(Unimplemented)`; reductions fall back to the host).
pub trait ElementwiseOps {
    /// Per-row vector scale: `out[r, c] = scale[r] * x[r, c]`.
    ///
    /// The device-resident primitive for per-token gating. `scale` is a rank-1
    /// `[rows]` vector broadcast down each row of a `[rows, cols]` matrix — the
    /// shape every gated residual / MoE-router scale needs, and the operation
    /// that would otherwise force a D2H of the full activation to build a
    /// `mul_scalar` chain on the host.
    ///
    /// `rows * cols` must equal `x`'s element count. Backends that cannot do
    /// this leave the `Unimplemented` default, which callers treat as
    /// "use the documented host fallback".
    fn row_scale(
        &self,
        x: &dyn BackendStorage,
        scale: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, scale, rows, cols, out_shape);
        Err(crate::error::Error::Unimplemented(
            "row_scale not implemented for this backend".into(),
        ))
    }

    /// Contiguous row slice: reads rows `[start_row, start_row + rows)` of a
    /// row-major `[total_rows, cols]` tensor into a fresh `[rows, cols]` tensor.
    ///
    /// The device-side addressing primitive for per-head / per-stream
    /// sub-blocks. It exists so arch code can address a sub-block of a device
    /// tensor without pulling the whole tensor to the host; row ranges are
    /// chosen stream-major so the slice is always contiguous.
    fn narrow_rows(
        &self,
        x: &dyn BackendStorage,
        start_row: usize,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, start_row, rows, cols, out_shape);
        Err(crate::error::Error::Unimplemented(
            "narrow_rows not implemented for this backend".into(),
        ))
    }

    /// Column-range read: `out[r, c] = x[r, total_cols + start + c]`.
    ///
    /// The strided counterpart to [`Self::narrow_rows`], for addressing a
    /// sub-block that is contiguous within a row but not across rows — e.g. one
    /// hyper-connection stream inside a token-major `[seq, hc * hidden]` state.
    fn narrow_cols(
        &self,
        x: &dyn BackendStorage,
        total_cols: usize,
        start_col: usize,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, total_cols, start_col, rows, cols, out_shape);
        Err(crate::error::Error::Unimplemented(
            "narrow_cols not implemented for this backend".into(),
        ))
    }

    /// Column-range write: `dst[r * total_cols + start_col + c] = src[r * cols + c]`.
    fn write_cols(
        &self,
        dst: &mut dyn BackendStorage,
        total_cols: usize,
        start_col: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (dst, total_cols, start_col, src, rows, cols);
        Err(crate::error::Error::Unimplemented(
            "write_cols not implemented for this backend".into(),
        ))
    }

    /// Contiguous row write: copies `[rows, cols]` `src` into rows
    /// `[start_row, start_row + rows)` of the row-major `dst` tensor, in place.
    ///
    /// Takes `&mut` because a write is a mutation. Backends whose storage is
    /// immutably shared (the CPU backend's `Arc<Vec<f32>>`) leave this
    /// `Unimplemented`; they serve the same sub-block composition through their
    /// native in-place paths instead.
    fn write_rows(
        &self,
        dst: &mut dyn BackendStorage,
        start_row: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (dst, start_row, src, rows, cols);
        Err(crate::error::Error::Unimplemented(
            "write_rows not implemented for this backend".into(),
        ))
    }

    /// Elementwise multiply by a scalar broadcast: `out = x * scalar`.
    /// Used by autograd (`scale_backward`, LoRA grad scaling) and by the device-resident AdamW optimizer step to.
    fn mul_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, scalar, out_shape);
        Err(crate::error::Error::Unimplemented(
            "mul_scalar not implemented for this backend".into(),
        ))
    }

    /// Elementwise scalar addition: `out = x + scalar`.
    fn add_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, scalar, out_shape);
        Err(crate::error::Error::Unimplemented(
            "add_scalar not implemented for this backend".into(),
        ))
    }

    /// Elementwise scalar subtraction: `out = x - scalar`.
    fn sub_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, scalar, out_shape);
        Err(crate::error::Error::Unimplemented(
            "sub_scalar not implemented for this backend".into(),
        ))
    }

    /// Elementwise scalar division: `out = x / scalar`.
    /// Default decomposes into `mul_scalar(1/scalar)`: identical result for powers of two, up to 1 ulp otherwise.
    fn div_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        if scalar == 0.0 {
            return Err(crate::error::Error::Backend(
                "div_scalar: division by zero scalar".into(),
            ));
        }
        self.mul_scalar(x, 1.0 / scalar, out_shape)
    }

    /// Elementwise subtract: `out = a - b` (same shapes).
    /// Default returns `Err(Unimplemented)`; no host fallback exists because a naive fallback would round-trip both operands.
    fn sub(
        &self,
        _a: &dyn BackendStorage,
        _b: &dyn BackendStorage,
        _out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "sub not implemented for this backend".into(),
        ))
    }

    /// Sum of all elements as f32. Default is a host fallback
    /// (`to_cpu_vec_f32` + fold) - backends with a reduction kernel override this.
    fn reduce_sum(&self, x: &dyn BackendStorage) -> Result<f32> {
        let v = x.to_cpu_vec_f32()?;
        if v.is_empty() {
            return Err(crate::error::Error::Backend(
                "reduce_sum: empty tensor".into(),
            ));
        }
        Ok(v.iter().sum())
    }

    /// Maximum of all elements as f32. Default is a host fallback; NaN
    /// inputs lose the ordering comparison like `max_by` semantics.
    fn reduce_max(&self, x: &dyn BackendStorage) -> Result<f32> {
        let v = x.to_cpu_vec_f32()?;
        v.iter()
            .copied()
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .ok_or_else(|| crate::error::Error::Backend("reduce_max: empty tensor".into()))
    }

    /// Index of the maximum element. FIRST index wins ties and NaN is never
    /// selected, matching the M=1 greedy sampler (`argmax_first`): the draft
    /// head and the sampler must agree on ties, or MTP accepts a token that
    /// plain decode would never emit.
    fn argmax(&self, x: &dyn BackendStorage) -> Result<u32> {
        let v = x.to_cpu_vec_f32()?;
        if v.is_empty() {
            return Err(crate::error::Error::Backend("argmax: empty tensor".into()));
        }
        // NaN is skipped entirely (a NaN can neither be selected nor block a
        // later value); an all-NaN row falls back to index 0.
        let mut best: Option<(usize, f32)> = None;
        for (i, &val) in v.iter().enumerate() {
            if val.is_nan() {
                continue;
            }
            // strict `>`: the first maximum wins a tie
            match best {
                Some((_, bv)) if val <= bv => {}
                _ => best = Some((i, val)),
            }
        }
        Ok(best.map(|(i, _)| i as u32).unwrap_or(0))
    }

    /// Elementwise square root: `out = sqrt(x)`.
    /// Used by the device-resident AdamW optimizer step to compute `sqrt(v_hat) + eps` without a host.
    fn sqrt(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, out_shape);
        Err(crate::error::Error::Unimplemented(
            "sqrt not implemented for this backend".into(),
        ))
    }

    /// Elementwise reciprocal: `out = 1.0 / x`.
    /// Used by the device-resident AdamW optimizer step to compute `1.0 / (sqrt(v_hat) + eps)` without.
    fn recip(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, out_shape);
        Err(crate::error::Error::Unimplemented(
            "recip not implemented for this backend".into(),
        ))
    }
}

/// On-device sampling from logits storage.
pub trait SamplingOps {
    /// Stochastic or greedy on-device sampling (WI-X3).
    /// Samples token index directly from logits storage with temperature, top_p, top_k, seed.
    fn sample_on_device(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
    ) -> Result<u32> {
        let cpu_logits = logits.to_cpu_vec_f32()?;
        if cpu_logits.is_empty() {
            return Err(crate::error::Error::Backend(
                "sample_on_device: empty logits".into(),
            ));
        }
        if temperature <= 0.0 || (top_k == 1 && (top_p >= 1.0 || top_p <= 0.0)) {
            // Greedy argmax (len > 1 guaranteed by the empty check above, so this
            // cannot fail - and NaN logits lose the max_by ordering deterministically instead of panicking).
            if let Some((max_idx, _)) = cpu_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            {
                return Ok(max_idx as u32);
            }
            return Err(crate::error::Error::Backend(
                "sample_on_device: empty logits".into(),
            ));
        }
        // Stochastic sample with temperature and top-k/top-p filtering
        let mut scaled: Vec<(usize, f32)> = cpu_logits
            .iter()
            .enumerate()
            .map(|(idx, &l)| (idx, l / temperature))
            .collect();
        scaled.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        if top_k > 0 && (top_k as usize) < scaled.len() {
            scaled.truncate(top_k as usize);
        }
        let max_logit = scaled[0].1;
        // All-(-inf) (or NaN) max would make `l - max` NaN and every probability NaN - sampling from NaN weights silently returns index 0.
        // Refuse instead.
        if !max_logit.is_finite() {
            return Err(crate::error::Error::Backend(format!(
                "sample_on_device: logits have non-finite maximum ({max_logit})"
            )));
        }
        let mut exp_sum = 0.0f32;
        let mut probs: Vec<(usize, f32)> = scaled
            .iter()
            .map(|&(idx, l)| {
                let p = (l - max_logit).exp();
                exp_sum += p;
                (idx, p)
            })
            .collect();
        for p in probs.iter_mut() {
            p.1 /= exp_sum.max(1e-12);
        }
        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cutoff = probs.len();
            for (i, &(_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum >= top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            probs.truncate(cutoff);
        }
        // Deterministic pseudo-random number from seed
        let mut state = seed.wrapping_add(0x9e3779b97f4a7c15);
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d049bb133111eb);
        let r = ((state ^ (state >> 31)) as f32) / (u64::MAX as f32);
        let mut cum = 0.0f32;
        for &(idx, p) in &probs {
            cum += p;
            if r <= cum {
                return Ok(idx as u32);
            }
        }
        Ok(probs.last().map(|&(idx, _)| idx as u32).unwrap_or(0))
    }

    /// B1 (PLAN-reduce-d2h-h2d): on-device sampling WITH repeat penalty.
    /// `history` holds already-generated token ids; entries `< vocab` with
    /// `repeat_penalty > 1.0` penalize those logits before sampling (same
    /// semantics as the CPU `apply_repeat_penalty`: dedup, `<0 ? *p : /p`).
    /// Default: explicit `Unimplemented` — backends opt in individually so a
    /// missing kernel can never silently sample WITHOUT the penalty. Callers
    /// must fall back to the CPU sampler on `Err`.
    fn sample_on_device_with_penalty(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
        repeat_penalty: f32,
        history: &[u32],
    ) -> Result<u32> {
        let _ = (
            logits,
            temperature,
            top_p,
            top_k,
            seed,
            repeat_penalty,
            history,
        );
        Err(crate::error::Error::Unimplemented(
            "sample_on_device_with_penalty not implemented for this backend".into(),
        ))
    }

    /// Speculative decoding rejection sampling (Task 10.6).
    #[allow(clippy::too_many_arguments)]
    fn speculative_rejection_sample(
        &self,
        _target_probs: &dyn BackendStorage,
        _draft_probs: &dyn BackendStorage,
        _draft_tokens: &dyn BackendStorage,
        _uniform_rands: &dyn BackendStorage,
        _accepted_tokens: &dyn BackendStorage,
        _accepted_lens: &dyn BackendStorage,
        _batch_size: usize,
        _num_draft_tokens: usize,
        _vocab_size: usize,
    ) -> Result<()> {
        Err(crate::error::Error::Unimplemented(
            "speculative_rejection_sample not implemented for this backend".into(),
        ))
    }

    /// Speculative decoding tree verification (Task 10.6).
    #[allow(clippy::too_many_arguments)]
    fn speculative_tree_verify(
        &self,
        _candidate_paths: &dyn BackendStorage,
        _target_logits: &dyn BackendStorage,
        _path_lens: &dyn BackendStorage,
        _best_path_idx: &dyn BackendStorage,
        _best_accepted_len: &dyn BackendStorage,
        _num_paths: usize,
        _max_path_len: usize,
        _vocab_size: usize,
    ) -> Result<()> {
        Err(crate::error::Error::Unimplemented(
            "speculative_tree_verify not implemented for this backend".into(),
        ))
    }
}

/// Attention kernel family: RoPE application, dense/ALiBi/paged/tree/
/// flash/cross/sage attention, dequantized-KV attention, and MLA.
/// KV-cache quantization formats for the paged attention path, backend-neutral.
///
/// Named `PagedKvQuantFormat` to stay distinct from the ROCm crate's
/// `fusion::KvQuantFormat`, which describes a different block-quant family
/// (Q8_0 / Q4K / Q4KHalf) for the non-paged KV kernels.
///
/// Values match the `quant_format` discriminants the paged attention kernel
/// switches on, so backends convert by cast rather than by a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum PagedKvQuantFormat {
    /// Symmetric per-tensor int8; the caller supplies the scale.
    Int8 = 0,
    /// W4A16 packed 4-bit nibbles; the caller supplies the scale.
    Int4 = 1,
    /// FP8 E4M3, one byte per element.
    Fp8E4M3 = 2,
    /// FP8 E5M2, one byte per element.
    Fp8E5M2 = 3,
    /// Plain FP4 E2M1 with a caller scale (no block scale).
    Fp4E2M1 = 4,
    /// MXFP4: E2M1 with an E8M0 scale per 32 values.
    MxFp4 = 5,
    /// MXFP8: E4M3 with an E8M0 scale per 32 values.
    MxFp8 = 6,
    /// NVFP4: E2M1 with an inline E4M3 block scale per 16 values.
    NvFp4 = 7,
    /// Nutcracker: E2M1 with an inline per-16 block scale whose low 2 bits are
    /// stolen as a special-value selector. Reads its scale from the buffer, so
    /// the caller's per-tensor scale is ignored.
    NutFp4 = 8,
    /// WhiteCrow: RDNA 3/4 native unsigned 4-bit group-128 OSTQuant layout
    /// (`[N, K/8]` qweight u32 LE, `[N, K/128]` bf16 scales, `[N, K/128]` u8 zeros).
    WhiteCrow = 9,
}

pub trait AttentionOps {
    /// Block-Quantized SageAttention: INT8/FP8 block-scaled attention for ultra-long context windows (>128k tokens).
    /// Default: falls back to plain f32 [`Self::qkv_attention`] - correct output, WRONG precision class for the.
    fn sage_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        eprintln!(
            "[grim-tensor] sage_attention: no native quantized-attention kernel on this \
             backend — falling back to plain f32 qkv_attention"
        );
        self.qkv_attention(
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            out_shape,
            None,
            None,
        )
    }

    /// Fused dequantized KV-attention (P1-WI-2).
    /// Runs online-softmax attention while dequantizing packed K/V caches on the fly.
    fn kv_dequant_attention(
        &self,
        _q: &dyn BackendStorage,
        _k_tensor: &dyn BackendStorage,
        _k_scales: &dyn BackendStorage,
        _v_tensor: &dyn BackendStorage,
        _v_scales: &dyn BackendStorage,
        _num_kv_heads: usize,
        _kv_seq_len: usize,
        _cache_offset: u32,
        _quant_bits: u32,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "kv_dequant_attention requires a GPU backend with a wired dequant-attention kernel (ROCm)".into(),
        ))
    }

    /// Rotary position embedding (RoPE) application on Q or K tensor.
    fn rope(
        &self,
        x: &dyn BackendStorage,
        positions: &[u32],
        cfg: &RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, positions, cfg, out_shape);
        Err(crate::error::Error::Unimplemented(
            "rope not implemented for this backend".into(),
        ))
    }

    /// Fused Re-RoPE (Position Retargeting): Un-rotate Key tensor from `old_positions`
    /// and re-rotate to `new_positions` in a single pass without re-prefill.
    fn rerope(
        &self,
        k: &dyn BackendStorage,
        old_positions: &[u32],
        new_positions: &[u32],
        cfg: &RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (k, old_positions, new_positions, cfg, out_shape);
        Err(crate::error::Error::Unimplemented(
            "rerope not implemented for this backend".into(),
        ))
    }

    /// MLA normalization and projection split on device.
    fn mla_q_kv_norm_split(
        &self,
        q_raw: &dyn BackendStorage,
        kv_raw: &dyn BackendStorage,
        q_norm_w: &dyn BackendStorage,
        kv_norm_w: &dyn BackendStorage,
        qk_nope_dim: usize,
        qk_rope_dim: usize,
        v_dim: usize,
        eps: f32,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let _ = (
            q_raw,
            kv_raw,
            q_norm_w,
            kv_norm_w,
            qk_nope_dim,
            qk_rope_dim,
            v_dim,
            eps,
        );
        Err(crate::error::Error::Unimplemented(
            "mla_q_kv_norm_split not implemented for this backend".into(),
        ))
    }

    /// Matrix-absorbed MLA decode (DeepSeek-family multi-latent attention).
    /// Contracts: - `q_absorbed`: `[1, num_heads, kv_lora_rank]` - query with `w_kc` absorbed (q_nope @ w_kcᵀ), post-RoPE.
    fn mla_absorbed_decode(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (
            w_uv_offset_words,
            w_uv_head_stride_words,
            q_absorbed,
            q_rope,
            kv_cache,
            w_uv,
            out,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            v_head_dim,
            seq_len,
        );
        Err(crate::error::Error::Unimplemented(
            "mla_absorbed_decode not implemented for this backend".into(),
        ))
    }

    /// [`Self::mla_absorbed_decode`] with a caller-supplied softmax scale.
    /// Xing4.0 folds a YaRN attention factor against the nope+rope width, so
    /// the kernel-default `1/sqrt(rank + rope_d)` is wrong for it; pre-scaling
    /// q instead needs an extra launch the HIP graph cannot issue inside the
    /// capture bracket. Both decode paths call THIS method with the same
    /// scale so they share one primitive.
    fn mla_absorbed_decode_scaled(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (
            q_absorbed,
            q_rope,
            kv_cache,
            w_uv,
            out,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            v_head_dim,
            seq_len,
            w_uv_offset_words,
            w_uv_head_stride_words,
            inv_sqrt_d,
        );
        Err(crate::error::Error::Unimplemented(
            "mla_absorbed_decode_scaled not implemented for this backend".into(),
        ))
    }

    /// Latent-absorbed MLA attention over a **query block** (`q_len` tokens) with
    /// causal masking — the prefill sibling of [`Self::mla_absorbed_decode`].
    ///
    /// `q_absorbed` is `[q_len, num_heads, kv_lora_rank]` (already multiplied by
    /// `W_UK`, and pre-scaled so the softmax denominator matches the model's
    /// `1/sqrt(qk_nope_head_dim + qk_rope_head_dim)`), `q_rope` is
    /// `[q_len, num_heads, qk_rope_dim]`, and `kv_cache` is
    /// `[kv_len, kv_lora_rank + qk_rope_dim]` packed latent rows.
    ///
    /// Query `qi` is at absolute cache position `q_abs_offset + qi` and attends to
    /// every cached position up to and including it.
    ///
    /// `out` receives the **normalized latent** `[q_len, num_heads, kv_lora_rank]`
    /// — the value up-projection `W_vc` is deliberately left to the caller so it
    /// runs as one batched GEMM across the whole query block rather than a
    /// `v_head_dim * kv_lora_rank` matmul per (query, head) block.
    fn mla_absorbed_prefill(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        out: &dyn BackendStorage,
        q_len: usize,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        q_abs_offset: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (
            q_absorbed,
            q_rope,
            kv_cache,
            out,
            q_len,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            q_abs_offset,
            kv_len,
            inv_sqrt_d,
        );
        Err(crate::error::Error::Unimplemented(
            "mla_absorbed_prefill not implemented for this backend".into(),
        ))
    }

    /// QKV attention calculation on device. Contracts: - `q`: `[seq_len, num_heads, head_dim]` (prefill) or `[1, num_heads, head_dim]` (decode) - `k`: `[kv_seq_len, num_kv_heads, head_dim]` contiguous KV-cache buffer - `v`: `[kv_seq_len, num_kv_heads, head_dim]` contiguous KV-cache buffer - `num_kv_heads`: real
    /// call-site parameter (GQA ratio = num_heads / num_kv_heads) - `kv_seq_len`: length of the K/V cache being attended to - `cache_offset`: absolute position of `q[0, *, *]` (for causal masking) - `window`: optional sliding window size (e.g.
    fn qkv_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
        out_max: Option<&dyn BackendStorage>,
        out_sum: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
            out_max,
            out_sum,
        );
        Err(crate::error::Error::Unimplemented(
            "qkv_attention not implemented for this backend".into(),
        ))
    }

    /// QKV attention with ALiBi position bias (baichuan/mpt/jais/gptneox class models).
    /// Same contract as [`BackendDevice::qkv_attention`], plus `alibi_slopes`: `[num_heads]` per-head slopes.
    fn qkv_attention_alibi(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        alibi_slopes: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            alibi_slopes,
            out_shape,
        );
        Err(crate::error::Error::Unimplemented(
            "qkv_attention_alibi not implemented for this backend".into(),
        ))
    }

    /// QKV attention over int8-quantized dense KV arenas (Phase-2 KV shrink).
    ///
    /// `k_codes`/`v_codes` are biased-u8 rows (`q+128`) with f32
    /// per-(row, kv_head) `k_scales`/`v_scales`; `q` stays f32. Same
    /// contract as [`Self::qkv_attention`] minus max/sum side outputs,
    /// alibi, and fused-O. Backends without an int8 reader return
    /// `Unimplemented` and callers fall back to the dense path.
    #[allow(clippy::too_many_arguments)]
    fn qkv_attention_i8(
        &self,
        _q: &dyn BackendStorage,
        _k_codes: &dyn BackendStorage,
        _k_scales: &dyn BackendStorage,
        _v_codes: &dyn BackendStorage,
        _v_scales: &dyn BackendStorage,
        _num_kv_heads: usize,
        _kv_seq_len: usize,
        _cache_offset: u32,
        _window: Option<usize>,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "qkv_attention_i8 not implemented for this backend".into(),
        ))
    }

    /// Phase 3 dense-arena attention: packed 4-bit nibbles + per-(row, kv_head) scales.
    #[allow(clippy::too_many_arguments)]
    fn qkv_attention_i4(
        &self,
        _q: &dyn BackendStorage,
        _k_codes: &dyn BackendStorage,
        _k_scales: &dyn BackendStorage,
        _v_codes: &dyn BackendStorage,
        _v_scales: &dyn BackendStorage,
        _num_kv_heads: usize,
        _kv_seq_len: usize,
        _cache_offset: u32,
        _window: Option<usize>,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "qkv_attention_i4 not implemented for this backend".into(),
        ))
    }

    /// WS-3A K2V4: dense-arena attention over a MIXED-WIDTH packed row — 2-bit
    /// keys (4 codes/byte) with 4-bit values (2 codes/byte), each side carrying
    /// its own per-(row, kv_head) scale. `qkv_attention_i4` is the `4/4` case;
    /// this exists because the two sides need different packing strides.
    #[allow(clippy::too_many_arguments)]
    fn qkv_attention_i2v4(
        &self,
        _q: &dyn BackendStorage,
        _k_codes: &dyn BackendStorage,
        _k_scales: &dyn BackendStorage,
        _v_codes: &dyn BackendStorage,
        _v_scales: &dyn BackendStorage,
        _num_kv_heads: usize,
        _kv_seq_len: usize,
        _cache_offset: u32,
        _window: Option<usize>,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "qkv_attention_i2v4 not implemented for this backend".into(),
        ))
    }

    /// WhiteCrow (u4 group-128) dense-arena attention. `k_arena`/`v_arena` are
    /// interleaved 67-byte blocks (64 B LE u4 nibbles + 2 B LE bf16 scale +
    /// 1 B u8 zero point) with the scale inline — there is NO scale sidecar,
    /// which is why this takes no `k_scales`/`v_scales`. Same contract as
    /// [`Self::qkv_attention_i4`] otherwise. head_dim must be a multiple of
    /// 128 (WhiteCrow groups align to head vectors) and <= 256. Backends
    /// without a WhiteCrow reader return `Unimplemented` and callers fall
    /// back to the dense path.
    #[allow(clippy::too_many_arguments)]
    fn qkv_attention_whitecrow(
        &self,
        _q: &dyn BackendStorage,
        _k_arena: &dyn BackendStorage,
        _v_arena: &dyn BackendStorage,
        _num_kv_heads: usize,
        _kv_seq_len: usize,
        _cache_offset: u32,
        _window: Option<usize>,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "qkv_attention_whitecrow not implemented for this backend".into(),
        ))
    }

    /// Paged (block-table) attention over a QUANTIZED KV cache.
    ///
    /// Distinct from [`Self::qkv_attention_paged`], whose kernel reads page rows
    /// as raw f32: handing it a packed page would reinterpret bytes rather than
    /// dequantize them. Backends that cannot dequantize on the read return
    /// `Unimplemented`, and callers should fall back to the dense path.
    #[allow(clippy::too_many_arguments)]
    fn qkv_attention_paged_quant(
        &self,
        _q: &dyn BackendStorage,
        _block_tables: &dyn BackendStorage,
        _k_pages: &dyn BackendStorage,
        _v_pages: &dyn BackendStorage,
        _num_kv_heads: usize,
        _max_blocks: usize,
        _page_size: usize,
        _kv_seq_len: usize,
        _cache_offset: u32,
        _out_shape: &Shape,
        _quant_format: PagedKvQuantFormat,
        _k_scale: f32,
        _v_scale: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "qkv_attention_paged_quant not implemented for this backend".into(),
        ))
    }

    /// Paged (block-table) attention for KV-cache-serving with paged memory.
    fn qkv_attention_paged(
        &self,
        q: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        k_pages: &dyn BackendStorage,
        v_pages: &dyn BackendStorage,
        num_kv_heads: usize,
        max_blocks: usize,
        page_size: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (
            q,
            block_tables,
            k_pages,
            v_pages,
            num_kv_heads,
            max_blocks,
            page_size,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
        );
        Err(crate::error::Error::Unimplemented(
            "qkv_attention_paged not implemented for this backend".into(),
        ))
    }

    /// Tree attention for Speculative Decoding (DSpark / Medusa).
    /// Dispatches a tree-attention kernel that verifies multiple draft positions against the target model's KV cache.
    fn tree_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        tree_parents: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (
            q,
            k,
            v,
            tree_parents,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            out_shape,
        );
        Err(crate::error::Error::Unimplemented(
            "tree_attention not implemented for this backend".into(),
        ))
    }

    /// FlashAttention (Phase 2 - mambo5.md Item 12).
    /// Online-softmax attention with causal mask and GQA head-sharing.
    fn flash_attention(
        &self,
        _q: &dyn BackendStorage,
        _k: &dyn BackendStorage,
        _v: &dyn BackendStorage,
        _num_heads: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _seq_len: usize,
        _causal: bool,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "flash_attention requires a GPU backend with a wired HIP kernel (ROCm)".into(),
        ))
    }

    /// Cross-attention for Whisper decoder (Phase 2 - mambo5.md Item 13).
    /// Encoder K/V projected once, reused across decoder steps.
    fn cross_attention(
        &self,
        _q: &dyn BackendStorage,
        _k: &dyn BackendStorage,
        _v: &dyn BackendStorage,
        _num_heads: usize,
        _head_dim: usize,
        _seq_len: usize,
        _kv_seq_len: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "cross_attention requires a GPU backend with a wired HIP kernel (ROCm)".into(),
        ))
    }
}

/// Fused epilogue/activation kernels that collapse multiple primitives
/// into one launch. Defaults decompose into core ops.
pub trait FusionOps: CoreTensorOps + QuantOps {
    /// Fused 3-in-1 SwiGLU activation + dynamic quantization: `y = silu(gate) * up`, dynamically computes block scale, and quantizes `y` to u8 bytes.
    /// Returns `(quantized_bytes_storage, scales_storage, compute_handle)`.
    fn silu_mul_quantize(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        format: crate::dtype::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let (y_unquant, handle) = self.silu_mul(gate, up, out_shape)?;
        let q_bytes = self.quantize(y_unquant.as_ref(), format)?;
        let scale_storage = self.zeros(&Shape::from_slice(&[1]), crate::dtype::DType::F32)?;
        Ok((q_bytes, scale_storage, handle))
    }

    /// Fused Add + RMSNorm: `res_out = x + residual`, `y_out = rms_norm(res_out, weight, eps)`.
    /// Returns `(y_out, res_out, compute_handle)`.
    fn fused_add_rms_norm(
        &self,
        x: &dyn BackendStorage,
        residual: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let (res_out, _) = self.add(x, residual, out_shape)?;
        let (y_out, handle) = self.rms_norm(res_out.as_ref(), weight, eps, out_shape)?;
        Ok((y_out, res_out, handle))
    }

    /// LFM2-style fused QKV projection: MXFP4 GEMM (`x @ W_qkv`) followed by per-head QK-Norm (separate `gamma_q` / `gamma_k`) + RoPE (YaRN-aware via `inv_freq` + `mscale`).
    /// Optional on backends; returns `Unimplemented` by default so only backends that wire a kernel override.
    fn fused_mxfp4_gemm_qk_norm_rope_kv(
        &self,
        x: &dyn BackendStorage,
        gamma_q: &dyn BackendStorage,
        gamma_k: &dyn BackendStorage,
        w_codes: &dyn BackendStorage,
        w_exps: &dyn BackendStorage,
        q_out: Option<&dyn BackendStorage>,
        k_cache: Option<&dyn BackendStorage>,
        v_cache: Option<&dyn BackendStorage>,
        out_all: Option<&dyn BackendStorage>,
        positions: Option<&dyn BackendStorage>,
        m: usize,
        k: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        inv_freq: Option<&dyn BackendStorage>,
        mscale: f32,
        eps: f32,
        max_seq_len: usize,
        rope_interleaved: bool,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (
            x,
            gamma_q,
            gamma_k,
            w_codes,
            w_exps,
            rope_interleaved,
            q_out,
            k_cache,
            v_cache,
            out_all,
            positions,
            m,
            k,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            inv_freq,
            mscale,
            eps,
            max_seq_len,
        );
        Err(crate::error::Error::Unimplemented(
            "fused_mxfp4_gemm_qk_norm_rope_kv not implemented for this backend".into(),
        ))
    }

    /// Broadcast a 1-D bias tensor `[out_dim]` into 2-D shape `[batch, out_dim]`.
    /// Contract: replicates the 1-D bias row `batch` times into `out_shape`.
    fn broadcast_bias(
        &self,
        bias: &dyn BackendStorage,
        batch: usize,
        out_dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (bias, batch, out_dim, out_shape);
        Err(crate::error::Error::Unimplemented(
            "broadcast_bias not implemented for this backend".into(),
        ))
    }

    /// In-place scale+bias epilogue on a `[batch, out_dim]` GEMM output.
    /// Contract: `out[i,j] = out[i,j] * a_scale[i] * b_scale[j] + bias[j]`, where `a_scale` (`[batch]`, per-token) and.
    fn scale_bias_epilogue(
        &self,
        out: &dyn BackendStorage,
        a_scale: Option<&dyn BackendStorage>,
        b_scale: Option<&dyn BackendStorage>,
        bias: Option<&dyn BackendStorage>,
        batch: usize,
        out_dim: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (out, a_scale, b_scale, bias, batch, out_dim);
        Err(crate::error::Error::Unimplemented(
            "scale_bias_epilogue not implemented for this backend".into(),
        ))
    }
}

/// Backward-pass kernels and the LoRA accumulator.
/// Defaults are `Err(Unimplemented)` except `lora_accumulate`, which decomposes into core matmul/add/mul (with host transposes).
pub trait AutogradOps: CoreTensorOps + ElementwiseOps {
    /// SwiGLU backward: `(df, de) = silu_mul_backward(gate, up, dw)`.
    fn silu_mul_backward(
        &self,
        e: &dyn BackendStorage,
        g: &dyn BackendStorage,
        dw: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let _ = (e, g, dw, out_shape);
        Err(crate::error::Error::Unimplemented(
            "silu_mul_backward not implemented for this backend".into(),
        ))
    }

    /// RMSNorm backward: `(dx, dw) = rmsnorm_backward(x, weight, out_grad, eps)`.
    fn rmsnorm_backward(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        out_grad: &dyn BackendStorage,
        eps: f32,
        x_shape: &Shape,
        w_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let _ = (x, weight, out_grad, eps, x_shape, w_shape);
        Err(crate::error::Error::Unimplemented(
            "rmsnorm_backward not implemented for this backend".into(),
        ))
    }

    /// RoPE backward: `dx = rope_backward(out_grad, cos, sin)`.
    fn rope_backward(
        &self,
        out_grad: &dyn BackendStorage,
        cos: &dyn BackendStorage,
        sin: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (out_grad, cos, sin, out_shape);
        Err(crate::error::Error::Unimplemented(
            "rope_backward not implemented for this backend".into(),
        ))
    }

    /// Softmax backward: `dx = softmax_backward(out_grad, softmax_out)`.
    fn softmax_backward(
        &self,
        out_grad: &dyn BackendStorage,
        softmax_out: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (out_grad, softmax_out, out_shape);
        Err(crate::error::Error::Unimplemented(
            "softmax_backward not implemented for this backend".into(),
        ))
    }

    /// Embedding backward: scatter-add token gradients into the embedding weight gradient - `dweight[token_ids[t], :] += out_grad[t, :]`.
    /// `token_ids` is a host-side slice; GPU backends upload it as a small U32 buffer.
    fn embedding_backward(
        &self,
        out_grad: &dyn BackendStorage,
        token_ids: &[u32],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (out_grad, token_ids, vocab_size, hidden_dim);
        Err(crate::error::Error::Unimplemented(
            "embedding_backward not implemented for this backend".into(),
        ))
    }

    /// Fused LoRA accumulator: `out = base + scale * (x @ A^T) @ B^T`.
    fn lora_accumulate(
        &self,
        base: &dyn BackendStorage,
        x: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        scale: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_dims = x.shape().dims();
        let (batch, in_features) = match x_dims.len() {
            1 => (1, x_dims[0]),
            2 => (x_dims[0], x_dims[1]),
            _ => (
                x_dims[..x_dims.len() - 1].iter().product(),
                x_dims[x_dims.len() - 1],
            ),
        };
        let (rank, in_features_a) = (a.shape().dims()[0], a.shape().dims()[1]);
        let (out_features, rank_b) = (b.shape().dims()[0], b.shape().dims()[1]);
        // Mismatched LoRA geometry would flow into matmul as garbage (or an
        // opaque backend error) — fail with the actual shapes instead.
        if rank != rank_b {
            return Err(crate::error::Error::Shape(format!(
                "lora_accumulate: A rank {rank} != B rank {rank_b}"
            )));
        }
        if in_features != in_features_a {
            return Err(crate::error::Error::Shape(format!(
                "lora_accumulate: x in_features {in_features} != A in_features {in_features_a}"
            )));
        }

        let target_x_shape = Shape::new(vec![batch, in_features]);
        let owned_x_2d;
        let x_storage_2d: &dyn BackendStorage = if x_dims.len() == 2 {
            x
        } else if let Ok(relabeled) = x.relabel_storage(&target_x_shape) {
            owned_x_2d = relabeled;
            owned_x_2d.as_ref()
        } else {
            let vec_x = x.to_cpu_vec_f32()?;
            owned_x_2d = self.from_cpu(&vec_x, &target_x_shape, DType::F32)?;
            owned_x_2d.as_ref()
        };

        let h_2d_shape = Shape::new(vec![batch, rank]);
        let (h_storage, h_handle) = self.matmul(x_storage_2d, a, &h_2d_shape)?;
        h_handle.synchronize()?;

        let delta_2d_shape = Shape::new(vec![batch, out_features]);
        let (delta_storage, delta_handle) = self.matmul(h_storage.as_ref(), b, &delta_2d_shape)?;
        delta_handle.synchronize()?;

        let scale_buf_storage;
        let (scaled_delta_storage, scaled_delta_handle) =
            match self.mul_scalar(delta_storage.as_ref(), scale, &delta_2d_shape) {
                // Kernel path: no broadcast buffer, no upload.
                Ok((scaled, handle)) => (scaled, handle),
                // ponytail: broadcast-buffer fallback - per-call out_shape.elem_count() upload.
                // Upgrade path: a backend-owned scaled-add epilogue kernel.
                Err(_) => {
                    scale_buf_storage = self.from_cpu(
                        &vec![scale; out_shape.elem_count()],
                        &delta_2d_shape,
                        DType::F32,
                    )?;
                    self.mul(
                        delta_storage.as_ref(),
                        scale_buf_storage.as_ref(),
                        &delta_2d_shape,
                    )?
                }
            };
        scaled_delta_handle.synchronize()?;

        let owned_base_2d;
        let base_storage_2d: &dyn BackendStorage = if base.shape().dims().len() == 2 {
            base
        } else if let Ok(relabeled) = base.relabel_storage(&delta_2d_shape) {
            owned_base_2d = relabeled;
            owned_base_2d.as_ref()
        } else {
            let vec_base = base.to_cpu_vec_f32()?;
            owned_base_2d = self.from_cpu(&vec_base, &delta_2d_shape, DType::F32)?;
            owned_base_2d.as_ref()
        };

        let (out_storage_2d, add_handle) = self.add(
            base_storage_2d,
            scaled_delta_storage.as_ref(),
            &delta_2d_shape,
        )?;
        add_handle.synchronize()?;

        if base.shape().dims().len() == 2 && out_shape.dims().len() == 2 {
            Ok((out_storage_2d, Box::new(ReadyHandle)))
        } else if let Ok(relabeled_out) = out_storage_2d.relabel_storage(out_shape) {
            Ok((relabeled_out, Box::new(ReadyHandle)))
        } else {
            let vec_out = out_storage_2d.to_cpu_vec_f32()?;
            Ok((
                self.from_cpu(&vec_out, out_shape, DType::F32)?,
                Box::new(ReadyHandle),
            ))
        }
    }

    /// GPU-native fused log-softmax VJP (vector-Jacobian product) for cross-entropy & preference training.
    fn log_softmax_vjp(
        &self,
        _logits: &dyn BackendStorage,
        _targets: &dyn BackendStorage,
        _d_loss_d_logp: f32,
        _ignore_index: u32,
        _vocab_size: usize,
        _seq_len: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "log_softmax_vjp not implemented for this backend".into(),
        ))
    }
}

/// Device-resident fused optimizer steps (AdamW, Lion, M-Adam).
pub trait OptimizerOps {
    /// On-device fused AdamW parameter update step:
    /// `p`, `g`, `m`, `v` updated on device in a single kernel.
    fn fused_adamw_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (
            p,
            g,
            m,
            v,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bc1,
            bc2,
            total,
        );
        Err(crate::error::Error::Unimplemented(
            "fused_adamw_step not implemented for this backend".into(),
        ))
    }

    /// On-device fused Lion parameter update step.
    fn fused_lion_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        exp_avg: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (p, g, exp_avg, lr, beta1, beta2, weight_decay, total);
        Err(crate::error::Error::Unimplemented(
            "fused_lion_step not implemented for this backend".into(),
        ))
    }

    /// On-device fused M-Adam parameter update step.
    fn fused_madam_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        gamma: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _ = (
            p,
            g,
            m,
            v,
            lr,
            beta1,
            beta2,
            eps,
            gamma,
            weight_decay,
            bc1,
            bc2,
            total,
        );
        Err(crate::error::Error::Unimplemented(
            "fused_madam_step not implemented for this backend".into(),
        ))
    }
}

/// Quantized GEMM family and on-device quantization kernels.
pub trait QuantOps {
    /// Fused dequantized matmul forward (`C = A @ B_dequant^T`).
    /// Computes matrix multiplication where `B` is a quantized tensor with the specified `format`.
    fn quantized_matmul(
        &self,
        _a: &dyn BackendStorage,
        _b_packed: &dyn BackendStorage,
        _b_scales: &[f32],
        _format: QuantFormat,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "quantized_matmul requires a backend with fused dequantized matmul kernels".into(),
        ))
    }

    /// Fused dequantized matmul backward (WI-T3 / F5).
    /// Computes `dX[M, K] = dY[M, N] @ B^T` where `B` is dequantized on-the-fly from packed.
    fn quantized_matmul_backward_dx(
        &self,
        _dy: &dyn BackendStorage,
        _b_packed: &dyn BackendStorage,
        _b_scales: &[f32],
        _default_bpw: u8,
        _m: usize,
        _n: usize,
        _k: usize,
        _out_shape: &Shape,
        _residuals: Option<&QuantizedMatmulBackwardResiduals>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "quantized_matmul_backward_dx requires ROCm (fused_dequant_backward_gemm_f16)".into(),
        ))
    }

    /// Quantize a device-resident F32 tensor into a packed quantized representation, entirely on-device - no D2H/H2D round-trip.
    /// This is the device-side mirror of the CPU `grim_quant::quant_*` reference functions.
    fn quantize(
        &self,
        _x: &dyn BackendStorage,
        _format: QuantFormat,
    ) -> Result<Box<dyn BackendStorage>> {
        Err(crate::error::Error::Unimplemented(
            "quantize not implemented for this backend".into(),
        ))
    }

    /// Fused quantize + matmul: quantize the left operand `a` on-the-fly to `format`, then compute `out = a_quant @ b`.
    /// Both `a` `(M, K)` and `b` `(K, N)` are F32 device-resident tensors.
    fn fused_quant_gemm(
        &self,
        _a: &dyn BackendStorage,
        _b: &dyn BackendStorage,
        _format: QuantFormat,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "fused_quant_gemm not implemented for this backend".into(),
        ))
    }
}

/// Recurrent / SSM kernel family: causal conv step, gated delta rule,
/// selective scan, RWKV time/channel mix.
pub trait RecurrentOps {
    /// Depthwise 1D causal convolution decode step on device.
    fn short_conv1d_causal_step(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (x, weight, bias, state, out_shape);
        Err(crate::error::Error::Unimplemented(
            "short_conv1d_causal_step not implemented for this backend".into(),
        ))
    }

    /// Fuse recurrent gating step for KDA (gated delta rule).
    fn kda_gated_delta_rule_step(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        a_gate: &dyn BackendStorage,
        recurrent_state: &dyn BackendStorage,
        d_k: usize,
        d_v: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (q, k, v, beta, a_gate, recurrent_state, d_k, d_v, out_shape);
        Err(crate::error::Error::Unimplemented(
            "kda_gated_delta_rule_step not implemented for this backend".into(),
        ))
    }

    /// Batched Gated DeltaNet (KDA) decode step: every value head of one token
    /// in a single launch, with the recurrent state left on the device.
    ///
    /// `kda_gated_delta_rule_step` above is correct but per-head, so one decode
    /// token is 48 launches plus 48 slice views per layer. This variant takes
    /// the whole head loop instead, which is what lets the state stay resident
    /// rather than being read back to the host on every token.
    ///
    /// `conv_out` is the short-conv output for ONE token, laid out
    /// `[K key_dim][K key_dim][V value_dim]` — key, key, value, per
    /// llama.cpp `src/models/qwen35.cpp`. The SiLU is applied by this op as it
    /// reads the stream, which is the same function as the reference's
    /// `ggml_silu` followed by the q/k/v split, and saves a whole-stream
    /// elementwise launch per layer per token. Per value head `h`:
    ///
    /// * the key head is `h % num_key_heads` (`ggml_repeat_4d` tiles the key
    ///   heads across the value heads),
    /// * `q` and `v` are the SAME slice of the value stream, at
    ///   `2*key_dim + h*head_dim`, and both `q` and `k` are L2-normalised,
    /// * `gate = softplus(alpha[h] + dt_bias[h]) * ssm_a[h]`,
    /// * `beta = sigmoid(beta[h])`,
    /// * the published delta rule runs on `state[h*head_dim*head_dim..]`, which
    ///   is updated in place,
    /// * the head output is then RMS-normalised over `head_dim`, scaled by
    ///   `norm_weight[i]` and multiplied by `silu(z[i])` — the reference's
    ///   `build_norm_gated`. `z = None` applies a gate of 1.0.
    ///
    /// `alpha`, `beta`, `dt_bias` and `ssm_a` are per value head; `norm_weight`
    /// and `z` are per value-stream element. `eps` is the GDN epsilon, used by
    /// both the L2 norms and the output RMS norm.
    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_batched(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            out_shape,
        );
        Err(crate::error::Error::Unimplemented(
            "kda_gated_delta_rule_batched not implemented for this backend".into(),
        ))
    }

    /// GPU KDA Recurrent Prefill scan across sequence positions (`seq_len > 1`).
    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_scan(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        seq_len: usize,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            seq_len,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            out_shape,
        );
        Err(crate::error::Error::Unimplemented(
            "kda_gated_delta_rule_scan not implemented for this backend".into(),
        ))
    }

    /// `kda_gated_delta_rule_scan` with optional per-row commit-plane rows
    /// (normalised k, silu(v), decay, beta). The default forwards to the plain
    /// scan and ignores the rows.
    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_scan_win(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        seq_len: usize,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        out_shape: &Shape,
        nk_win: Option<&dyn BackendStorage>,
        v_win: Option<&dyn BackendStorage>,
        decay_win: Option<&dyn BackendStorage>,
        beta_win: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (nk_win, v_win, decay_win, beta_win);
        self.kda_gated_delta_rule_scan(
            conv_out, alpha, beta, dt_bias, ssm_a, norm_weight, z, state,
            seq_len, num_value_heads, num_key_heads, head_dim, eps, out_shape,
        )
    }

    /// Mamba selective scan (Phase 2 - mambo5.md Item 11).
    /// Computes the recurrent hidden-state update `h_t = a * h_{t-1} + x_t * b_t` in.
    fn selective_scan(
        &self,
        _x: &dyn BackendStorage,
        _a: &dyn BackendStorage,
        _b: &dyn BackendStorage,
        _c: &dyn BackendStorage,
        _d: &dyn BackendStorage,
        _state: &dyn BackendStorage,
        _batch: usize,
        _dim_dstate: usize,
        _dim_dinner: usize,
        _seq_len: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "selective_scan requires a GPU backend with a wired HIP kernel (ROCm)".into(),
        ))
    }

    /// Single-step backward pass for Mamba selective scan (Task 10.9).
    /// Computes gradients `d_x` w.r.t. input x and `d_h_prev` w.r.t. prior recurrent state h_{t-1}.
    #[allow(clippy::too_many_arguments)]
    fn selective_scan_backward(
        &self,
        _a_log: &dyn BackendStorage,
        _b: &dyn BackendStorage,
        _d: &dyn BackendStorage,
        _d_y: &dyn BackendStorage,
        _x: &dyn BackendStorage,
        _batch_index: i32,
        _d_inner: i32,
        _d_state: i32,
        _d_x_shape: &Shape,
        _d_h_prev_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        Err(crate::error::Error::Unimplemented(
            "selective_scan_backward not implemented for this backend".into(),
        ))
    }

    /// Falcon-H1 / Mamba-2-style selective scan (WI-D, `ssm-conv-device-integration-plan.md`) - one decode step.
    /// Unlike [`BackendDevice::selective_scan`] (per-channel scalar B/C, precomputed `a = exp(a_log+1)`), this variant matches the llama.cpp `build_mamba2_layer`.
    #[allow(clippy::too_many_arguments)]
    fn selective_scan_headed(
        &self,
        _x: &dyn BackendStorage,
        _dt: &dyn BackendStorage,
        _a: &dyn BackendStorage,
        _b: &dyn BackendStorage,
        _c: &dyn BackendStorage,
        _d: &dyn BackendStorage,
        _state: &dyn BackendStorage,
        _n_heads: usize,
        _d_state: usize,
        _head_dim_ssm: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "selective_scan_headed not implemented for this backend".into(),
        ))
    }

    /// RWKV time-mix kernel (Phase 2 - mambo5.md Item 14).
    /// Recurrent linear attention with decay vector w, sigmoid gating.
    fn rwkv_time_mix(
        &self,
        _x: &dyn BackendStorage,
        _w: &dyn BackendStorage,
        _k: &dyn BackendStorage,
        _v: &dyn BackendStorage,
        _g: &dyn BackendStorage,
        _batch: usize,
        _dim: usize,
        _seq_len: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "rwkv_time_mix requires a GPU backend with a wired HIP kernel (ROCm)".into(),
        ))
    }

    /// RWKV channel-mix kernel (Phase 2 - mambo5.md Item 14).
    /// RWKV-5/6 FFN-like gating with sigmoid.
    fn rwkv_channel_mix(
        &self,
        _x: &dyn BackendStorage,
        _k: &dyn BackendStorage,
        _r: &dyn BackendStorage,
        _v: &dyn BackendStorage,
        _batch: usize,
        _dim: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "rwkv_channel_mix requires a GPU backend with a wired HIP kernel (ROCm)".into(),
        ))
    }

    /// Standard delta rule recurrence (DeltaNet / SolarOpen2).
    /// Per-token, per-head recurrence: Sk = S*k, delta_v = beta*(v - Sk), S += delta_v *.
    #[allow(clippy::too_many_arguments)]
    fn delta_rule_decode(
        &self,
        _q: &dyn BackendStorage,
        _k: &dyn BackendStorage,
        _v: &dyn BackendStorage,
        _beta: f32,
        _state: &dyn BackendStorage,
        _d_k: usize,
        _d_v: usize,
        _num_heads: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "delta_rule_decode requires a GPU backend with a wired kernel".into(),
        ))
    }

    /// RWKV-4 WKV weighted key-value recurrence (one token step).
    /// Per-channel recurrence with state (aa, bb, pp).
    #[allow(clippy::too_many_arguments)]
    fn rwkv_wkv_recurrence(
        &self,
        _k: &dyn BackendStorage,
        _v: &dyn BackendStorage,
        _r: &dyn BackendStorage,
        _time_first: &dyn BackendStorage,
        _time_decay: &dyn BackendStorage,
        _state_aa: &dyn BackendStorage,
        _state_bb: &dyn BackendStorage,
        _state_pp: &dyn BackendStorage,
        _dim: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "rwkv_wkv_recurrence requires a GPU backend with a wired kernel".into(),
        ))
    }

    /// RWKV-4 channel-mix token-shift + gating (one token step).
    /// Per-channel: token-shift, sigmoid(r) gate, ReLU(k).
    #[allow(clippy::too_many_arguments)]
    fn rwkv_channel_mix_full(
        &self,
        _x: &dyn BackendStorage,
        _mix_k: &dyn BackendStorage,
        _mix_r: &dyn BackendStorage,
        _ffn_xx: &dyn BackendStorage,
        _dim: usize,
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        Err(crate::error::Error::Unimplemented(
            "rwkv_channel_mix_full requires a GPU backend with a wired kernel".into(),
        ))
    }
}

/// Tensor-parallel collectives and GEMM latency prediction.
pub trait CollectiveOps {
    /// All-Reduce collective operation across tensor-parallel devices (§4.1).
    fn all_reduce(
        &self,
        inputs: &[&dyn BackendStorage],
        op: &str,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = (inputs, op);
        Err(crate::error::Error::Unimplemented(
            "all_reduce not implemented for this backend".into(),
        ))
    }

    /// SCYTHE-2 CommFuse decomposed P2P fan-in (WI-1 / WI-6).
    /// Replaces `all_reduce` for `RowParallelLinear`: instead of a `reduce_scatter` + `all_gather` pair (two sync points), each.
    fn comm_fuse_reduce(
        &self,
        partials: &[(&dyn BackendStorage, &ScythePlacement)],
    ) -> Result<Box<dyn BackendStorage>> {
        let _ = partials;
        Err(crate::error::Error::Unimplemented(
            "comm_fuse_reduce not implemented on this backend".into(),
        ))
    }

    /// WaveTune bilinear latency predictor (WI-1).
    /// Returns estimated milliseconds for a `(M, N, K)` GEMM under the given `placement` on this.
    fn estimate_gemm_latency_ms(
        &self,
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
        placement: &ScythePlacement,
    ) -> f64 {
        let _ = (m, n, k, dtype, placement);
        f64::INFINITY
    }
}

/// Raw storage management: byte upload, uninitialized allocation,
/// device-to-device slice copy (KV-cache arena path).
pub trait MemoryOps {
    /// Copy raw byte slice (for packed quantized representations) from host memory to device storage.
    #[allow(clippy::wrong_self_convention)]
    fn from_cpu_bytes(
        &self,
        data: &[u8],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        let _ = (data, shape, dtype);
        Err(crate::error::Error::Unimplemented(
            "from_cpu_bytes not implemented for this backend".into(),
        ))
    }

    /// Allocate an uninitialized storage of the given shape on this backend.
    /// Used to pre-allocate the device-resident KV cache arena so decode steps can append new rows.
    fn alloc_storage(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        let _ = (shape, dtype);
        Err(crate::error::Error::Unimplemented(
            "alloc_storage not implemented for this backend".into(),
        ))
    }

    /// Device-to-device copy of `count` contiguous F32 elements from `src` into `dst` starting at flat element `dst_elem_offset`.
    /// Powers the zero-roundtrip KV cache: only the newly produced K/V rows are copied into the.
    fn copy_slice_into(
        &self,
        _dst: &dyn BackendStorage,
        _src: &dyn BackendStorage,
        _dst_elem_offset: usize,
        _count: usize,
    ) -> Result<()> {
        Err(crate::error::Error::Unimplemented(
            "copy_slice_into not implemented for this backend".into(),
        ))
    }

    /// Device-to-device copy of `count` **BYTES** starting at `dst_byte_offset`
    /// in `dst` from `src_byte_offset` in `src`.
    ///
    /// [`Self::copy_slice_range`] counts elements and derives the byte width from
    /// the storage dtype, which is wrong for packed data: a quantized KV page
    /// holds raw bytes whose element width is a fraction of one byte, so an
    /// element-indexed copy would move the wrong number of bytes entirely.
    /// Packed KV appends must use this instead.
    fn copy_bytes_into(
        &self,
        _dst: &dyn BackendStorage,
        _dst_byte_offset: usize,
        _src: &dyn BackendStorage,
        _src_byte_offset: usize,
        _count: usize,
    ) -> Result<()> {
        Err(crate::error::Error::Unimplemented(
            "copy_bytes_into not implemented on this backend".into(),
        ))
    }

    /// Device-to-device copy of `count` contiguous F32 elements starting at flat element `src_elem_offset` within `src`, into `dst` starting at flat element `dst_elem_offset`.
    /// The two-offset form is the per-expert extraction primitive: expert weight blocks are contiguous rows of.
    fn copy_slice_range(
        &self,
        _dst: &dyn BackendStorage,
        _dst_elem_offset: usize,
        _src: &dyn BackendStorage,
        _src_elem_offset: usize,
        _count: usize,
    ) -> Result<()> {
        Err(crate::error::Error::Unimplemented(
            "copy_slice_range not implemented for this backend".into(),
        ))
    }

    /// Gather selected rows of a 2-D (row-major) buffer into a contiguous
    /// destination region.
    ///
    /// `src` and `dst` are row-major with `row_elems` elements per row. `rows`
    /// lists the SOURCE row indices to keep, in output order; output row `i`
    /// lands at destination row `dst_row_off + i`. This is the compaction step
    /// of value-guided KV eviction: the survivors are chosen on the host (a
    /// non-contiguous set) and must be laid down contiguously so the attention
    /// kernels' contiguous-window assumption holds.
    ///
    /// Every index must be `< src` rows; an out-of-range index is a bug in the
    /// selection pass and is an error, never a clamp — a clamp would silently
    /// duplicate a row and corrupt the cache.
    ///
    /// The default implementation is one `copy_slice_range` per row: correct on
    /// every backend that implements that, and used as the reference oracle for
    /// a device kernel override (which collapses the N copies into one launch).
    fn gather_rows_into(
        &self,
        dst: &dyn BackendStorage,
        dst_row_off: usize,
        src: &dyn BackendStorage,
        rows: &[u32],
        row_elems: usize,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        if row_elems == 0 {
            return Err(crate::error::Error::Shape(
                "gather_rows_into: row_elems must be non-zero".into(),
            ));
        }
        let src_rows = src.shape().dims().first().copied().unwrap_or(0);
        let dst_rows = dst.shape().dims().first().copied().unwrap_or(0);
        if dst_row_off + rows.len() > dst_rows {
            return Err(crate::error::Error::Shape(format!(
                "gather_rows_into: {} rows at offset {dst_row_off} overflow dst ({dst_rows} rows)",
                rows.len()
            )));
        }
        for (i, &r) in rows.iter().enumerate() {
            let r = r as usize;
            if r >= src_rows {
                return Err(crate::error::Error::Shape(format!(
                    "gather_rows_into: source row {r} out of range (src has {src_rows} rows)"
                )));
            }
            self.copy_slice_range(
                dst,
                (dst_row_off + i) * row_elems,
                src,
                r * row_elems,
                row_elems,
            )?;
        }
        Ok(())
    }
}

/// Hardware compute-graph capture/replay (e.g. HIP graphs).
pub trait GraphCaptureOps {
    /// Begin capturing execution calls into a hardware compute graph (e.g. HIP graph).
    fn begin_graph_capture(&self, key: &str) -> Result<()> {
        let _ = key;
        Err(crate::error::Error::Unimplemented(
            "graph capture not supported on this device backend".into(),
        ))
    }

    /// End graph capture and instantiate the graph executable under `key`.
    fn end_graph_capture(&self, key: &str) -> Result<()> {
        let _ = key;
        Err(crate::error::Error::Unimplemented(
            "graph capture not supported on this device backend".into(),
        ))
    }

    /// Replay the graph captured under `key`. Returns Ok(true) if replayed, Ok(false) if missing.
    fn replay_graph(&self, key: &str) -> Result<bool> {
        let _ = key;
        Ok(false)
    }

    /// Check whether a graph executable is stored under `key`.
    fn has_captured_graph(&self, key: &str) -> bool {
        let _ = key;
        false
    }
}

/// Per-device compute primitive surface. `grim-tensor` dispatches through this trait and contains no device-specific code itself.
pub fn block_table_block_id(
    block_table: &[f32],
    block_idx_in_seq: usize,
    max_blocks: usize,
) -> usize {
    if block_idx_in_seq < max_blocks {
        f32::to_bits(block_table[block_idx_in_seq * 2]) as usize
    } else {
        block_idx_in_seq
    }
}

/// A family of operations a backend may or may not implement.
///
/// The ops traits have default bodies for the methods a backend can legitimately
/// skip, and those defaults are either a real implementation or an
/// `Err("... not implemented for this backend")`. A caller cannot tell which
/// without running the op and inspecting the error, so a capability is declared
/// up front instead.
///
/// The granularity is per family, not per method: a family is the smallest unit
/// a backend either serves or refuses as a whole. `QuantGemm` and the
/// `Attention`/`Recurrent` kinds go finer because those are where backends
/// genuinely diverge (a CPU backend can serve dense attention and refuse tree
/// attention in the same build).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpCapability {
    /// `CoreTensorOps`: matmul, norms, softmax, embedding, copies.
    CoreTensor,
    /// `ElementwiseOps`: row/col slicing, scalar arithmetic, reductions.
    Elementwise,
    /// `SamplingOps`: on-device sampling and speculative verification.
    Sampling,
    /// One attention variant. See [`AttentionKind`].
    Attention(AttentionKind),
    /// `FusionOps`: fused activation/norm/bias epilogues.
    Fusion,
    /// `AutogradOps`: backward kernels and LoRA accumulation.
    Autograd,
    /// `OptimizerOps`: fused optimizer steps.
    Optimizer,
    /// One quantized GEMM format. See [`QuantFormat`](crate::dtype::QuantFormat).
    QuantGemm(crate::dtype::QuantFormat),
    /// One recurrent/SSM variant. See [`RecurrentKind`].
    Recurrent(RecurrentKind),
    /// `CollectiveOps`: all-reduce and fused comm.
    Collective,
    /// `MemoryOps`: allocation, copies, row gathers.
    Memory,
    /// `GraphCaptureOps`: capture/replay of an execution graph.
    GraphCapture,
}

/// Attention variants a backend may serve independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionKind {
    /// Dense `qkv_attention` over f32 K/V.
    Dense,
    /// `flash_attention`.
    Flash,
    /// `tree_attention` for speculative tree verification.
    Tree,
    /// `cross_attention` for encoder-decoder / multimodal.
    Cross,
    /// `mla_absorbed_decode` / `_decode_scaled` / `_prefill`.
    MlaAbsorbed,
    /// `sage_attention`.
    Sage,
    /// `qkv_attention_paged` and `qkv_attention_paged_quant`.
    Paged,
    /// `qkv_attention_i8` / `_i4` / `_i2v4` / `_whitecrow` quantized-KV forms.
    QuantizedKv,
}

/// Recurrent / state-space variants a backend may serve independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecurrentKind {
    /// `short_conv1d_causal_step`.
    ShortConv,
    /// `kda_gated_delta_rule_step` / `_batched` / `_scan`.
    Kda,
    /// `selective_scan`.
    SelectiveScan,
    /// `selective_scan_headed`.
    SelectiveScanHeaded,
    /// `rwkv_time_mix`.
    RwkvTimeMix,
    /// `rwkv_channel_mix` / `_full`.
    RwkvChannelMix,
    /// `delta_rule_decode`.
    DeltaRule,
}

/// The set of capabilities a backend declares.
///
/// A backend that does not override [`BackendDevice::capabilities`] reports
/// [`CapabilitySet::unknown`], which is deliberately *not* "supports nothing":
/// it means the backend has not been audited, and the capability-matrix test
/// fails on it rather than guessing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CapabilitySet {
    unknown: bool,
    supported: Vec<OpCapability>,
}

impl Default for CapabilitySet {
    fn default() -> Self {
        Self::unknown()
    }
}

impl CapabilitySet {
    /// The backend has not declared its capabilities.
    pub fn unknown() -> Self {
        Self {
            unknown: true,
            supported: Vec::new(),
        }
    }

    /// An empty, *audited* set: the backend supports none of the optional
    /// families. Distinct from [`CapabilitySet::unknown`].
    pub fn none() -> Self {
        Self {
            unknown: false,
            supported: Vec::new(),
        }
    }

    /// Declare exactly these capabilities.
    pub fn only(supported: Vec<OpCapability>) -> Self {
        Self {
            unknown: false,
            supported,
        }
    }

    pub fn is_unknown(&self) -> bool {
        self.unknown
    }

    pub fn insert(&mut self, cap: OpCapability) {
        if !self.supported.contains(&cap) {
            self.supported.push(cap);
        }
    }

    /// Whether the backend serves `cap`. An unknown set answers `false` rather
    /// than guessing `true` — callers must handle the refusal either way, and a
    /// false answer is the safe direction.
    pub fn supports(&self, cap: OpCapability) -> bool {
        !self.unknown && self.supported.contains(&cap)
    }

    pub fn iter(&self) -> impl Iterator<Item = &OpCapability> {
        self.supported.iter()
    }

    pub fn len(&self) -> usize {
        self.supported.len()
    }

    pub fn is_empty(&self) -> bool {
        self.supported.is_empty()
    }
}

/// Apply a repetition penalty to a logit vector.
///
/// For every token id present in `history`, a negative logit is multiplied by
/// `repeat_penalty` and a non-negative one divided by it. Ids are deduplicated
/// so a token repeated in `history` is penalised once, and ids `>= logits.len()`
/// are ignored.
///
/// This lives in `grim-tensor` rather than in the sampler or a backend because
/// three places must agree on it: `grim_core::sampler`, the ROCm device sampler
/// kernel, and the CPU backend's `sample_on_device_with_penalty`. A second copy
/// of the rule is how a silent sampling divergence starts.
pub fn apply_repeat_penalty(logits: &[f32], repeat_penalty: f32, history: &[u32]) -> Vec<f32> {
    if repeat_penalty <= 1.0 || history.is_empty() {
        return logits.to_vec();
    }
    let mut out = logits.to_vec();
    let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
    for &tok in history {
        if !seen.insert(tok) {
            continue;
        }
        let i = tok as usize;
        if i < out.len() {
            if out[i] < 0.0 {
                out[i] *= repeat_penalty;
            } else {
                out[i] /= repeat_penalty;
            }
        }
    }
    out
}

/// Operations implemented by backends conform to the following three-tier model: - **Tier 1 - Safe-by-construction**: Safe Rust code utilizing type-safety rules.
/// - **Tier 2 - Explicit `unsafe` with contract**: Backend operations that execute cross-FFI boundaries (e.g.
pub trait BackendDevice:
    Send
    + Sync
    + CoreTensorOps
    + ElementwiseOps
    + SamplingOps
    + AttentionOps
    + FusionOps
    + AutogradOps
    + OptimizerOps
    + QuantOps
    + RecurrentOps
    + CollectiveOps
    + MemoryOps
    + GraphCaptureOps
{
    /// GCN target string for arch-gated behavior (e.g. "gfx1201", "gfx1036").
    /// Empty when the backend has no GPU target (CPU).
    fn gpu_target_str(&self) -> String {
        String::new()
    }

    /// The optional capability families this backend serves.
    ///
    /// The default reports [`CapabilitySet::unknown`] so that a backend which
    /// has not been audited is distinguishable from one that genuinely supports
    /// nothing. Backends should override this; the capability-matrix test in
    /// `grim-backend-tests` asserts the declaration matches observed behaviour.
    fn capabilities(&self) -> CapabilitySet {
        CapabilitySet::unknown()
    }
}

impl<T: CoreTensorOps + ?Sized> CoreTensorOps for std::sync::Arc<T> {
    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        (**self).zeros(shape, dtype)
    }

    fn matmul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).matmul(a, b, out)
    }

    fn matmul_with_solution(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
        solution_index: i32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).matmul_with_solution(a, b, out, solution_index)
    }

    fn transpose_2d(
        &self,
        x: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).transpose_2d(x, rows, cols, out_shape)
    }

    fn add(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).add(a, b, out)
    }

    fn mul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).mul(a, b, out)
    }

    fn silu_mul(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).silu_mul(gate, up, out)
    }

    fn rms_norm(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).rms_norm(x, weight, eps, out)
    }

    fn rms_norm_inplace(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).rms_norm_inplace(x, weight, eps, out)
    }

    fn softmax(
        &self,
        x: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).softmax(x, out)
    }

    fn embedding(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).embedding(weight, indices, out)
    }

    fn embedding_packed(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out: &Shape,
        dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).embedding_packed(weight, indices, out, dim)
    }

    fn from_cpu(
        &self,
        data: &[f32],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        (**self).from_cpu(data, shape, dtype)
    }

    fn advise(&self, storage: &dyn BackendStorage, advice: MemAdvice) -> Result<()> {
        (**self).advise(storage, advice)
    }
}

impl<T: ElementwiseOps + ?Sized> ElementwiseOps for std::sync::Arc<T> {
    fn mul_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).mul_scalar(x, scalar, out_shape)
    }

    fn add_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).add_scalar(x, scalar, out_shape)
    }

    fn sub_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).sub_scalar(x, scalar, out_shape)
    }

    fn div_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).div_scalar(x, scalar, out_shape)
    }

    fn sub(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).sub(a, b, out)
    }

    fn sqrt(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).sqrt(x, out_shape)
    }

    fn recip(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).recip(x, out_shape)
    }

    fn reduce_sum(&self, x: &dyn BackendStorage) -> Result<f32> {
        (**self).reduce_sum(x)
    }

    fn reduce_max(&self, x: &dyn BackendStorage) -> Result<f32> {
        (**self).reduce_max(x)
    }

    fn argmax(&self, x: &dyn BackendStorage) -> Result<u32> {
        (**self).argmax(x)
    }

    fn row_scale(
        &self,
        x: &dyn BackendStorage,
        scale: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).row_scale(x, scale, rows, cols, out_shape)
    }

    fn narrow_rows(
        &self,
        x: &dyn BackendStorage,
        start_row: usize,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).narrow_rows(x, start_row, rows, cols, out_shape)
    }

    fn write_rows(
        &self,
        dst: &mut dyn BackendStorage,
        start_row: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).write_rows(dst, start_row, src, rows, cols)
    }
    fn narrow_cols(
        &self,
        x: &dyn BackendStorage,
        total_cols: usize,
        start_col: usize,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).narrow_cols(x, total_cols, start_col, rows, cols, out_shape)
    }

    fn write_cols(
        &self,
        dst: &mut dyn BackendStorage,
        total_cols: usize,
        start_col: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).write_cols(dst, total_cols, start_col, src, rows, cols)
    }
}

impl<T: SamplingOps + ?Sized> SamplingOps for std::sync::Arc<T> {
    fn sample_on_device(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
    ) -> Result<u32> {
        (**self).sample_on_device(logits, temperature, top_p, top_k, seed)
    }

    fn sample_on_device_with_penalty(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
        repeat_penalty: f32,
        history: &[u32],
    ) -> Result<u32> {
        (**self).sample_on_device_with_penalty(
            logits,
            temperature,
            top_p,
            top_k,
            seed,
            repeat_penalty,
            history,
        )
    }

    fn speculative_rejection_sample(
        &self,
        target_probs: &dyn BackendStorage,
        draft_probs: &dyn BackendStorage,
        draft_tokens: &dyn BackendStorage,
        uniform_rands: &dyn BackendStorage,
        accepted_tokens: &dyn BackendStorage,
        accepted_lens: &dyn BackendStorage,
        batch_size: usize,
        num_draft_tokens: usize,
        vocab_size: usize,
    ) -> Result<()> {
        (**self).speculative_rejection_sample(
            target_probs,
            draft_probs,
            draft_tokens,
            uniform_rands,
            accepted_tokens,
            accepted_lens,
            batch_size,
            num_draft_tokens,
            vocab_size,
        )
    }

    fn speculative_tree_verify(
        &self,
        candidate_paths: &dyn BackendStorage,
        target_logits: &dyn BackendStorage,
        path_lens: &dyn BackendStorage,
        best_path_idx: &dyn BackendStorage,
        best_accepted_len: &dyn BackendStorage,
        num_paths: usize,
        max_path_len: usize,
        vocab_size: usize,
    ) -> Result<()> {
        (**self).speculative_tree_verify(
            candidate_paths,
            target_logits,
            path_lens,
            best_path_idx,
            best_accepted_len,
            num_paths,
            max_path_len,
            vocab_size,
        )
    }
}

impl<T: AttentionOps + ?Sized> AttentionOps for std::sync::Arc<T> {
    fn rope(
        &self,
        x: &dyn BackendStorage,
        positions: &[u32],
        cfg: &RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).rope(x, positions, cfg, out_shape)
    }

    fn rerope(
        &self,
        k: &dyn BackendStorage,
        old_positions: &[u32],
        new_positions: &[u32],
        cfg: &RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).rerope(k, old_positions, new_positions, cfg, out_shape)
    }

    fn qkv_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
        out_max: Option<&dyn BackendStorage>,
        out_sum: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).qkv_attention(
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
            out_max,
            out_sum,
        )
    }

    fn qkv_attention_alibi(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        alibi_slopes: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).qkv_attention_alibi(
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            alibi_slopes,
            out_shape,
        )
    }

    fn qkv_attention_paged(
        &self,
        q: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        k_pages: &dyn BackendStorage,
        v_pages: &dyn BackendStorage,
        num_kv_heads: usize,
        max_blocks: usize,
        page_size: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).qkv_attention_paged(
            q,
            block_tables,
            k_pages,
            v_pages,
            num_kv_heads,
            max_blocks,
            page_size,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
        )
    }

    fn tree_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        tree_parents: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).tree_attention(
            q,
            k,
            v,
            tree_parents,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            out_shape,
        )
    }

    fn flash_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).flash_attention(
            q,
            k,
            v,
            num_heads,
            num_kv_heads,
            head_dim,
            seq_len,
            causal,
            out_shape,
        )
    }

    fn cross_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).cross_attention(q, k, v, num_heads, head_dim, seq_len, kv_seq_len, out_shape)
    }

    fn sage_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).sage_attention(q, k, v, num_kv_heads, kv_seq_len, out_shape)
    }

    fn kv_dequant_attention(
        &self,
        q: &dyn BackendStorage,
        k_tensor: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_tensor: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        quant_bits: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).kv_dequant_attention(
            q,
            k_tensor,
            k_scales,
            v_tensor,
            v_scales,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            quant_bits,
            out_shape,
        )
    }

    fn qkv_attention_i8(
        &self,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).qkv_attention_i8(
            q,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
        )
    }

    fn mla_q_kv_norm_split(
        &self,
        q_raw: &dyn BackendStorage,
        kv_raw: &dyn BackendStorage,
        q_norm_w: &dyn BackendStorage,
        kv_norm_w: &dyn BackendStorage,
        qk_nope_dim: usize,
        qk_rope_dim: usize,
        v_dim: usize,
        eps: f32,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        (**self).mla_q_kv_norm_split(
            q_raw,
            kv_raw,
            q_norm_w,
            kv_norm_w,
            qk_nope_dim,
            qk_rope_dim,
            v_dim,
            eps,
        )
    }

    fn mla_absorbed_decode(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).mla_absorbed_decode(
            q_absorbed,
            q_rope,
            kv_cache,
            w_uv,
            out,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            v_head_dim,
            seq_len,
            w_uv_offset_words,
            w_uv_head_stride_words,
        )
    }
    fn mla_absorbed_decode_scaled(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).mla_absorbed_decode_scaled(
            q_absorbed,
            q_rope,
            kv_cache,
            w_uv,
            out,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            v_head_dim,
            seq_len,
            w_uv_offset_words,
            w_uv_head_stride_words,
            inv_sqrt_d,
        )
    }
    fn mla_absorbed_prefill(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        out: &dyn BackendStorage,
        q_len: usize,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        q_abs_offset: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).mla_absorbed_prefill(
            q_absorbed,
            q_rope,
            kv_cache,
            out,
            q_len,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            q_abs_offset,
            kv_len,
            inv_sqrt_d,
        )
    }
}

impl<T: FusionOps + ?Sized> FusionOps for std::sync::Arc<T> {
    fn silu_mul_quantize(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        format: crate::dtype::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        (**self).silu_mul_quantize(gate, up, format, out_shape)
    }

    fn fused_add_rms_norm(
        &self,
        x: &dyn BackendStorage,
        residual: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        (**self).fused_add_rms_norm(x, residual, weight, eps, out_shape)
    }

    fn broadcast_bias(
        &self,
        bias: &dyn BackendStorage,
        batch: usize,
        out_dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).broadcast_bias(bias, batch, out_dim, out_shape)
    }

    fn scale_bias_epilogue(
        &self,
        out: &dyn BackendStorage,
        a_scale: Option<&dyn BackendStorage>,
        b_scale: Option<&dyn BackendStorage>,
        bias: Option<&dyn BackendStorage>,
        batch: usize,
        out_dim: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).scale_bias_epilogue(out, a_scale, b_scale, bias, batch, out_dim)
    }

    fn fused_mxfp4_gemm_qk_norm_rope_kv(
        &self,
        x: &dyn BackendStorage,
        gamma_q: &dyn BackendStorage,
        gamma_k: &dyn BackendStorage,
        w_codes: &dyn BackendStorage,
        w_exps: &dyn BackendStorage,
        q_out: Option<&dyn BackendStorage>,
        k_cache: Option<&dyn BackendStorage>,
        v_cache: Option<&dyn BackendStorage>,
        out_all: Option<&dyn BackendStorage>,
        positions: Option<&dyn BackendStorage>,
        m: usize,
        k: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        inv_freq: Option<&dyn BackendStorage>,
        mscale: f32,
        eps: f32,
        max_seq_len: usize,
        rope_interleaved: bool,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).fused_mxfp4_gemm_qk_norm_rope_kv(
            x,
            gamma_q,
            gamma_k,
            w_codes,
            w_exps,
            q_out,
            k_cache,
            v_cache,
            out_all,
            positions,
            m,
            k,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            inv_freq,
            mscale,
            eps,
            max_seq_len,
            rope_interleaved,
        )
    }
}

impl<T: AutogradOps + ?Sized> AutogradOps for std::sync::Arc<T> {
    fn silu_mul_backward(
        &self,
        e: &dyn BackendStorage,
        g: &dyn BackendStorage,
        dw: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        (**self).silu_mul_backward(e, g, dw, out_shape)
    }

    fn rmsnorm_backward(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        out_grad: &dyn BackendStorage,
        eps: f32,
        x_shape: &Shape,
        w_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        (**self).rmsnorm_backward(x, weight, out_grad, eps, x_shape, w_shape)
    }

    fn rope_backward(
        &self,
        out_grad: &dyn BackendStorage,
        cos: &dyn BackendStorage,
        sin: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).rope_backward(out_grad, cos, sin, out_shape)
    }

    fn softmax_backward(
        &self,
        out_grad: &dyn BackendStorage,
        softmax_out: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).softmax_backward(out_grad, softmax_out, out_shape)
    }

    fn embedding_backward(
        &self,
        out_grad: &dyn BackendStorage,
        token_ids: &[u32],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).embedding_backward(out_grad, token_ids, vocab_size, hidden_dim)
    }

    fn lora_accumulate(
        &self,
        base: &dyn BackendStorage,
        x: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        scale: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).lora_accumulate(base, x, a, b, scale, out_shape)
    }

    fn log_softmax_vjp(
        &self,
        logits: &dyn BackendStorage,
        targets: &dyn BackendStorage,
        d_loss_d_logp: f32,
        ignore_index: u32,
        vocab_size: usize,
        seq_len: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).log_softmax_vjp(
            logits,
            targets,
            d_loss_d_logp,
            ignore_index,
            vocab_size,
            seq_len,
        )
    }
}

impl<T: OptimizerOps + ?Sized> OptimizerOps for std::sync::Arc<T> {
    fn fused_adamw_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).fused_adamw_step(
            p,
            g,
            m,
            v,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bc1,
            bc2,
            total,
        )
    }
    fn fused_lion_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        exp_avg: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).fused_lion_step(p, g, exp_avg, lr, beta1, beta2, weight_decay, total)
    }
    fn fused_madam_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        gamma: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        (**self).fused_madam_step(
            p,
            g,
            m,
            v,
            lr,
            beta1,
            beta2,
            eps,
            gamma,
            weight_decay,
            bc1,
            bc2,
            total,
        )
    }
}

impl<T: QuantOps + ?Sized> QuantOps for std::sync::Arc<T> {
    fn quantized_matmul(
        &self,
        a: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        b_scales: &[f32],
        format: QuantFormat,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).quantized_matmul(a, b_packed, b_scales, format, out_shape)
    }

    fn quantized_matmul_backward_dx(
        &self,
        dy: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        b_scales: &[f32],
        default_bpw: u8,
        m: usize,
        n: usize,
        k: usize,
        out_shape: &Shape,
        residuals: Option<&QuantizedMatmulBackwardResiduals>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).quantized_matmul_backward_dx(
            dy,
            b_packed,
            b_scales,
            default_bpw,
            m,
            n,
            k,
            out_shape,
            residuals,
        )
    }

    fn quantize(
        &self,
        x: &dyn BackendStorage,
        format: QuantFormat,
    ) -> Result<Box<dyn BackendStorage>> {
        (**self).quantize(x, format)
    }

    fn fused_quant_gemm(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        format: QuantFormat,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).fused_quant_gemm(a, b, format, out_shape)
    }
}

impl<T: RecurrentOps + ?Sized> RecurrentOps for std::sync::Arc<T> {
    fn short_conv1d_causal_step(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).short_conv1d_causal_step(x, weight, bias, state, out_shape)
    }

    fn kda_gated_delta_rule_step(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        a_gate: &dyn BackendStorage,
        recurrent_state: &dyn BackendStorage,
        d_k: usize,
        d_v: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).kda_gated_delta_rule_step(
            q,
            k,
            v,
            beta,
            a_gate,
            recurrent_state,
            d_k,
            d_v,
            out_shape,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_batched(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // Without this forwarder the blanket `Arc<T>` impl's own default wins
        // method resolution for `Arc<RocmDevice>`, so the backend's override is
        // silently skipped and the caller sees the trait's `Unimplemented` —
        // which reads like "this backend has no such op" rather than "the
        // forwarder is missing".
        (**self).kda_gated_delta_rule_batched(
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            out_shape,
        )
    }

    /// Forwarder for the scan form of the KDA op. Without it the blanket
    /// `Arc<T>` impl's own default wins method resolution for
    /// `Arc<dyn BackendDevice>` — which is how every backend holds its device
    /// — and the caller sees the trait's `Unimplemented` instead of the
    /// backend's real implementation.
    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_scan(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        seq_len: usize,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).kda_gated_delta_rule_scan(
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            seq_len,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            out_shape,
        )
    }

    fn selective_scan(
        &self,
        x: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        c: &dyn BackendStorage,
        d: &dyn BackendStorage,
        state: &dyn BackendStorage,
        batch: usize,
        dim_dstate: usize,
        dim_dinner: usize,
        seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).selective_scan(
            x, a, b, c, d, state, batch, dim_dstate, dim_dinner, seq_len, out_shape,
        )
    }

    fn selective_scan_backward(
        &self,
        a_log: &dyn BackendStorage,
        b: &dyn BackendStorage,
        d: &dyn BackendStorage,
        d_y: &dyn BackendStorage,
        x: &dyn BackendStorage,
        batch_index: i32,
        d_inner: i32,
        d_state: i32,
        d_x_shape: &Shape,
        d_h_prev_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        (**self).selective_scan_backward(
            a_log,
            b,
            d,
            d_y,
            x,
            batch_index,
            d_inner,
            d_state,
            d_x_shape,
            d_h_prev_shape,
        )
    }

    fn rwkv_time_mix(
        &self,
        x: &dyn BackendStorage,
        w: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        g: &dyn BackendStorage,
        batch: usize,
        dim: usize,
        seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).rwkv_time_mix(x, w, k, v, g, batch, dim, seq_len, out_shape)
    }

    fn rwkv_channel_mix(
        &self,
        x: &dyn BackendStorage,
        k: &dyn BackendStorage,
        r: &dyn BackendStorage,
        v: &dyn BackendStorage,
        batch: usize,
        dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).rwkv_channel_mix(x, k, r, v, batch, dim, out_shape)
    }
}

impl<T: CollectiveOps + ?Sized> CollectiveOps for std::sync::Arc<T> {
    fn all_reduce(
        &self,
        inputs: &[&dyn BackendStorage],
        op: &str,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        (**self).all_reduce(inputs, op)
    }

    fn comm_fuse_reduce(
        &self,
        partials: &[(&dyn BackendStorage, &ScythePlacement)],
    ) -> Result<Box<dyn BackendStorage>> {
        (**self).comm_fuse_reduce(partials)
    }

    fn estimate_gemm_latency_ms(
        &self,
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
        placement: &ScythePlacement,
    ) -> f64 {
        (**self).estimate_gemm_latency_ms(m, n, k, dtype, placement)
    }
}

impl<T: MemoryOps + ?Sized> MemoryOps for std::sync::Arc<T> {
    fn from_cpu_bytes(
        &self,
        data: &[u8],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        (**self).from_cpu_bytes(data, shape, dtype)
    }

    fn alloc_storage(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        (**self).alloc_storage(shape, dtype)
    }

    fn copy_slice_into(
        &self,
        dst: &dyn BackendStorage,
        src: &dyn BackendStorage,
        dst_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        (**self).copy_slice_into(dst, src, dst_elem_offset, count)
    }

    fn copy_slice_range(
        &self,
        dst: &dyn BackendStorage,
        dst_elem_offset: usize,
        src: &dyn BackendStorage,
        src_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        (**self).copy_slice_range(dst, dst_elem_offset, src, src_elem_offset, count)
    }

    fn copy_bytes_into(
        &self,
        dst: &dyn BackendStorage,
        dst_byte_offset: usize,
        src: &dyn BackendStorage,
        src_byte_offset: usize,
        count: usize,
    ) -> Result<()> {
        (**self).copy_bytes_into(dst, dst_byte_offset, src, src_byte_offset, count)
    }
}

impl<T: GraphCaptureOps + ?Sized> GraphCaptureOps for std::sync::Arc<T> {
    fn begin_graph_capture(&self, key: &str) -> Result<()> {
        (**self).begin_graph_capture(key)
    }

    fn end_graph_capture(&self, key: &str) -> Result<()> {
        (**self).end_graph_capture(key)
    }

    fn replay_graph(&self, key: &str) -> Result<bool> {
        (**self).replay_graph(key)
    }

    fn has_captured_graph(&self, key: &str) -> bool {
        (**self).has_captured_graph(key)
    }
}

/// Blanket `BackendDevice` impl for `Arc<T>`.
/// Backends construct an `Arc`-shared singleton per ordinal (e.g.
impl<T: BackendDevice + ?Sized> BackendDevice for std::sync::Arc<T> {}

/// Residual and outlier metadata for fused quantized matmul backward dispatch.
#[derive(Debug, Clone, Default)]
pub struct QuantizedMatmulBackwardResiduals {
    /// Count of index-value outlier overrides in device memory.
    pub outlier_count: usize,
    /// Raw device pointer to u32 outlier indices.
    /// Private: raw device pointers must only move through [`Self::set_outlier_pointers`], which documents the ownership contract at.
    outlier_indices_ptr: *const std::ffi::c_void,
    /// Raw device pointer to f32 outlier values. See `outlier_indices_ptr`.
    outlier_values_ptr: *const std::ffi::c_void,
    /// Bitwidth for backup1 residual layer (0 = absent).
    pub backup1_bpw: u8,
    /// Byte offset of packed backup1 codes.
    pub backup1_codes_offset: usize,
    /// Byte offset of per-row backup1 scale values.
    pub backup1_scale_offset: usize,
    /// Bitwidth for backup2 residual layer (0 = absent).
    pub backup2_bpw: u8,
    /// Byte offset of packed backup2 codes.
    pub backup2_codes_offset: usize,
    /// Byte offset of per-row backup2 scale values.
    pub backup2_scale_offset: usize,
}

impl QuantizedMatmulBackwardResiduals {
    /// Attach raw device-memory outlier pointers.
    ///
    /// # Safety
    ///
    /// The pointers must reference live device memory for the lifetime of `self`.
    pub unsafe fn set_outlier_pointers(
        &mut self,
        indices: *const std::ffi::c_void,
        values: *const std::ffi::c_void,
    ) {
        self.outlier_indices_ptr = indices;
        self.outlier_values_ptr = values;
    }

    /// Raw device pointer to u32 outlier indices (null when absent).
    pub fn outlier_indices_ptr(&self) -> *const std::ffi::c_void {
        self.outlier_indices_ptr
    }

    /// Raw device pointer to f32 outlier values (null when absent).
    pub fn outlier_values_ptr(&self) -> *const std::ffi::c_void {
        self.outlier_values_ptr
    }

    /// Extract residual and outlier metadata from a `QuantProvenance`.
    /// Checks if the tensor carries `QuantProvenance::WithResiduals` and populates bitwidths and byte offsets for backup1 and.
    pub fn from_provenance(prov: &QuantProvenance) -> Self {
        if let QuantProvenance::WithResiduals {
            outlier_count,
            backup1_bpw,
            backup1_codes_offset,
            backup1_scale_offset,
            backup2_bpw,
            backup2_codes_offset,
            backup2_scale_offset,
            ..
        } = prov
        {
            Self {
                outlier_count: *outlier_count,
                outlier_indices_ptr: std::ptr::null(),
                outlier_values_ptr: std::ptr::null(),
                backup1_bpw: *backup1_bpw,
                backup1_codes_offset: *backup1_codes_offset,
                backup1_scale_offset: *backup1_scale_offset,
                backup2_bpw: *backup2_bpw,
                backup2_codes_offset: *backup2_codes_offset,
                backup2_scale_offset: *backup2_scale_offset,
            }
        } else {
            Self::default()
        }
    }

    /// Extract residual and outlier metadata from a tensor's `QuantProvenance`.
    pub fn from_tensor(tensor: &crate::tensor::Tensor) -> Self {
        Self::from_provenance(tensor.provenance())
    }
}

// SAFETY: `QuantizedMatmulBackwardResiduals` owns no memory and has no
// destructor. The outlier fields are handles to device buffers owned and
// freed by the backend/device, not by this value, so Send only moves the
// handle: the buffers stay where they are and remain valid. The receiving
// thread must not dereference them without the owning device/stream (the
// contract `set_outlier_pointers` documents). Sync is sound because `&self`
// cannot mutate the struct and the accessors only copy the raw pointers out;
// concurrent readers do not touch the device buffers through this value.
unsafe impl Send for QuantizedMatmulBackwardResiduals {}
unsafe impl Sync for QuantizedMatmulBackwardResiduals {}

/// Owned tensor storage on a specific backend.
/// Backends manage their own buffer lifetimes; tensors on the CPU store directly, GPU tensors wrap.
pub trait BackendStorage: Send + Sync {
    fn dtype(&self) -> DType;
    fn provenance(&self) -> QuantProvenance;

    /// Update load-time quantization metadata before the storage is attached
    /// to a Tensor. Backends that do not need metadata may keep the default.
    fn set_provenance(&mut self, _provenance: QuantProvenance) {}
    fn shape(&self) -> &Shape;

    /// Return optional per-column/group scales slice for explicit scale formats (`ResidualPacked`/`GroupInt`).
    fn quant_scales(&self) -> Option<&[f32]> {
        None
    }

    /// Copy the buffer contents into a host `Vec<f32>`.
    /// Used for tests, token sampling, and inter-backend handoff.
    fn to_cpu_vec_f32(&self) -> Result<Vec<f32>>;

    /// Copy the buffer contents into a host `Vec<u32>`, converting from the storage's declared dtype: `U32` passes through, `I64` truncates, `F32` casts.
    /// Lets models read token ids / positions natively instead of forcing integer tensors through the.
    fn to_cpu_vec_u32(&self) -> Result<Vec<u32>> {
        Err(crate::error::Error::Unimplemented(
            "to_cpu_vec_u32 not implemented for this backend".into(),
        ))
    }

    /// Backend-private downcast hook. Only backends that own the storage
    /// type call this — see `CpuDevice::a_storage`.
    fn as_any(&self) -> &dyn std::any::Any;

    /// Mutable form of [`Self::as_any`], for ops that mutate a destination in
    /// place (`write_rows`, `copy_*_into`). Backends whose storage is immutable
    /// keep the default, which reports "not this backend's storage".
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }

    /// Owned downcast hook for zero-copy storage adoption (e.g. eager KV -> DecodeGraph).
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        panic!("BackendStorage::into_any not implemented for this backend")
    }

    /// Device ordinal for this backend instance.
    /// Used by multi-GPU collective operations (RCCL all-reduce, CommFuse) to identify which GPU this backend owns.
    fn device_ordinal(&self) -> u32 {
        0
    }

    /// Raw GPU device pointer for this storage, if available.
    /// Returns `Some(ptr)` for GPU-resident storages (ROCm, CUDA, Vulkan, Metal) and `None` for CPU storages.
    fn device_ptr(&self) -> Option<u64> {
        None
    }

    /// Request residency on the owning accelerator for managed storage.
    /// Ordinary device and CPU allocations are already resident and return success immediately.
    fn prefetch_to_device(&self) -> Result<()> {
        Ok(())
    }

    /// Create a zero-copy re-labeled view of this storage with a new shape.
    /// If the storage implementation supports zero-copy shape relabeling (such as `CpuStorage`, `RocmStorage`, `CudaStorage`, `MetalStorage`), it.
    fn relabel_storage(&self, new_shape: &Shape) -> Result<Box<dyn BackendStorage>> {
        if self.shape().elem_count() != new_shape.elem_count() {
            return Err(crate::error::Error::Shape(format!(
                "relabel_storage: element count mismatch (current {} vs requested {})",
                self.shape().elem_count(),
                new_shape.elem_count()
            )));
        }
        let _ = new_shape;
        Err(crate::error::Error::Unimplemented(
            "relabel_storage not implemented for this storage type".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::QuantProvenance;

    /// The packed `BlockTableEntry` ABI: bit patterns survive the f32 carrier only under `to_bits`; value casts
    /// decode denormals to 0 (the bug this guards - see the CPU paged-attention fix, commit 7634602).
    #[test]
    fn test_block_table_block_id_decodes_packed_entries() {
        let page_size: u32 = 16;
        let table: Vec<f32> = [7u32, 0u32, 1u32, 4096u32]
            .into_iter()
            .chain(std::iter::once(page_size))
            .map(f32::from_bits)
            .collect();

        assert_eq!(block_table_block_id(&table, 0, 2), 7);
        assert_eq!(block_table_block_id(&table, 1, 2), 1);
        // Sequence blocks past the table keep the identity fallback.
        assert_eq!(block_table_block_id(&table, 2, 2), 2);
        assert_eq!(block_table_block_id(&table, 5, 2), 5);
    }

    #[test]
    fn test_quantized_matmul_backward_residuals_from_tensor_default() {
        let def = QuantizedMatmulBackwardResiduals::default();
        assert_eq!(def.outlier_count, 0);
        assert_eq!(def.backup1_bpw, 0);
        assert_eq!(def.backup2_bpw, 0);
        assert!(def.outlier_indices_ptr.is_null());
        assert!(def.outlier_values_ptr.is_null());
    }

    #[test]
    fn test_quantized_matmul_backward_residuals_with_residuals_provenance() {
        let prov = QuantProvenance::WithResiduals {
            outlier_count: 42,
            outlier_indices_offset: 100,
            outlier_values_offset: 200,
            outlier_indices: Vec::new(),
            outlier_values_bits: Vec::new(),
            primary_scale_offset: 0,
            primary_scale_size: 0,
            primary_row_scale_dtype: 0,
            primary_scale_bytes: Vec::new(),
            backup1_bpw: 8,
            backup1_codes_offset: 1000,
            backup1_scale_offset: 2000,
            backup2_bpw: 2,
            backup2_codes_offset: 3000,
            backup2_scale_offset: 4000,
        };
        assert!(matches!(
            prov,
            QuantProvenance::WithResiduals {
                outlier_count: 42,
                ..
            }
        ));
    }

    #[test]
    fn test_quantized_matmul_backward_residuals_from_provenance_extracts_fields() {
        let prov = QuantProvenance::WithResiduals {
            outlier_count: 7,
            outlier_indices_offset: 100,
            outlier_values_offset: 200,
            outlier_indices: Vec::new(),
            outlier_values_bits: Vec::new(),
            primary_scale_offset: 0,
            primary_scale_size: 0,
            primary_row_scale_dtype: 0,
            primary_scale_bytes: Vec::new(),
            backup1_bpw: 8,
            backup1_codes_offset: 1000,
            backup1_scale_offset: 2000,
            backup2_bpw: 2,
            backup2_codes_offset: 3000,
            backup2_scale_offset: 4000,
        };
        let res = QuantizedMatmulBackwardResiduals::from_provenance(&prov);
        assert_eq!(res.outlier_count, 7);
        assert_eq!(res.backup1_bpw, 8);
        assert_eq!(res.backup1_codes_offset, 1000);
        assert_eq!(res.backup1_scale_offset, 2000);
        assert_eq!(res.backup2_bpw, 2);
        assert_eq!(res.backup2_codes_offset, 3000);
        assert_eq!(res.backup2_scale_offset, 4000);
        assert!(res.outlier_indices_ptr.is_null());
        assert!(res.outlier_values_ptr.is_null());
    }

    #[test]
    fn test_quantized_matmul_backward_residuals_from_provenance_no_residuals_default() {
        let prov = QuantProvenance::GrimNative;
        let res = QuantizedMatmulBackwardResiduals::from_provenance(&prov);
        assert_eq!(res.outlier_count, 0);
        assert_eq!(res.backup1_bpw, 0);
        assert_eq!(res.backup2_bpw, 0);
        assert!(res.outlier_indices_ptr.is_null());
        assert!(res.outlier_values_ptr.is_null());
    }
}
