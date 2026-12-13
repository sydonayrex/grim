//! CPU `BackendDevice`. ## GEMM dispatch (§4.1 - OxiBLAS) Matrix multiplication routes through [`gemm_dispatch`]: 1.

use std::sync::Arc;

use grim_tensor::backend::{ComputeHandle, ReadyHandle, block_table_block_id};
use grim_tensor::dtype::{DType, Device, QuantProvenance, Storage};
use grim_tensor::error::{Error, Result};
use grim_tensor::{
    AttentionOps, AutogradOps, BackendStorage, CollectiveOps, CoreTensorOps, ElementwiseOps,
    FusionOps, GraphCaptureOps, MemoryOps, OptimizerOps, QuantOps, RecurrentOps, SamplingOps,
    Shape, Tensor,
};

use crate::storage::CpuStorage;

use std::sync::atomic::{AtomicU32, Ordering};

static ATTN_LOGIT_SOFTCAP: AtomicU32 = AtomicU32::new(0);

/// Set the attention logit softcap for CPU execution. Pass None or <= 0.0 to disable.
pub fn set_attn_logit_softcap(cap: Option<f32>) {
    let bits = cap.filter(|&c| c > 0.0).unwrap_or(0.0).to_bits();
    ATTN_LOGIT_SOFTCAP.store(bits, Ordering::Relaxed);
}

/// Retrieve the active attention logit softcap for CPU execution.
pub fn attn_logit_softcap() -> f32 {
    f32::from_bits(ATTN_LOGIT_SOFTCAP.load(Ordering::Relaxed))
}

/// Kernel entry points whose tier is resolved once at device construction.
const DISPATCH_ENTRIES: [&str; 4] = [
    "matmul",
    "quantized_matmul",
    "qkv_attention",
    "short_conv1d_causal_step",
];

/// Source fingerprint for the dispatch keys. Bump when a kernel's dispatch
// logic changes so stale memoised decisions are not reused.
const DISPATCH_SOURCE_HASH: u64 = 0x4d41_5448_4c49_4e45;

/// CPU device. All operations are synchronous; returns `ReadyHandle`.
#[derive(Clone, Default)]
pub struct CpuDevice {
    pub(crate) graphs: std::sync::Arc<crate::graph_capture::CpuGraphRegistry>,
    /// Memoised (entry, host) → SIMD tier decisions. Shared across clones so a
    /// cloned device does not re-derive them.
    pub(crate) dispatch: std::sync::Arc<crate::cache::DispatchCache>,
}

impl CpuDevice {
    pub fn new() -> Self {
        let dispatch = std::sync::Arc::new(crate::cache::DispatchCache::new());
        // Resolve the hot entries once, at construction, so the first real call
        // is a cache hit rather than a probe.
        let spec = crate::hardware_spec::CpuHardwareSpec::probe();
        for entry in DISPATCH_ENTRIES {
            dispatch.resolve(entry, &spec, DISPATCH_SOURCE_HASH);
        }
        Self {
            graphs: std::sync::Arc::new(crate::graph_capture::CpuGraphRegistry::new()),
            dispatch,
        }
    }

    /// The memoised dispatch decisions for this device.
    pub fn dispatch(&self) -> &crate::cache::DispatchCache {
        &self.dispatch
    }

    /// Resolve the SIMD tier for `entry`, memoised per (entry, host).
    pub fn tier_for(&self, entry: &str) -> crate::cache::CpuKernelTier {
        let spec = crate::hardware_spec::CpuHardwareSpec::probe();
        self.dispatch.resolve(entry, &spec, DISPATCH_SOURCE_HASH)
    }

    /// Return the probed CPU hardware specification snapshot.
    pub fn hardware_spec(&self) -> crate::hardware_spec::CpuHardwareSpec {
        crate::hardware_spec::CpuHardwareSpec::probe()
    }

    /// Return the probed CPU NUMA topology snapshot.
    pub fn topology(&self) -> crate::topology::CpuNumaTopology {
        crate::topology::CpuNumaTopology::probe()
    }

    /// Generate a hardware-fingerprinted cache key for primitive autotuning.
    pub fn cache_key(&self, entry: &str, source_hash: u64) -> crate::cache::CpuCacheKey {
        let spec = self.hardware_spec();
        crate::cache::CpuCacheKey::from_spec(entry, &spec, source_hash)
    }

    /// Begin capturing operations into a CPU computation graph under `key`.
    pub fn begin_graph_capture(&self, key: &str) -> Result<()> {
        self.graphs.begin_capture(key)
    }

    /// End the active graph capture session and save the graph under `key`.
    pub fn end_graph_capture(&self, key: &str) -> Result<()> {
        self.graphs.end_capture(key)
    }

    /// Replay a previously captured graph. Returns `Ok(true)` if replayed, `Ok(false)` if key not found.
    pub fn replay_graph(&self, key: &str) -> Result<bool> {
        self.graphs.replay(key)
    }

    /// Check if graph capture is currently active.
    pub fn is_capturing(&self) -> bool {
        self.graphs.is_capturing()
    }

    /// Record an operation closure into the current active graph capture session.
    pub fn record_op<F>(&self, op: F)
    where
        F: Fn() -> Result<()> + Send + Sync + 'static,
    {
        self.graphs.record_op(op);
    }
}

/// Dequantize a packed K/V cache tensor of layout `[kv_seq_len, num_kv_heads, head_dim]` (8-bit: 1 elem/byte; 4-bit:
/// 2 elems/byte) using per-row f32 scales into a row-major f32 buffer the reference attention can consume.
fn dequant_packed_kv(
    packed: &CpuStorage,
    scales: &CpuStorage,
    num_kv_heads: usize,
    kv_seq_len: usize,
    head_dim: usize,
    quant_bits: u32,
) -> Result<Vec<f32>> {
    let bytes = packed
        .raw_bytes
        .as_ref()
        .map(|b| (**b).clone())
        .unwrap_or_else(|| packed.data().iter().map(|&f| f as u8).collect());
    let scale_data = scales.data();
    let rows = kv_seq_len * num_kv_heads;
    let elems_per_row = head_dim;
    let total = rows * elems_per_row;
    let mut out = vec![0.0f32; total];

    // Q4KHalf (WI-3, kernel quant_format==3): self-contained per-row
    // sub-block quantization — CPU-side mirror of the ROCm kernel branch.
    if quant_bits == 3 {
        let row_bytes = grim_quant::q4khalf_row_bytes(head_dim);
        for r in 0..rows {
            let row = bytes
                .get(r * row_bytes..(r + 1) * row_bytes)
                .ok_or(Error::Shape(
                    "kv_dequant_attention: q4kh row out of range".into(),
                ))?;
            let deq = grim_quant::dequant_q4khalf(row, head_dim)?;
            out[r * elems_per_row..r * elems_per_row + head_dim].copy_from_slice(&deq);
        }
        return Ok(out);
    }

    if quant_bits == 8 {
        for r in 0..rows {
            let s = scale_data.get(r).copied().unwrap_or(1.0f32);
            for d in 0..elems_per_row {
                let b = *bytes.get(r * elems_per_row + d).unwrap_or(&0);
                out[r * elems_per_row + d] = (b as i8) as f32 * s;
            }
        }
    } else if quant_bits == 4 {
        // 4-bit: two values per byte (low nibble first, then high nibble).
        for r in 0..rows {
            let s = scale_data.get(r).copied().unwrap_or(1.0f32);
            for d in 0..elems_per_row {
                let byte = *bytes.get(r * elems_per_row / 2 + d / 2).unwrap_or(&0);
                let nibble = if d % 2 == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let signed = ((nibble as i8) << 4) >> 4; // sign-extend 4-bit
                out[r * elems_per_row + d] = signed as f32 * s;
            }
        }
    } else {
        // Every other width used to fall through to the 4-bit loop, so an
        // unrecognised `quant_bits` silently produced nibbles. Refuse instead:
        // a wrong-width decode is indistinguishable from a real cache.
        return Err(Error::Backend(format!(
            "kv_dequant_attention: quant_bits {quant_bits} has no host decode \
             (supported: 3 = Q4KHalf, 4, 8)"
        )));
    }
    Ok(out)
}

impl CpuDevice {
    /// Shared scalar GQA attention core with optional ALiBi bias.
    /// Used by both the plain and ALiBi trait methods so the reference math stays in.
    #[allow(clippy::too_many_arguments)]
    /// Validate attention operand shapes shared by the strict and fast paths
    /// and return `(seq_len, num_heads, head_dim)`.
    ///
    /// `out_shape` may be 3-D `[seq, heads, hd]` or the flat `[seq,
    /// heads*hd]` form the KV-arena path uses. K/V may be per-head 3-D or the
    /// packed arena `[rows, kv_heads*hd]` - the kernel indexes both with
    /// `kv_stride = kv_heads*hd`.
    fn qkv_attention_geometry(
        q_dims: &[usize],
        k_dims: &[usize],
        v_dims: &[usize],
        num_kv_heads: usize,
        kv_seq_len: usize,
        out_dims: &[usize],
    ) -> Result<(usize, usize, usize)> {
        if q_dims.len() < 2 || k_dims.len() < 2 || v_dims.len() < 2 {
            return Err(Error::Shape("qkv_attention: q/k/v must be >= 2-D".into()));
        }
        if num_kv_heads == 0 {
            return Err(Error::Shape("qkv_attention: num_kv_heads must be > 0".into()));
        }
        let (seq_len, num_heads, head_dim) = match out_dims.len() {
            3 => (out_dims[0], out_dims[1], out_dims[2]),
            2 => {
                // Recover head_dim the way the ROCm path does: from q when it
                // is per-head, otherwise from K.
                let head_dim = if q_dims.len() == 3 {
                    q_dims[2]
                } else {
                    let k_last = k_dims[k_dims.len() - 1];
                    if k_last % num_kv_heads != 0 {
                        return Err(Error::Shape(
                            "qkv_attention: cannot derive head_dim from k".into(),
                        ));
                    }
                    k_last / num_kv_heads
                };
                if head_dim == 0 || out_dims[1] % head_dim != 0 {
                    return Err(Error::Shape("qkv_attention: out_shape mismatch".into()));
                }
                (out_dims[0], out_dims[1] / head_dim, head_dim)
            }
            _ => return Err(Error::Shape("qkv_attention: out_shape mismatch".into())),
        };
        if num_heads == 0 || head_dim == 0 {
            return Err(Error::Shape("qkv_attention: empty head geometry".into()));
        }
        // q must agree with the geometry derived from out_shape.
        let q_agrees = if q_dims.len() == 3 {
            q_dims[0] == seq_len && q_dims[1] == num_heads && q_dims[2] == head_dim
        } else {
            q_dims[0] == seq_len && q_dims[1] == num_heads * head_dim
        };
        if !q_agrees {
            return Err(Error::Shape(
                "qkv_attention: q shape disagrees with out_shape".into(),
            ));
        }
        let packed = num_kv_heads * head_dim;
        let k_last = k_dims[k_dims.len() - 1];
        let v_last = v_dims[v_dims.len() - 1];
        if !(k_last == head_dim || k_last == packed) || !(v_last == head_dim || v_last == packed) {
            return Err(Error::Shape(
                "qkv_attention: k/v last dim must match head_dim".into(),
            ));
        }
        // The kernel reads rows 0..kv_seq_len.
        if k_dims[0] < kv_seq_len || v_dims[0] < kv_seq_len {
            return Err(Error::Shape(
                "qkv_attention: k/v rows shorter than kv_seq_len".into(),
            ));
        }
        if num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(
                "qkv_attention: num_heads must be multiple of num_kv_heads".into(),
            ));
        }
        Ok((seq_len, num_heads, head_dim))
    }

    fn qkv_attention_inner(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        alibi: Option<&[f32]>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_st = a_storage(q)?;
        let k_st = a_storage(k)?;
        let v_st = a_storage(v)?;
        let (seq_len, num_heads, head_dim) = Self::qkv_attention_geometry(
            q_st.shape().dims(),
            k_st.shape().dims(),
            v_st.shape().dims(),
            num_kv_heads,
            kv_seq_len,
            out_shape.dims(),
        )?;
        if kv_seq_len == 0 {
            // Attention over an empty history is zero, not a panic.
            return Ok((
                Box::new(CpuStorage::new(
                    vec![0.0; seq_len * num_heads * head_dim],
                    Shape::new(vec![seq_len, num_heads * head_dim]),
                    DType::F32,
                )),
                Box::new(ReadyHandle),
            ));
        }
        let qd = q_st.data();
        let kd = k_st.data();
        let vd = v_st.data();
        let kv_stride = num_kv_heads * head_dim;
        let num_head_dims = num_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; seq_len * num_head_dims];

        for h in 0..num_heads {
            let kvh = (h * num_kv_heads) / num_heads;
            for t in 0..seq_len {
                let q_abs = cache_offset as usize + t;
                let window_start = if let Some(w) = window {
                    (q_abs + 1).saturating_sub(w)
                } else {
                    0
                };
                // Online (streaming) softmax: one pass over the KV range with a
                // running max/sum and a running value accumulator. The previous
                // two-pass form allocated a `Vec<f32>` of `kv_seq_len` per
                // (head, query) and then re-read the whole KV range to weight V;
                // this touches each row once and allocates nothing.
                //
                // `strict_kernels::strict_attention_partial_online` is the
                // shipped reference for exactly this recurrence and is used as
                // the oracle in `qkv_attention_online_matches_the_partial_oracle`.
                // It is not called here because it has no ALiBi or logit-softcap
                // input, both of which this path supports.
                let cap = attn_logit_softcap();
                let q_base = t * num_head_dims + h * head_dim;
                let mut running_max = f32::NEG_INFINITY;
                let mut running_sum = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for t2 in window_start..=q_abs.min(kv_seq_len - 1) {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qd[q_base + d] * kd[t2 * kv_stride + kvh * head_dim + d];
                    }
                    let bias = match alibi {
                        Some(slopes) => slopes[h] * (t2 as f32 - q_abs as f32),
                        None => 0.0,
                    };
                    let mut sc = dot * scale + bias;
                    if cap > 0.0 {
                        sc = cap * (sc / cap).tanh();
                    }
                    let new_max = if sc > running_max { sc } else { running_max };
                    let alpha = (running_max - new_max).exp();
                    let beta = (sc - new_max).exp();
                    running_sum = running_sum * alpha + beta;
                    running_max = new_max;
                    let v_row = &vd[t2 * kv_stride + kvh * head_dim..];
                    for (d, a) in acc.iter_mut().enumerate() {
                        *a = *a * alpha + beta * v_row[d];
                    }
                }
                let inv_sum = if running_sum > 0.0 {
                    1.0 / running_sum
                } else {
                    0.0
                };
                for (d, a) in acc.iter().enumerate() {
                    out[q_base + d] = a * inv_sum;
                }
            }
        }
        // WI-E3/E6 fix: the data is written flat [seq_len, num_head_dims]; returning it with the 3-D
        // out_shape made downstream Linear::forward see a non-2-D operand and fail with "matmul expects 2-D inputs".
        let flat_shape = Shape::new(vec![seq_len, num_head_dims]);
        Ok((
            Box::new(CpuStorage::new(out, flat_shape, DType::F32)),
            Box::new(ReadyHandle),
        ))
    }
}

impl CoreTensorOps for CpuDevice {
    /// Device-side 2-D transpose: pure re-indexing on the host-resident CPU
    /// buffer — no data conversion, no second upload (B5).
    fn transpose_2d(
        &self,
        x: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let xs = a_storage(x)?;
        if xs.shape().elem_count() != rows * cols {
            return Err(Error::Shape(format!(
                "transpose_2d: storage holds {} elements, expected {rows}×{cols}",
                xs.shape().elem_count()
            )));
        }
        let data = xs.data();
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = data[r * cols + c];
            }
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        ensure_cpu_native(&dtype)?;
        let n = shape.elem_count();
        Ok(Box::new(CpuStorage::new(
            vec![0.0; n],
            shape.clone(),
            dtype,
        )))
    }

    fn matmul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a = a_storage(a)?;
        let b = b_storage(b)?;
        let a_dims = a.shape().dims();
        let b_dims = b.shape().dims();
        if a_dims.len() != 2 || b_dims.len() != 2 {
            if std::env::var_os("GRIM_MATMUL_TRACE").is_some() {
                panic!(
                    "[matmul-trace] rank>2 operand: a={:?} b={:?}",
                    a.shape().dims(),
                    b.shape().dims()
                );
            }
            return Err(Error::Shape("matmul expects 2-D inputs".into()));
        }
        let (m, k) = (a_dims[0], a_dims[1]);
        // SPEED-ROC-16: `b` is the natural weight (N, K); matmul computes C = A @ B^T.
        let (n, k2) = (b_dims[0], b_dims[1]);
        if k != k2 {
            return Err(Error::ShapeMismatch {
                expected: a_dims.to_vec(),
                got: b_dims.to_vec(),
            });
        }
        if out_shape.dims() != [m, n] {
            return Err(Error::Shape(format!(
                "expected out [{m},{n}], got {out_shape:?}"
            )));
        }
        let mut out = vec![0.0f32; m * n];
        // SPEED-ROC-16: C = A @ B^T with B stored (N, K).  out[i,j] = sum_k A[i,k]*B[j,k].
        // Routed through `gemm_b_transposed_dispatch_tiered` so M=1 hits the GEMV dot and
        // M>1 hits the blocked SIMD kernel; this used to be the scalar triple loop.
        gemm_b_transposed_dispatch_tiered(
            a.data(),
            b.data(),
            &mut out,
            m,
            n,
            k,
            self.tier_for("matmul"),
        );
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn add(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a = a_storage(a)?;
        let b = b_storage(b)?;
        if !a.shape().broadcast_compatible(b.shape()) || !a.shape().broadcast_compatible(out_shape)
        {
            return Err(Error::Shape("add: broadcast shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let aa = a.data();
        let bb = b.data();
        let sa = a.shape().dims();
        let sb = b.shape().dims();
        let out_dims = out_shape.dims();
        for (i, o) in out.iter_mut().enumerate() {
            *o = aa[broadcast_index(i, sa, out_dims)] + bb[broadcast_index(i, sb, out_dims)];
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn mul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a = a_storage(a)?;
        let b = b_storage(b)?;
        if !a.shape().broadcast_compatible(b.shape()) || !a.shape().broadcast_compatible(out_shape)
        {
            return Err(Error::Shape("mul: broadcast shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let aa = a.data();
        let bb = b.data();
        let sa = a.shape().dims();
        let sb = b.shape().dims();
        let out_dims = out_shape.dims();
        for (i, o) in out.iter_mut().enumerate() {
            *o = aa[broadcast_index(i, sa, out_dims)] * bb[broadcast_index(i, sb, out_dims)];
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn silu_mul(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let g = a_storage(gate)?;
        let u = a_storage(up)?;
        if g.shape() != u.shape() || g.shape() != out_shape {
            return Err(Error::Shape("silu_mul: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        for (i, o) in out.iter_mut().enumerate() {
            let x = g.data()[i];
            let silu = x / (1.0 + (-x).exp());
            *o = silu * u.data()[i];
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn rms_norm(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        let w = a_storage(weight)?;
        // The storage may carry a different shape than the tensor view (e.g.
        // a zero-copy relabel like QK-norm's (B,S,num_heads*head_dim)->(B*S*num_heads, head_dim)).
        if x.shape().elem_count() != out_shape.elem_count() || out_shape.rank() != 2 {
            return Err(Error::Shape("rms_norm: shape mismatch".into()));
        }
        if w.shape().rank() != 1 {
            return Err(Error::Shape("rms_norm: weight must be 1-D".into()));
        }
        let dim = out_shape.dims().last().copied().unwrap_or(0);
        if w.shape().elem_count() != dim {
            return Err(Error::Shape("rms_norm: weight size mismatch".into()));
        }
        let n_rows = x.shape().elem_count() / dim;
        let xd = x.data();
        // Elementwise-INT8 weight (ForestRaven framed blob: [u64 codes_len]
        // [i8 codes][u64 scales_len][f32 scales], one scale for the whole
        // 1-D weight): dequant inline, then the plain f32 path. The packed
        // storage is detectable by its dtype — data() returns the packed
        // bytes for a Block(Int8PerChannel) storage.
        if matches!(
            w.dtype().storage,
            grim_tensor::dtype::Storage::Block(grim_tensor::dtype::BlockDtype::Int8PerChannel)
        ) {
            let packed: &[u8] = w
                .as_any()
                .downcast_ref::<CpuStorage>()
                .and_then(|cs| cs.raw_bytes.as_deref())
                .map(|a| a.as_slice())
                .unwrap_or(&[]);
            if packed.len() < 16 + dim + 8 {
                return Err(Error::Shape(
                    "rms_norm: INT8 weight blob shorter than its frame".into(),
                ));
            }
            let codes_len = u64::from_le_bytes(packed[0..8].try_into().unwrap()) as usize;
            if codes_len != dim {
                return Err(Error::Shape(format!(
                    "rms_norm: INT8 codes_len {codes_len} != dim {dim}"
                )));
            }
            let codes = &packed[8..8 + dim];
            let scales_off = 8 + dim + 8;
            let w_scale =
                f32::from_le_bytes(packed[scales_off..scales_off + 4].try_into().unwrap());
            let mut out = vec![0.0f32; n_rows * dim];
            for r in 0..n_rows {
                let row = &xd[r * dim..(r + 1) * dim];
                let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
                let scale = 1.0 / (mean_sq + eps).sqrt();
                for c in 0..dim {
                    out[r * dim + c] = row[c] * scale * (w_scale * codes[c] as i8 as f32);
                }
            }
            return Ok((
                Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
                Box::new(ReadyHandle),
            ));
        }
        let wd = w.data();
        let mut out = vec![0.0f32; n_rows * dim];
        for r in 0..n_rows {
            let row = &xd[r * dim..(r + 1) * dim];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let scale = 1.0 / (mean_sq + eps).sqrt();
            for c in 0..dim {
                out[r * dim + c] = row[c] * scale * wd[c];
            }
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn softmax(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        if x.shape() != out_shape {
            return Err(Error::Shape("softmax: x/out mismatch".into()));
        }
        let dim = out_shape.dims().last().copied().unwrap_or(0);
        let n_rows = x.shape().elem_count() / dim;
        let xd = x.data();
        let mut out = vec![0.0f32; n_rows * dim];
        for r in 0..n_rows {
            let row = &xd[r * dim..(r + 1) * dim];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..dim {
                let e = (row[c] - mx).exp();
                out[r * dim + c] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for c in 0..dim {
                out[r * dim + c] *= inv;
            }
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn embedding(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let w = a_storage(weight)?;
        if w.shape().rank() != 2 {
            return Err(Error::Shape("embedding: weight must be 2-D".into()));
        }
        let vocab = w.shape().dim(0)?;
        let dim = w.shape().dim(1)?;
        if indices.len() * dim != out_shape.elem_count() {
            return Err(Error::Shape("embedding: out size mismatch".into()));
        }
        let wd = w.data();
        let mut out = vec![0.0f32; indices.len() * dim];
        for (i, &tok) in indices.iter().enumerate() {
            let tok = tok as usize;
            if tok >= vocab {
                return Err(Error::IndexOutOfBounds(format!(
                    "token {tok} >= vocab {vocab}"
                )));
            }
            out[i * dim..(i + 1) * dim].copy_from_slice(&wd[tok * dim..(tok + 1) * dim]);
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    /// Packed embedding gather (A2): rows stay packed (`raw_bytes`) and are
    /// dequantized on read — O(dim) per token instead of O(vocab*dim) at load.
    /// Same oracle as `quantized_matmul` (`grim_quant::dequant_*`), so gather
    /// agrees with matmul by construction. Schemes mirror
    /// `embedding_has_packed_gather`: Q4K + IQ3S only; IQ2S stays excluded
    /// (unverified decoder — see modules.rs note).
    fn embedding_packed(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out_shape: &Shape,
        dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        use grim_tensor::dtype::KQuantScheme;
        let w = a_storage(weight)?;
        if w.shape().rank() != 2 {
            return Err(Error::Shape("embedding_packed: weight must be 2-D".into()));
        }
        let vocab = w.shape().dim(0)?;
        let wdim = w.shape().dim(1)?;
        if wdim != dim {
            return Err(Error::Shape(format!(
                "embedding_packed: weight width {wdim} != dim {dim}"
            )));
        }
        let out_dims = out_shape.dims();
        if out_dims.len() != 2 || out_dims[1] != dim || out_dims[0] != indices.len() {
            return Err(Error::Shape(
                "embedding_packed: out must be [n, dim]".into(),
            ));
        }
        let scheme = match &w.dtype().storage {
            Storage::KQuant(s) => *s,
            other => {
                return Err(Error::Backend(format!(
                    "embedding_packed: weight storage is {other:?}, expected a K-quant scheme"
                )));
            }
        };
        // Rows must be whole super-blocks; the block width is per scheme, so a
        // single hard-coded 256 rejected every format whose block is 32 (Q8_0)
        // or 64 (Q2_0) and accepted none of the IQ family's 256-wide blocks
        // that do have a decoder. Reject misaligned rows rather than read them.
        let block = kquant_block_width(scheme).ok_or_else(|| {
            Error::Unimplemented(format!("embedding_packed: no CPU gather for {scheme:?}"))
        })?;
        if dim == 0 || dim % block != 0 {
            return Err(Error::Shape(format!(
                "embedding_packed: dim {dim} must be a non-zero multiple of {block} for {scheme:?}"
            )));
        }
        let raw = w.raw_bytes.as_deref().ok_or_else(|| {
            Error::Backend("embedding_packed: packed table has no raw_bytes".into())
        })?;
        let row_bytes = w.dtype().expected_bytes(dim);
        if raw.len() % row_bytes != 0 {
            return Err(Error::Shape(format!(
                "embedding_packed: packed table of {} B is not a whole number of {row_bytes}-B rows",
                raw.len()
            )));
        }
        let rows = raw.len() / row_bytes;
        if rows != vocab {
            return Err(Error::Shape(format!(
                "embedding_packed: {rows} packed rows != vocab {vocab}"
            )));
        }
        if let Some(bad) = indices.iter().find(|&&t| (t as usize) >= rows) {
            return Err(Error::IndexOutOfBounds(format!(
                "token {bad} >= vocab {rows}"
            )));
        }
        let mut out = vec![0.0f32; indices.len() * dim];
        for (i, &tok) in indices.iter().enumerate() {
            let row = &raw[(tok as usize) * row_bytes..(tok as usize + 1) * row_bytes];
            let deq = match scheme {
                KQuantScheme::Q4K => grim_quant::dequant_q4k(row, dim),
                KQuantScheme::IQ3S => grim_quant::dequant_iq3s(row, dim),
                KQuantScheme::Q6K => grim_quant::dequant_q6k(row, dim),
                KQuantScheme::Q5K => grim_quant::dequant_q5k(row, dim),
                KQuantScheme::Q2K => grim_quant::dequant_q2k(row, dim),
                KQuantScheme::Q3K => grim_quant::dequant_q3k(row, dim),
                KQuantScheme::Q80 => grim_quant::dequant_q80(row, dim),
                KQuantScheme::Q2_0 => grim_quant::dequant_q2_0(row, dim),
                KQuantScheme::IQ4NL => grim_quant::dequant_iq4nl(row, dim),
                KQuantScheme::IQ4XS => grim_quant::dequant_iq4xs(row, dim),
                KQuantScheme::IQ3XXS => grim_quant::dequant_iq3xxs(row, dim),
                KQuantScheme::IQ2XXS => grim_quant::dequant_iq2xxs(row, dim),
                KQuantScheme::IQ2XS => grim_quant::dequant_iq2xs(row, dim),
                KQuantScheme::IQ2S => grim_quant::dequant_iq2s(row, dim),
                KQuantScheme::IQ1S => grim_quant::dequant_iq1s(row, dim),
                KQuantScheme::IQ1M => grim_quant::dequant_iq1_m(row, dim),
                KQuantScheme::GsqRco3p5 => grim_quant::dequant_gsq_rco_3p5(row, dim),
            }
            .map_err(|e| Error::Backend(format!("embedding_packed {scheme:?} dequant: {e}")))?;
            out[i * dim..(i + 1) * dim].copy_from_slice(&deq[..dim]);
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn from_cpu(
        &self,
        data: &[f32],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        ensure_cpu_native(&dtype)?;
        if data.len() != shape.elem_count() {
            return Err(Error::ShapeMismatch {
                expected: vec![shape.elem_count()],
                got: vec![data.len()],
            });
        }
        Ok(Box::new(CpuStorage::new(
            data.to_vec(),
            shape.clone(),
            dtype,
        )))
    }

    fn advise(
        &self,
        _storage: &dyn BackendStorage,
        _advice: grim_tensor::backend::MemAdvice,
    ) -> Result<()> {
        Ok(())
    }
}

impl ElementwiseOps for CpuDevice {
    fn row_scale(
        &self,
        x: &dyn BackendStorage,
        scale: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        let s = a_storage(scale)?;
        if x.data().len() != rows * cols {
            return Err(Error::Shape(format!(
                "row_scale: x holds {} elements, expected {rows}x{cols}",
                x.data().len()
            )));
        }
        if s.data().len() < rows {
            return Err(Error::Shape(format!(
                "row_scale: scale holds {} elements, expected {rows}",
                s.data().len()
            )));
        }
        let xd = x.data();
        let sd = s.data();
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let sval = sd[r];
            let (src, dst) = (r * cols, r * cols);
            for c in 0..cols {
                out[dst + c] = xd[src + c] * sval;
            }
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn narrow_rows(
        &self,
        x: &dyn BackendStorage,
        start_row: usize,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        let total = x.data().len();
        if (start_row + rows) * cols > total {
            return Err(Error::Shape(format!(
                "narrow_rows: rows [{start_row}, {}) of {cols} exceed {total} elements",
                start_row + rows
            )));
        }
        let xd = x.data();
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let src = (start_row + r) * cols;
            let dst = r * cols;
            out[dst..dst + cols].copy_from_slice(&xd[src..src + cols]);
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    // `write_rows` was originally refused on the grounds that CPU storage is an
    // immutably shared `Arc<Vec<f32>>` with nowhere for an in-place row write to
    // land. The trait hands us `&mut dyn BackendStorage`, so `Arc::make_mut`
    // gives copy-on-write semantics instead: a shared buffer is cloned before
    // the write, an unshared one is written in place. No unsafe, no refusal.
    // This is what speculative decoding needs (`grim-engine/src/engine/speculative.rs:250`).

    fn write_rows(
        &self,
        dst: &mut dyn BackendStorage,
        start_row: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let src_st = a_storage(src)?;
        let src_data = src_st.data();
        if rows * cols > src_data.len() {
            return Err(Error::Shape(format!(
                "write_rows: source has {} elements, need {} ({rows} rows x {cols} cols)",
                src_data.len(),
                rows * cols
            )));
        }
        let dst_st = dst
            .as_any_mut()
            .and_then(|a| a.downcast_mut::<CpuStorage>())
            .ok_or_else(|| Error::Backend("write_rows: dst is not CpuStorage".into()))?;
        let end = (start_row + rows) * cols;
        if end > dst_st.data.len() {
            return Err(Error::IndexOutOfBounds(format!(
                "write_rows: rows [{start_row}, {}) of {cols} exceed {} elements",
                start_row + rows,
                dst_st.data.len()
            )));
        }
        let buf = Arc::make_mut(&mut dst_st.data);
        for r in 0..rows {
            let src = r * cols;
            let dst = (start_row + r) * cols;
            buf[dst..dst + cols].copy_from_slice(&src_data[src..src + cols]);
        }
        Ok(Box::new(ReadyHandle))
    }

    fn mul_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        if x.shape() != out_shape {
            return Err(Error::Shape("mul_scalar: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let xd = x.data();
        for (i, o) in out.iter_mut().enumerate() {
            *o = xd[i] * scalar;
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn add_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        if x.shape() != out_shape {
            return Err(Error::Shape("add_scalar: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let xd = x.data();
        for (i, o) in out.iter_mut().enumerate() {
            *o = xd[i] + scalar;
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn sub_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        if x.shape() != out_shape {
            return Err(Error::Shape("sub_scalar: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let xd = x.data();
        for (i, o) in out.iter_mut().enumerate() {
            *o = xd[i] - scalar;
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn div_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        if x.shape() != out_shape {
            return Err(Error::Shape("div_scalar: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let xd = x.data();
        let inv_scalar = 1.0 / scalar;
        for (i, o) in out.iter_mut().enumerate() {
            *o = xd[i] * inv_scalar;
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn sqrt(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        if x.shape() != out_shape {
            return Err(Error::Shape("sqrt: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let xd = x.data();
        for (i, o) in out.iter_mut().enumerate() {
            *o = xd[i].sqrt();
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn recip(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x = a_storage(x)?;
        if x.shape() != out_shape {
            return Err(Error::Shape("recip: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let mut out = vec![0.0f32; n];
        let xd = x.data();
        for (i, o) in out.iter_mut().enumerate() {
            *o = 1.0 / xd[i];
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }
}

impl SamplingOps for CpuDevice {
    /// Host-side sampling with a repeat penalty.
    ///
    /// The penalty rule is `grim_tensor::apply_repeat_penalty` — the same
    /// function `grim_core::sampler` and the ROCm device sampler use — so the
    /// three paths cannot drift. Penalising a copy of the logits and then
    /// delegating to the trait's own `sample_on_device` keeps one sampling
    /// implementation rather than two that must be kept in step.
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
        let raw = logits.to_cpu_vec_f32()?;
        if raw.is_empty() {
            return Err(Error::Backend(
                "sample_on_device_with_penalty: empty logits".into(),
            ));
        }
        let penalised = grim_tensor::apply_repeat_penalty(&raw, repeat_penalty, history);
        let storage = CpuStorage::new(penalised, Shape::new(vec![raw.len()]), DType::F32);
        self.sample_on_device(&storage, temperature, top_p, top_k, seed)
    }
}

impl AttentionOps for CpuDevice {
    fn sage_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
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

    /// Task 2.3 follow-up: CPU paged-quant attention. Dequantizes the packed
    /// KV pages on the host (WhiteCrow/Int8/Fp8E4M3 — the formats with host
    /// dequants), then runs standard causal GQA attention for the single
    /// decode query. Correctness-first; the CPU paged path is a correctness
    /// reference for the ROCm kernels, not a performance path.
    #[allow(clippy::too_many_arguments)]
    fn qkv_attention_paged_quant(
        &self,
        q: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        k_pages: &dyn BackendStorage,
        v_pages: &dyn BackendStorage,
        num_kv_heads: usize,
        _max_blocks: usize,
        _page_size: usize,
        kv_seq_len: usize,
        _cache_offset: u32,
        out_shape: &Shape,
        quant_format: grim_tensor::PagedKvQuantFormat,
        k_scale: f32,
        v_scale: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        use grim_tensor::PagedKvQuantFormat as F;
        let q_st = a_storage(q)?;
        let head_dim = out_shape.dims().last().copied().unwrap_or(0);
        let num_heads = out_shape.dims().get(1).copied().unwrap_or(0);
        let kv_dim = num_kv_heads * head_dim;
        let n_values = kv_seq_len * kv_dim;

        // Physical row of logical position p from the (u32-word) block table.
        let table_bits = block_tables.to_cpu_vec_f32()?;
        let word = |i: usize| -> usize { table_bits[i].to_bits() as usize };
        let phys_row = |p: usize| -> usize {
            // Table entries are (block_id, page_size) u32 pairs; logical p
            // lives at block_table[p / page_size] * page_size + (p % page_size)
            // (see gather_paged_history). The second word is the PAGE SIZE,
            // not a slot index.
            let (block_id, ps) = (word(p * 2), word(p * 2 + 1));
            block_id * ps + (p % ps.max(1))
        };

        // Dequantize the first n_values of each page buffer into f32 rows.
        let kb = a_storage(k_pages)?
            .raw_bytes
            .as_deref()
            .ok_or_else(|| Error::Backend("paged_quant(cpu): k_pages has no raw_bytes".into()))?;
        let vb = a_storage(v_pages)?
            .raw_bytes
            .as_deref()
            .ok_or_else(|| Error::Backend("paged_quant(cpu): v_pages has no raw_bytes".into()))?;
        let deq = |bytes: &[u8], scale: f32| -> Result<Vec<f32>> {
            let vals = match quant_format {
                F::WhiteCrow => grim_quant::dequant_whitecrow(bytes, n_values)?,
                F::Int8 => bytes[..n_values]
                    .iter()
                    .map(|&c| (c as i8 as f32) * scale)
                    .collect(),
                F::Fp8E4M3 => grim_quant::dequant_fp8(bytes, n_values)?
                    .into_iter()
                    .map(|x| x * scale)
                    .collect(),
                other => {
                    return Err(Error::Backend(format!(
                        "paged_quant(cpu): format {other:?} has no host dequant"
                    )));
                }
            };
            Ok(vals)
        };
        let k_vals = deq(kb, k_scale)?;
        let v_vals = deq(vb, v_scale)?;

        let q_data = q_st.data();
        let heads_per_kv = (num_heads / num_kv_heads).max(1);
        let inv_sqrt = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; num_heads * head_dim];
        for h in 0..num_heads {
            let h_kv = h / heads_per_kv;
            let q_row = &q_data[h * head_dim..(h + 1) * head_dim];
            // Online (streaming) softmax over the live KV range, in ascending
            // logical order — the same order and recurrence as
            // `qkv_attention_inner` and `qkv_attention_paged`. The previous form
            // materialised a `scores` Vec of `kv_seq_len` per head and then read
            // the whole V range a second time.
            let mut running_max = f32::NEG_INFINITY;
            let mut running_sum = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];
            for s in 0..kv_seq_len {
                let row = phys_row(s) * kv_dim + h_kv * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_vals[row + d];
                }
                let sc = dot * inv_sqrt;
                let new_max = if sc > running_max { sc } else { running_max };
                let alpha = (running_max - new_max).exp();
                let beta = (sc - new_max).exp();
                running_sum = running_sum * alpha + beta;
                running_max = new_max;
                for (d, a) in acc.iter_mut().enumerate() {
                    *a = *a * alpha + beta * v_vals[row + d];
                }
            }
            let inv_sum = if running_sum > 0.0 {
                1.0 / running_sum
            } else {
                0.0
            };
            for (d, a) in acc.iter().enumerate() {
                out[h * head_dim + d] = a * inv_sum;
            }
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn rope(
        &self,
        x: &dyn BackendStorage,
        positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_st = a_storage(x)?;
        let dims = out_shape.dims().to_vec();
        if dims.len() != 3 || dims[2] != cfg.dim {
            return Err(Error::Shape(format!(
                "RoPE expects (B,S,D={}), got {:?}",
                cfg.dim, dims
            )));
        }
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let rotary_dim = cfg.rotary_dim.min(d);
        let rotary_half = rotary_dim / 2;

        let inv_freq: Vec<f32> = (0..rotary_half)
            .map(|i| {
                // ggml semantics: the exponent denominator is the ROTARY
                // dimension count (rotary_dim), not the full head dim — the
                // two only coincide for full-rotary models (see the long
                // comment in grim-backend-rocm's yarn_inv_freq_and_mscale).
                let freq = 1.0 / cfg.base.powf((2 * i) as f32 / rotary_dim as f32);
                if let Some(yarn) = &cfg.yarn {
                    // llama.cpp's YaRN ramp (ggml-cpu/ops.cpp `rope_yarn`) — a
                    // ramp over the DIMENSION INDEX with bounds from
                    // ggml_rope_yarn_corr_dims, not the HF wavelength form.
                    // The two disagree by ~29% on the rotated components for
                    // Xing4.0 (measured against the reference's own dumps).
                    // ggml_rope_yarn_corr_dims uses n_dims (= n_rot, the
                    // rotary count) for both the multiplier and the high
                    // clamp — matching the freq-denominator fix.
                    let corr = |n_rot: f32| {
                        (rotary_dim as f32)
                            * ((yarn.original_max_pos as f32
                                / (n_rot * 2.0 * std::f32::consts::PI))
                                .ln())
                            / (2.0 * cfg.base.ln())
                    };
                    let low = corr(yarn.beta_fast).floor().max(0.0);
                    let high = corr(yarn.beta_slow)
                        .ceil()
                        .min((rotary_dim.saturating_sub(1)) as f32);
                    let t = (i as f32 - low) / (high - low).max(0.001);
                    let ramp = 1.0 - t.clamp(0.0, 1.0);
                    (freq / yarn.factor) * (1.0 - ramp) + freq * ramp
                } else {
                    freq
                }
            })
            .collect();

        let mscale = cfg.yarn.as_ref().map_or(1.0, |y| {
            y.rope_mscale.unwrap_or(y.attention_factor) * (1.0 + 0.1 * (y.factor).ln())
        });
        let mut src = x_st.data().to_vec();

        for bi in 0..b {
            for si in 0..s {
                let pos = positions.get(si).copied().unwrap_or(si as u32) as f32;
                let base_index = (bi * s + si) * d;
                let mut cos_p = vec![0.0f32; rotary_half];
                let mut sin_p = vec![0.0f32; rotary_half];
                for i in 0..rotary_half {
                    let a = pos * inv_freq[i];
                    cos_p[i] = a.cos() * mscale;
                    sin_p[i] = a.sin() * mscale;
                }
                if cfg.interleaved {
                    for i in 0..rotary_half {
                        let x1 = src[base_index + 2 * i];
                        let x2 = src[base_index + 2 * i + 1];
                        src[base_index + 2 * i] = x1 * cos_p[i] - x2 * sin_p[i];
                        src[base_index + 2 * i + 1] = x1 * sin_p[i] + x2 * cos_p[i];
                    }
                } else {
                    // Half-split (GPT-NeoX / llama.cpp LFM2): pairs (i, i + rotary_half).
                    for i in 0..rotary_half {
                        let x1 = src[base_index + i];
                        let x2 = src[base_index + i + rotary_half];
                        src[base_index + i] = x1 * cos_p[i] - x2 * sin_p[i];
                        src[base_index + i + rotary_half] = x1 * sin_p[i] + x2 * cos_p[i];
                    }
                }
            }
        }
        Ok((
            Box::new(CpuStorage::new(src, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn rerope(
        &self,
        k: &dyn BackendStorage,
        old_positions: &[u32],
        new_positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let k_st = a_storage(k)?;
        let dims = out_shape.dims().to_vec();
        if dims.len() != 3 || dims[2] != cfg.dim {
            return Err(Error::Shape(format!(
                "Re-RoPE expects (B,S,D={}), got {:?}",
                cfg.dim, dims
            )));
        }
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let rotary_dim = cfg.rotary_dim.min(d);
        let rotary_half = rotary_dim / 2;

        let inv_freq: Vec<f32> = (0..rotary_half)
            .map(|i| {
                // ggml semantics: the exponent denominator is the ROTARY
                // dimension count (rotary_dim), not the full head dim — the
                // two only coincide for full-rotary models (see the long
                // comment in grim-backend-rocm's yarn_inv_freq_and_mscale).
                let freq = 1.0 / cfg.base.powf((2 * i) as f32 / rotary_dim as f32);
                // llama.cpp's YaRN ramp (ggml-cpu/ops.cpp `rope_yarn`), the
                // same definition `rope` above uses: a ramp over the
                // DIMENSION INDEX with bounds from ggml_rope_yarn_corr_dims
                // — NOT the HF wavelength ramp this site used before the
                // golden standard caught it (verified against the llama.cpp
                // reference dumps on Bonsai-27B, see 528b1508).
                if let Some(yarn) = &cfg.yarn {
                    let corr = |n_rot: f32| {
                        (rotary_dim as f32)
                            * ((yarn.original_max_pos as f32
                                / (n_rot * 2.0 * std::f32::consts::PI))
                                .ln())
                            / (2.0 * cfg.base.ln())
                    };
                    let low = corr(yarn.beta_fast).floor().max(0.0);
                    let high = corr(yarn.beta_slow)
                        .ceil()
                        .min((rotary_dim.saturating_sub(1)) as f32);
                    let t = (i as f32 - low) / (high - low).max(0.001);
                    let ramp = 1.0 - t.clamp(0.0, 1.0);
                    (freq / yarn.factor) * (1.0 - ramp) + freq * ramp
                } else {
                    freq
                }
            })
            .collect();

        let mscale = cfg.yarn.as_ref().map_or(1.0, |y| {
            y.rope_mscale.unwrap_or(y.attention_factor) * (1.0 + 0.1 * (y.factor).ln())
        });
        let mut src = k_st.data().to_vec();

        for bi in 0..b {
            for si in 0..s {
                let p_old = old_positions.get(si).copied().unwrap_or(si as u32) as f32;
                let p_new = new_positions.get(si).copied().unwrap_or(si as u32) as f32;
                let base_index = (bi * s + si) * d;
                let mut old_cos = vec![0.0f32; rotary_half];
                let mut old_sin = vec![0.0f32; rotary_half];
                let mut new_cos = vec![0.0f32; rotary_half];
                let mut new_sin = vec![0.0f32; rotary_half];

                // REROPE IS A PURE ROTATION RETARGETING: the cache holds
                // `M·R(old)·x` (M = the YaRN mscale), and the mscale is
                // already baked into the content — it survives as the
                // overall scale factor. Scaling either table by M multiplies
                // it a second time and breaks the identity
                // rerope(old→new) == rope_at_new. Both sides therefore use
                // the UNSCALED tables. (Caught by the rerope golden
                // standard.)
                let _ = mscale;
                for i in 0..rotary_half {
                    let a_old = p_old * inv_freq[i];
                    old_cos[i] = a_old.cos();
                    old_sin[i] = a_old.sin();

                    let a_new = p_new * inv_freq[i];
                    new_cos[i] = a_new.cos();
                    new_sin[i] = a_new.sin();
                }

                // Pairing follows `cfg.interleaved`, exactly like the
                // forward `rope` above: GPT-J (2i, 2i+1) when set, NeoX
                // half-split (i, i+rotary_half) otherwise. This site
                // previously forced GPT-J pairs on every model — on a
                // half-split config it un-rotated the wrong partners and
                // scrambled K (caught by the rerope golden standard).
                for i in 0..rotary_half {
                    let (a1, a2) = if cfg.interleaved {
                        (base_index + 2 * i, base_index + 2 * i + 1)
                    } else {
                        (base_index + i, base_index + i + rotary_half)
                    };
                    let k1_rot = src[a1];
                    let k2_rot = src[a2];

                    // 1. Un-rotate using old cos/sin (inverse rotation matrix)
                    // Since forward is [cos, -sin; sin, cos], inverse is [cos, sin; -sin, cos]
                    let k1_orig = k1_rot * old_cos[i] + k2_rot * old_sin[i];
                    let k2_orig = -k1_rot * old_sin[i] + k2_rot * old_cos[i];

                    // 2. Re-rotate using new cos/sin
                    src[a1] = k1_orig * new_cos[i] - k2_orig * new_sin[i];
                    src[a2] = k1_orig * new_sin[i] + k2_orig * new_cos[i];
                }
            }
        }
        Ok((
            Box::new(CpuStorage::new(src, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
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
        _out_max: Option<&dyn BackendStorage>,
        _out_sum: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // HW-3: Under `GRIM_DETERMINISM=strict` (no sliding window), route to
        // canonical 1024-key chunked GQA attention for 0-ULP prefill/decode parity.
        if window.is_none() && std::env::var("GRIM_DETERMINISM").as_deref() == Ok("strict") {
            if let (Ok(qs), Ok(ks), Ok(vs)) = (a_storage(q), a_storage(k), a_storage(v)) {
                let geometry = Self::qkv_attention_geometry(
                    qs.shape().dims(),
                    ks.shape().dims(),
                    vs.shape().dims(),
                    num_kv_heads,
                    kv_seq_len,
                    out_shape.dims(),
                );
                if let Ok((seq_len, num_heads, head_dim)) = geometry {
                    if qs.data.len() == seq_len * num_heads * head_dim
                    && ks.data.len() >= kv_seq_len * num_kv_heads * head_dim
                    && vs.data.len() >= kv_seq_len * num_kv_heads * head_dim
                {
                    let out = crate::canonical_attn::canonical_qkv_attention(
                        &qs.data,
                        &ks.data,
                        &vs.data,
                        num_heads,
                        num_kv_heads,
                        seq_len,
                        kv_seq_len,
                        head_dim,
                        cache_offset as usize,
                    );
                    let storage = CpuStorage::new(out, out_shape.clone(), DType::F32);
                    return Ok((Box::new(storage), Box::new(ReadyHandle)));
                    }
                }
            }
        }
        self.qkv_attention_inner(
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            None,
            out_shape,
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
        let slopes_st = a_storage(alibi_slopes)?;
        let num_heads = out_shape.dims()[1];
        if slopes_st.data().len() < num_heads {
            return Err(Error::Shape(
                "qkv_attention_alibi: alibi_slopes must have num_heads entries".into(),
            ));
        }
        self.qkv_attention_inner(
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            Some(slopes_st.data()),
            out_shape,
        )
    }

    /// CPU **reference** implementation of fused dequantized KV-attention.
    /// The trait default is `Unimplemented` (only ROCm wires the real HIP kernel), but the CPU.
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
        let q_st = a_storage(q)?;
        let k_st = a_storage(k_tensor)?;
        let v_st = a_storage(v_tensor)?;
        let k_sc_st = a_storage(k_scales)?;
        let v_sc_st = a_storage(v_scales)?;

        let q_dims = q_st.shape().dims();
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || q_dims.len() != 3 {
            return Err(Error::Shape(
                "kv_dequant_attention: q and out must be 3-D".into(),
            ));
        }
        let seq_len = out_dims[0];
        let num_heads = out_dims[1];
        let head_dim = out_dims[2];
        if num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(
                "kv_dequant_attention: num_heads must be multiple of num_kv_heads".into(),
            ));
        }

        let k_deq = dequant_packed_kv(
            k_st,
            k_sc_st,
            num_kv_heads,
            kv_seq_len,
            head_dim,
            quant_bits,
        )?;
        let v_deq = dequant_packed_kv(
            v_st,
            v_sc_st,
            num_kv_heads,
            kv_seq_len,
            head_dim,
            quant_bits,
        )?;

        let qd = q_st.data();
        let kd = k_deq.as_slice();
        let vd = v_deq.as_slice();
        let kv_stride = num_kv_heads * head_dim;
        let num_head_dims = num_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; seq_len * num_head_dims];

        for h in 0..num_heads {
            let kvh = (h * num_kv_heads) / num_heads;
            for t in 0..seq_len {
                let q_abs = cache_offset as usize + t;
                let mut scores = vec![0.0f32; kv_seq_len];
                for t2 in 0..kv_seq_len {
                    if t2 > q_abs {
                        scores[t2] = f32::NEG_INFINITY;
                    } else {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qd[t * num_head_dims + h * head_dim + d]
                                * kd[t2 * kv_stride + kvh * head_dim + d];
                        }
                        scores[t2] = dot * scale;
                    }
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for s in &mut scores {
                    *s /= sum;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for t2 in 0..kv_seq_len {
                        acc += scores[t2] * vd[t2 * kv_stride + kvh * head_dim + d];
                    }
                    out[t * num_head_dims + h * head_dim + d] = acc;
                }
            }
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    /// Host reference for the DeepSeek MLA **decode** kernel.
    ///
    /// Mirrors `grim_mla_absorbed_decode`
    /// (`grim-backend-rocm/src/kernels/mla_decode.rs:9`) operation for operation:
    /// one query attends over `seq_len` packed latent rows, with an online
    /// softmax whose accumulator is the **latent** vector rather than a value
    /// vector.
    ///
    /// ```text
    /// score_j = (q_abs · c_kv_j + q_rope · k_pe_j) * inv_sqrt_d
    /// acc     = Σ_j softmax_j · c_kv_j          # latent, not v
    /// out     = acc / running_sum               # or W_UV · (acc / running_sum)
    /// ```
    ///
    /// `w_uv_offset_words` / `w_uv_head_stride_words` are f32 element offsets
    /// into `w_uv`, matching the kernel's `w_uv[w_base + v * kv_lora_rank + c]`.
    /// A zero head stride means one shared matrix for every head.
    #[allow(clippy::too_many_arguments)]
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
        // The kernel default scale is 1/sqrt(rank + rope width).
        let inv_sqrt_d = 1.0f32 / ((kv_lora_rank + qk_rope_dim) as f32).sqrt();
        self.mla_absorbed_decode_scaled(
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

    #[allow(clippy::too_many_arguments)]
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
        let q_abs = a_storage(q_absorbed)?.data();
        let q_r = a_storage(q_rope)?.data();
        let kv = a_storage(kv_cache)?.data();
        let total_kv_dim = kv_lora_rank + qk_rope_dim;

        let need = seq_len * total_kv_dim;
        if kv.len() < need {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: kv_cache has {} elements, need {need} \
                 (seq_len {seq_len} x {total_kv_dim})",
                kv.len()
            )));
        }
        if q_abs.len() < num_heads * kv_lora_rank || q_r.len() < num_heads * qk_rope_dim {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: q_absorbed has {} and q_rope has {} elements, need \
                 {} and {}",
                q_abs.len(),
                q_r.len(),
                num_heads * kv_lora_rank,
                num_heads * qk_rope_dim
            )));
        }

        // `out` is caller-allocated and written in place. The trait hands it as
        // `&dyn`, so uniqueness is checked rather than expressed in the type —
        // the same contract as `delta_rule_decode` and `selective_scan`.
        let out_cs = a_storage(out)?;
        require_unique_dst(&out_cs, "mla_absorbed_decode")?;
        let out_len = out_cs.data.len();
        let want_out = if w_uv.is_some() {
            num_heads * v_head_dim
        } else {
            num_heads * kv_lora_rank
        };
        if out_len < want_out {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: out has {out_len} elements, need {want_out}"
            )));
        }
        let w = match w_uv {
            Some(s) => Some(a_storage(s)?.data()),
            None => None,
        };

        // SAFETY: `require_unique_dst` proved this is the only owner of the
        // output allocation, and every index written is bounds-checked above.
        let buf = out_cs.data.as_ptr() as *mut f32;
        for h in 0..num_heads {
            let q_c = &q_abs[h * kv_lora_rank..(h + 1) * kv_lora_rank];
            let q_rh = &q_r[h * qk_rope_dim..(h + 1) * qk_rope_dim];

            // Online softmax over the latent vector, exactly as the kernel does.
            let mut running_max = f32::NEG_INFINITY;
            let mut running_sum = 0.0f32;
            let mut acc = vec![0.0f32; kv_lora_rank];
            for j in 0..seq_len {
                let row = &kv[j * total_kv_dim..(j + 1) * total_kv_dim];
                let mut dot = 0.0f32;
                for c in 0..kv_lora_rank {
                    dot += q_c[c] * row[c];
                }
                for r in 0..qk_rope_dim {
                    dot += q_rh[r] * row[kv_lora_rank + r];
                }
                let score = dot * inv_sqrt_d;

                let new_max = if score > running_max {
                    score
                } else {
                    running_max
                };
                let alpha = (running_max - new_max).exp();
                let beta = (score - new_max).exp();
                running_sum = running_sum * alpha + beta;
                running_max = new_max;
                for c in 0..kv_lora_rank {
                    acc[c] = acc[c] * alpha + beta * row[c];
                }
            }

            let inv_sum = if running_sum > 0.0 {
                1.0 / running_sum
            } else {
                0.0
            };
            match (&w, w_uv_head_stride_words) {
                (Some(w), _) => {
                    let w_base = w_uv_offset_words + h * w_uv_head_stride_words;
                    for v in 0..v_head_dim {
                        let mut v_acc = 0.0f32;
                        for c in 0..kv_lora_rank {
                            v_acc += w[w_base + v * kv_lora_rank + c] * acc[c] * inv_sum;
                        }
                        unsafe {
                            *buf.add(h * v_head_dim + v) = v_acc;
                        }
                    }
                }
                (None, _) => {
                    for c in 0..kv_lora_rank {
                        unsafe {
                            *buf.add(h * kv_lora_rank + c) = acc[c] * inv_sum;
                        }
                    }
                }
            }
        }
        Ok(Box::new(ReadyHandle))
    }

    /// Host reference for the DeepSeek MLA **prefill** kernel.
    ///
    /// Mirrors `grim_mla_absorbed_prefill` (`kernels/mla_decode.rs:155`): the
    /// decode recurrence generalised to a query block with causal masking. The
    /// value up-projection is deliberately **not** fused — `out` receives the
    /// normalized latent `[q_len, num_heads, kv_lora_rank]` and the caller runs
    /// `W_vc` as one batched GEMM.
    #[allow(clippy::too_many_arguments)]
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
        let q_abs = a_storage(q_absorbed)?.data();
        let q_r = a_storage(q_rope)?.data();
        let kv = a_storage(kv_cache)?.data();
        let total_kv_dim = kv_lora_rank + qk_rope_dim;

        let need = kv_len * total_kv_dim;
        if kv.len() < need {
            return Err(Error::Shape(format!(
                "mla_absorbed_prefill: kv_cache has {} elements, need {need}                  (kv_len {kv_len} x {total_kv_dim})",
                kv.len()
            )));
        }
        let q_elems = q_len * num_heads;
        if q_abs.len() < q_elems * kv_lora_rank || q_r.len() < q_elems * qk_rope_dim {
            return Err(Error::Shape(format!(
                "mla_absorbed_prefill: q_absorbed has {} and q_rope has {} elements, need                  {} and {}",
                q_abs.len(),
                q_r.len(),
                q_elems * kv_lora_rank,
                q_elems * qk_rope_dim
            )));
        }

        let out_cs = a_storage(out)?;
        require_unique_dst(&out_cs, "mla_absorbed_prefill")?;
        let want_out = q_elems * kv_lora_rank;
        if out_cs.data.len() < want_out {
            return Err(Error::Shape(format!(
                "mla_absorbed_prefill: out has {} elements, need {want_out}",
                out_cs.data.len()
            )));
        }

        // SAFETY: `require_unique_dst` proved sole ownership; indices are
        // bounds-checked above and the causal bound below.
        let buf = out_cs.data.as_ptr() as *mut f32;
        for qi in 0..q_len {
            // Query `qi` sits at absolute position `q_abs_offset + qi` and
            // attends to every cached position up to and including it.
            let hi = (q_abs_offset + qi + 1).min(kv_len);
            for h in 0..num_heads {
                let q_base = (qi * num_heads + h) * kv_lora_rank;
                let qr_base = (qi * num_heads + h) * qk_rope_dim;
                let q_c = &q_abs[q_base..q_base + kv_lora_rank];
                let q_rh = &q_r[qr_base..qr_base + qk_rope_dim];

                let mut running_max = f32::NEG_INFINITY;
                let mut running_sum = 0.0f32;
                let mut acc = vec![0.0f32; kv_lora_rank];
                for j in 0..hi {
                    let row = &kv[j * total_kv_dim..(j + 1) * total_kv_dim];
                    let mut dot = 0.0f32;
                    for c in 0..kv_lora_rank {
                        dot += q_c[c] * row[c];
                    }
                    for r in 0..qk_rope_dim {
                        dot += q_rh[r] * row[kv_lora_rank + r];
                    }
                    let score = dot * inv_sqrt_d;
                    let new_max = if score > running_max {
                        score
                    } else {
                        running_max
                    };
                    let alpha = (running_max - new_max).exp();
                    let beta = (score - new_max).exp();
                    running_sum = running_sum * alpha + beta;
                    running_max = new_max;
                    for c in 0..kv_lora_rank {
                        acc[c] = acc[c] * alpha + beta * row[c];
                    }
                }

                let inv_sum = if running_sum > 0.0 {
                    1.0 / running_sum
                } else {
                    0.0
                };
                let out_base = (qi * num_heads + h) * kv_lora_rank;
                for c in 0..kv_lora_rank {
                    unsafe {
                        *buf.add(out_base + c) = acc[c] * inv_sum;
                    }
                }
            }
        }
        Ok(Box::new(ReadyHandle))
    }

    fn mla_q_kv_norm_split(
        &self,
        q_raw: &dyn BackendStorage,
        kv_raw: &dyn BackendStorage,
        q_norm_w: &dyn BackendStorage,
        kv_norm_w: &dyn BackendStorage,
        qk_nope_dim: usize,
        qk_rope_dim: usize,
        _v_dim: usize,
        eps: f32,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let q_s = a_storage(q_raw)?;
        let kv_s = a_storage(kv_raw)?;
        let qw_s = a_storage(q_norm_w)?;
        let kvw_s = a_storage(kv_norm_w)?;

        let q_data = q_s.data();
        let kv_data = kv_s.data();
        let qw_data = qw_s.data();
        let kvw_data = kvw_s.data();

        let q_dim = q_data.len();
        let kv_dim = kv_data.len();

        let q_mean_sq = q_data.iter().map(|&x| x * x).sum::<f32>() / (q_dim.max(1) as f32);
        let q_scale = 1.0 / (q_mean_sq + eps).sqrt();
        let mut q_norm = vec![0.0f32; q_dim];
        for i in 0..q_dim {
            q_norm[i] = q_data[i] * q_scale * qw_data[i];
        }

        let kv_mean_sq = kv_data.iter().map(|&x| x * x).sum::<f32>() / (kv_dim.max(1) as f32);
        let kv_scale = 1.0 / (kv_mean_sq + eps).sqrt();
        let mut kv_norm = vec![0.0f32; kv_dim];
        for i in 0..kv_dim {
            kv_norm[i] = kv_data[i] * kv_scale * kvw_data[i];
        }

        let q_nope = q_norm[..qk_nope_dim].to_vec();
        let q_rope = q_norm[qk_nope_dim..(qk_nope_dim + qk_rope_dim).min(q_dim)].to_vec();

        let kv_nope = kv_norm[..qk_nope_dim].to_vec();
        let kv_rope = kv_norm[qk_nope_dim..(qk_nope_dim + qk_rope_dim).min(kv_dim)].to_vec();

        Ok((
            Box::new(CpuStorage::new(
                q_nope,
                Shape::new(vec![qk_nope_dim]),
                DType::F32,
            )),
            Box::new(CpuStorage::new(
                q_rope,
                Shape::new(vec![qk_rope_dim]),
                DType::F32,
            )),
            Box::new(CpuStorage::new(
                kv_nope,
                Shape::new(vec![qk_nope_dim]),
                DType::F32,
            )),
            Box::new(CpuStorage::new(
                kv_rope,
                Shape::new(vec![qk_rope_dim]),
                DType::F32,
            )),
            Box::new(ReadyHandle),
        ))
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
        let q_st = a_storage(q)?;
        let bt_st = a_storage(block_tables)?;
        let k_st = a_storage(k_pages)?;
        let v_st = a_storage(v_pages)?;

        let q_dims = q_st.shape().dims();
        if q_dims.len() != 3 {
            return Err(Error::Shape("qkv_attention_paged: q must be 3-D".into()));
        }
        let seq_len = q_dims[0];
        let num_heads = q_dims[1];
        let head_dim = q_dims[2];

        if num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(
                "qkv_attention_paged: num_heads must be multiple of num_kv_heads".into(),
            ));
        }

        let qd = q_st.data();
        let btd = bt_st.data();
        let kd = k_st.data();
        let vd = v_st.data();

        let kv_stride = num_kv_heads * head_dim;
        let num_head_dims = num_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; seq_len * num_head_dims];

        for h in 0..num_heads {
            let kvh = (h * num_kv_heads) / num_heads;
            for t in 0..seq_len {
                let q_abs = cache_offset as usize + t;
                let window_start = window
                    .map(|w| q_abs.saturating_sub(w.saturating_sub(1)))
                    .unwrap_or(0);
                // Online (streaming) softmax over the *logical* KV range in
                // ascending order, gathering each physical page row as it goes.
                // This mirrors the rewrite in `qkv_attention_inner` so the two
                // paths stay bit-identical (`paged_attention_matches_dense_attention`).
                let q_base = t * num_head_dims + h * head_dim;
                let mut running_max = f32::NEG_INFINITY;
                let mut running_sum = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for t2 in window_start..=q_abs.min(kv_seq_len - 1) {
                    let block_idx_in_seq = t2 / page_size;
                    let offset_in_block = t2 % page_size;
                    let block_id = block_table_block_id(btd, block_idx_in_seq, max_blocks);
                    let k_offset =
                        (block_id * page_size + offset_in_block) * kv_stride + kvh * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qd[q_base + d] * kd[k_offset + d];
                    }
                    let sc = dot * scale;
                    let new_max = if sc > running_max { sc } else { running_max };
                    let alpha = (running_max - new_max).exp();
                    let beta = (sc - new_max).exp();
                    running_sum = running_sum * alpha + beta;
                    running_max = new_max;
                    let v_base =
                        (block_id * page_size + offset_in_block) * kv_stride + kvh * head_dim;
                    for (d, a) in acc.iter_mut().enumerate() {
                        *a = *a * alpha + beta * vd[v_base + d];
                    }
                }
                let inv_sum = if running_sum > 0.0 {
                    1.0 / running_sum
                } else {
                    0.0
                };
                for (d, a) in acc.iter().enumerate() {
                    out[q_base + d] = a * inv_sum;
                }
            }
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }
}

impl FusionOps for CpuDevice {
    fn silu_mul_quantize(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        format: grim_tensor::dtype::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        // Only per-tensor int8 is implemented here. The `format` argument used
        // to be ignored (`_format`), so every request silently received int8 —
        // neither honoured nor refused. A caller asking for a block format got
        // bytes its consumer would decode under the wrong scheme.
        if format != grim_tensor::dtype::QuantFormat::Q8_0 {
            return Err(Error::Backend(format!(
                "CPU silu_mul_quantize: format {format:?} has no host kernel \
                 (only Q8_0 per-tensor int8 is implemented)"
            )));
        }
        let g = a_storage(gate)?;
        let u = a_storage(up)?;
        if g.shape() != u.shape() || g.shape() != out_shape {
            return Err(Error::Shape("silu_mul_quantize: shape mismatch".into()));
        }
        let n = out_shape.elem_count();
        let gd = g.data();
        let ud = u.data();

        let mut max_abs = 0.0f32;
        let mut activated = vec![0.0f32; n];
        for i in 0..n {
            let x = gd[i];
            let silu = x / (1.0 + (-x).exp());
            let val = silu * ud[i];
            activated[i] = val;
            max_abs = max_abs.max(val.abs());
        }

        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        let mut qbytes = vec![0u8; n];
        for i in 0..n {
            let q = (activated[i] * inv_scale).clamp(-127.0, 127.0);
            qbytes[i] = (q as i8) as u8;
        }

        let bytes_storage = CpuStorage::from_raw_bytes(
            qbytes,
            out_shape.clone(),
            DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            },
        );
        let scale_storage = CpuStorage::new(
            vec![scale],
            Shape::from_slice(&[1]),
            DType {
                arith: grim_tensor::dtype::ArithType::F32,
                storage: grim_tensor::dtype::Storage::Native,
            },
        );

        Ok((
            Box::new(bytes_storage),
            Box::new(scale_storage),
            Box::new(ReadyHandle),
        ))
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
        let x_st = a_storage(x)?;
        let res_st = a_storage(residual)?;
        let w_st = a_storage(weight)?;
        let x_data = x_st.data();
        let res_data = res_st.data();
        let w_data = w_st.data();

        let n = out_shape.elem_count();
        let hidden_dim = w_st.shape().elem_count();
        if hidden_dim == 0 || n % hidden_dim != 0 {
            return Err(Error::Shape(
                "fused_add_rms_norm: invalid dimensions".into(),
            ));
        }
        let num_rows = n / hidden_dim;

        let mut res_out = vec![0.0f32; n];
        let mut y_out = vec![0.0f32; n];

        for r in 0..num_rows {
            let row_start = r * hidden_dim;
            let mut sum_sq = 0.0f32;
            for ((x, res), added_out) in x_data[row_start..row_start + hidden_dim]
                .iter()
                .zip(&res_data[row_start..row_start + hidden_dim])
                .zip(&mut res_out[row_start..row_start + hidden_dim])
            {
                let added = x + res;
                *added_out = added;
                sum_sq += added * added;
            }
            let mean_sq = sum_sq / (hidden_dim as f32);
            let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
            for ((y, added), w) in y_out[row_start..row_start + hidden_dim]
                .iter_mut()
                .zip(&res_out[row_start..row_start + hidden_dim])
                .zip(w_data)
            {
                *y = added * inv_rms * w;
            }
        }

        Ok((
            Box::new(CpuStorage::new(y_out, out_shape.clone(), DType::F32)),
            Box::new(CpuStorage::new(res_out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }
}

impl AutogradOps for CpuDevice {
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
        let e_st = a_storage(e)?;
        let g_st = a_storage(g)?;
        let dw_st = a_storage(dw)?;
        let ed = e_st.data();
        let gd = g_st.data();
        let dwd = dw_st.data();
        let n = out_shape.elem_count();

        let mut de = vec![0.0f32; n];
        let mut dg = vec![0.0f32; n];

        for i in 0..n {
            let x = gd[i];
            let sigm = 1.0f32 / (1.0f32 + (-x).exp());
            let silu = x * sigm;
            let dsilu = sigm * (1.0f32 + x * (1.0f32 - sigm));
            let w = dwd[i];
            let ev = ed[i];

            de[i] = w * silu;
            dg[i] = w * ev * dsilu;
        }

        Ok((
            Box::new(CpuStorage::new(de, out_shape.clone(), DType::F32)),
            Box::new(CpuStorage::new(dg, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }
}

impl OptimizerOps for CpuDevice {}

impl QuantOps for CpuDevice {
    fn quantized_matmul(
        &self,
        a: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        b_scales: &[f32],
        format: grim_tensor::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_storage = a_storage(a)?;
        let a_data = a_storage.data();
        let a_dims = a.shape().dims();
        let out_dims = out_shape.dims();
        // Rank is validated before indexing: a 1-D `a` used to panic on
        // `a_dims[1]` rather than returning an error, and the resulting
        // out-of-bounds `n`/`k` corrupted the heap downstream.
        if a_dims.len() != 2 {
            return Err(Error::Shape(format!(
                "quantized_matmul: a must be 2-D [m, k], got {a_dims:?}"
            )));
        }
        if out_dims.len() != 2 {
            return Err(Error::Shape(format!(
                "quantized_matmul: out_shape must be 2-D [m, n], got {out_dims:?}"
            )));
        }
        let m = a_dims[0];
        let k = a_dims[1];
        let n = out_dims[1];
        if out_dims[0] != m {
            return Err(Error::Shape(format!(
                "quantized_matmul: out_shape rows {} != a rows {m}",
                out_dims[0]
            )));
        }

        // Borrow the packed bytes instead of cloning them — the output head is
        // ~240MB packed and a per-token clone of that wrecks the allocator.
        let b_bytes_owned: Vec<u8>;
        let b_bytes: &[u8] = if let Some(cs) = b_packed.as_any().downcast_ref::<CpuStorage>() {
            if let Some(rb) = &cs.raw_bytes {
                rb.as_slice()
            } else {
                b_bytes_owned = cs.data().iter().map(|&f| f as u8).collect();
                &b_bytes_owned
            }
        } else {
            b_bytes_owned = vec![0u8; k * n];
            &b_bytes_owned
        };

        // WI-E7 fast path: Q8_0 GEMM directly on the packed bytes.
        // PQ2_0 weights are passed with QuantFormat::Q8_0 but have a different
        // packed layout (128 weights per 34-byte block vs Q8_0's 32 weights per
        // 34-byte block), so they cannot use this path. Only route actual Q8_0
        // KQuant weights here.
        if matches!(format, grim_tensor::QuantFormat::Q8_0)
            && k % 32 == 0
            && matches!(
                b_packed.dtype().storage,
                grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80)
            )
        {
            let c = grim_quant::gemm_q8_0_packed(a_data, b_bytes, m, n, k)?;
            return Ok((
                Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                Box::new(ReadyHandle),
            ));
        }

        // WI-E7 fast path: Q4_K GEMM directly on the packed bytes, same shape guard pattern as Q8_0 above.
        // A q4_K super-block covers 256 weights, so whole-block GEMM requires k % 256 == 0.
        //
        // The kernel MUST be the Q4_K one. `gemm_iq4nl_packed` consumes 32-weight /
        // 18-byte blocks; Q4_K is 256-weight / 144-byte. Both are exactly 0.5625 B per
        // weight, so the length guard passes and the misroute is silent — it produced
        // values ~700x off the reference until the assertion in
        // `test_backend_quantized_matmul_q4_k` was un-vacuumed.
        if matches!(format, grim_tensor::QuantFormat::Q4K) && k % 256 == 0 {
            let c = grim_quant::gemm_q4k_packed(a_data, b_bytes, m, n, k)?;
            return Ok((
                Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                Box::new(ReadyHandle),
            ));
        }

        // A3 fast path: IQ3_S GEMM directly on the packed bytes, same guard pattern.
        // IQ3_S covers 256 weights per 110-byte super-block, so whole-block GEMM
        // requires k % 256 == 0. Bypasses the f32 dequant materialization just
        // like the Q4K/IQ4_NL paths above.
        if matches!(format, grim_tensor::QuantFormat::Iq3S) && k % 256 == 0 {
            let c = grim_quant::gemm_iq3s_packed(a_data, b_bytes, m, n, k)?;
            return Ok((
                Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                Box::new(ReadyHandle),
            ));
        }

        // Phase 4 fast path: Q6_K GEMM directly on the packed bytes.
        //
        // This is the measured lever. In `LFM2.5-230M-Q4_K_M`, Q6_K is 36.5% of
        // the parameters and includes `token_embd.weight` [1024, 65536] — 67M
        // weights touched by both the embedding lookup and the lm_head matmul on
        // every token. Without this path the whole matrix was dequantised to f32
        // per call and then multiplied by the scalar loop, which measured
        // 740 ms/token; with it, decode is 71.56 ms/token (10.3x).
        //
        // The fused kernel is only a win while M is small. It is a scalar
        // dot-per-(row, column), so at prefill's M=29 the generic path — dequant
        // once, then `matrixmultiply::sgemm` — is faster (measured: TTFT 1249 ->
        // 1954 ms without this guard). A Q6_K super-block is 256 weights in 210
        // bytes, so whole-block GEMM requires k % 256 == 0. The same geometry
        // holds for Q5_K (176 B), Q2_K (84 B) and Q3_K (110 B) — all 256-weight
        // super-blocks — so all four share this guard and the table-driven kernel.
        if matches!(
            format,
            grim_tensor::QuantFormat::Q6K
                | grim_tensor::QuantFormat::Q5K
                | grim_tensor::QuantFormat::Q2K
                | grim_tensor::QuantFormat::Q3K
        ) && k % 256 == 0
            && m <= Q6K_PACKED_MAX_M
        {
            let c = match format {
                grim_tensor::QuantFormat::Q6K => {
                    grim_quant::gemm_q6k_packed(a_data, b_bytes, m, n, k)?
                }
                grim_tensor::QuantFormat::Q5K => {
                    grim_quant::gemm_q5k_packed(a_data, b_bytes, m, n, k)?
                }
                grim_tensor::QuantFormat::Q2K => {
                    grim_quant::gemm_q2k_packed(a_data, b_bytes, m, n, k)?
                }
                grim_tensor::QuantFormat::Q3K => {
                    grim_quant::gemm_q3k_packed(a_data, b_bytes, m, n, k)?
                }
                _ => unreachable!("the guard above admits only these four formats"),
            };
            return Ok((
                Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                Box::new(ReadyHandle),
            ));
        }

        let b_dequant_transposed: Vec<f32> = match &b_packed.dtype().storage {
            grim_tensor::dtype::Storage::ResidualPacked(cfg) => {
                let mut out = vec![0.0f32; n * k];
                let prov = b_packed.provenance();
                let outliers: Vec<(u32, f32)> = match &prov {
                    QuantProvenance::WithResiduals {
                        outlier_indices,
                        outlier_values_bits,
                        ..
                    } => outlier_indices
                        .iter()
                        .zip(outlier_values_bits.iter())
                        .map(|(&idx, &bits)| (idx, f32::from_bits(bits)))
                        .collect(),
                    _ => Vec::new(),
                };
                let scales_u8: Vec<u8> = b_scales
                    .iter()
                    .map(|&s| (s * 255.0).clamp(0.0, 255.0) as u8)
                    .collect();
                for col in 0..n {
                    let row_vals = crate::dequant_gemm::dequant_row(
                        col, k, b_bytes, &scales_u8, cfg.bpw, None, &outliers,
                    );
                    out[col * k..(col + 1) * k].copy_from_slice(&row_vals[..k]);
                }
                out
            }
            // GPTQ / EfficientQAT: four segments (qweight / qzeros / scales /
            // g_idx), `[in_features, out_features]` — rank-1 like AWQ.
            grim_tensor::dtype::Storage::GroupInt(_) => {
                let fmt = grim_quant::RowPackedFormat {
                    rows: k,
                    row_len: n,
                    ..grim_quant::ROW_PACKED_GPTQ
                };
                let c = grim_quant::row_packed_gemm(&fmt, a_data, b_bytes, m, n, k)?;
                return Ok((
                    Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                    Box::new(ReadyHandle),
                ));
            }
            // Marlin W4A16: `[codes][scales]`, `[n, k]` row-major — dot mode.
            grim_tensor::dtype::Storage::W4A16(_) => {
                let fmt = grim_quant::RowPackedFormat {
                    rows: n,
                    row_len: k,
                    ..grim_quant::ROW_PACKED_MARLIN
                };
                let c = grim_quant::row_packed_gemm(&fmt, a_data, b_bytes, m, n, k)?;
                return Ok((
                    Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                    Box::new(ReadyHandle),
                ));
            }
            // MXFP4: `[codes][exps]`, `[n, k]` row-major — dot mode.
            grim_tensor::dtype::Storage::FloatPack(grim_tensor::dtype::FloatPackScheme::Fp4) => {
                let fmt = grim_quant::RowPackedFormat {
                    rows: n,
                    row_len: k,
                    ..grim_quant::ROW_PACKED_MXFP4
                };
                let c = grim_quant::row_packed_gemm(&fmt, a_data, b_bytes, m, n, k)?;
                return Ok((
                    Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                    Box::new(ReadyHandle),
                ));
            }
            // ── Storages whose bytes are keyed by `QuantFormat` ──────────
            // These are exactly the storages `TryFrom<&Storage> for
            // QuantFormat` maps, so the format argument is meaningful for
            // them and the inner match below is the decode table.
            grim_tensor::dtype::Storage::KQuant(_)
            | grim_tensor::dtype::Storage::FloatPack(_)
            | grim_tensor::dtype::Storage::Block(_)
            | grim_tensor::dtype::Storage::W4A4OstQuant(_) => match format {
                // GreyRaven 2:4: decode to the pruned dense model, then
                // matmul in F32 like every other host fallback. The packed
                // form exists (`pack_grey_raven`); what does not exist yet
                // is the production SWMMAC kernel.
                // NVFP4 (block-interleaved 9B/16: E4M3 scale + packed E2M1):
                // host dequant via grim_quant::dequant_nvfp4, then matmul in
                // F32 like every other host fallback.
                grim_tensor::QuantFormat::NvFp4 => {
                    grim_quant::dequant_nvfp4(&b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul NVFP4 dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Fp8Sparse24 => {
                    grim_quant::grey_raven::dequant_grey_raven(&b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul GreyRaven dequant: {e}"))
                    })?
                }
                // GreyRaven-HW tiled: HW order + sidx words decode to the
                // coupled-pruned dense model. Same host-fallback position.
                grim_tensor::QuantFormat::Fp8Sparse24Hw => {
                    grim_quant::grey_raven::dequant_grey_raven_hw(&b_bytes, n, k).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul GreyRaven-HW dequant: {e}"))
                    })?
                }
                // ForestRaven: per-row absmax INT8 decodes to dense f32
                // with the framed-blob geometry (n, k). Same host-fallback
                // position as every other format without a dedicated CPU
                // kernel.
                grim_tensor::QuantFormat::Int8PerChannel => {
                    grim_quant::dequant_forest(&b_bytes, n, k).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul ForestRaven dequant: {e}"))
                    })?
                }
                // TreePie is dense E2M2, so the plain dequant serves a matmul
                // here. `k * n` must be a multiple of 32; the packer asserts.
                grim_tensor::QuantFormat::TreePie => {
                    grim_quant::tree_pie::dequant_tree_pie_bytes(&b_bytes, k * n)
                }
                // WhiteRaven blocked: same E4M3 codes as Fp8, blocked
                // arrangement; unblock with (n, k) geometry first.
                // WhiteCrow: W4A4 OSTQuant. Host refusal: the packed blob
                // (length-prefixed [qw][sc][zr]) has no host decoder, and
                // dequantising it as a dense W4 stream would reinterpret
                // the segment prefixes as weights. The sudot8 path is
                // RDNA4-only; without it there is nothing to fall back to.
                grim_tensor::QuantFormat::W4A4OstQuant => {
                    return Err(Error::Backend(
                        "WhiteCrow (W4A4 OSTQuant): no CPU decode path; \
                             produced on gfx12 via the sudot8 GEMM"
                            .to_string(),
                    ));
                }
                // Marlin-style W4A16: [codes u32 LE (low nibble = even
                // element, value = nib - 8)][f32 per-(row, group) scale],
                // B stored [n, k], group-major. Decode + plain matmul —
                // the same math the marlin GEMM runs on-device.
                grim_tensor::QuantFormat::W4A16 => {
                    // Group size: read from the storage's own W4A16Config
                    // (the provider tags it), defaulting to 128 (the
                    // marlin/GGUF convention) when untagged.
                    let group_size = b_packed.dtype().storage.w4a16_group_size().unwrap_or(128);
                    let rows = n;
                    let words_per_row = k / 8;
                    let groups_per_row = k.div_ceil(group_size);
                    let codes_len = rows * words_per_row * 4;
                    let scales_len = rows * groups_per_row * 4;
                    if b_bytes.len() < codes_len + scales_len {
                        return Err(Error::Backend(format!(
                            "CPU W4A16: blob {} B smaller than codes+scales ({codes_len} + {scales_len})",
                            b_bytes.len()
                        )));
                    }
                    let mut out_w4 = vec![0.0f32; n * k];
                    for col in 0..n {
                        for g in 0..groups_per_row {
                            let sc_off = codes_len + (col * groups_per_row + g) * 4;
                            let scale =
                                f32::from_le_bytes(b_bytes[sc_off..sc_off + 4].try_into().unwrap());
                            let lo = g * group_size;
                            let hi = (lo + group_size).min(k);
                            for c in lo..hi {
                                let w_off = col * words_per_row * 4 + (c / 8) * 4;
                                let word = u32::from_le_bytes(
                                    b_bytes[w_off..w_off + 4].try_into().unwrap(),
                                );
                                let nib = (word >> ((c % 8) * 4)) & 0x0F;
                                out_w4[col * k + c] = ((nib as i32) - 8) as f32 * scale;
                            }
                        }
                    }
                    // C = A @ B_decoded^T (B is [n, k] row-major).
                    let mut c_out = vec![0.0f32; m * n];
                    for mi in 0..m {
                        for ni in 0..n {
                            let mut sum = 0.0f32;
                            for ki in 0..k {
                                sum += a_data[mi * k + ki] * out_w4[ni * k + ki];
                            }
                            c_out[mi * n + ni] = sum;
                        }
                    }
                    c_out
                }
                grim_tensor::QuantFormat::Fp8Blocked16 => {
                    grim_quant::dequant_fp8_blocked16(&b_bytes, n, k).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul FP8-blocked dequant: {e}"))
                    })?
                }
                // GGUF Q8_0 weights are resident as the native 34-byte block stream (2-byte f16 scale + 32 int8 quants per block), and `Linear::forward` passes an empty `b_scales` (scales live in the block headers).
                // Decoding with the canonical `dequant_q80`.
                // PQ2_0 weights ride Q8_0 format but use a different packed layout (128 weights per 34-byte block), so they need `dequant_pq2_0` instead.
                grim_tensor::QuantFormat::Q8_0 => {
                    let c = if matches!(
                        b_packed.dtype().storage,
                        grim_tensor::dtype::Storage::Block(grim_tensor::dtype::BlockDtype::Pq2_0)
                    ) {
                        grim_quant::dequant_pq2_0(b_bytes, k * n).map_err(|e| {
                            Error::Backend(format!("CPU quantized_matmul PQ2_0 dequant: {e}"))
                        })?
                    } else {
                        grim_quant::dequant_q80(b_bytes, k * n).map_err(|e| {
                            Error::Backend(format!("CPU quantized_matmul Q8_0 dequant: {e}"))
                        })?
                    };
                    c
                }
                grim_tensor::QuantFormat::Q4K => {
                    grim_quant::dequant_q4k(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul Q4K dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Q5K => {
                    grim_quant::dequant_q5k(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul Q5K dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Q6K => {
                    grim_quant::dequant_q6k(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul Q6K dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Q2K => {
                    grim_quant::dequant_q2k(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul Q2K dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::GsqRco3p5 => {
                    grim_quant::dequant_gsq_rco_3p5(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul GSQ_RCO dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Iq1S => grim_quant::dequant_iq1s(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ1_S dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Iq1M => grim_quant::dequant_iq1_m(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ1_M dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Q2_0 => grim_quant::dequant_q2_0(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul Q2_0 dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Q3K => {
                    grim_quant::dequant_q3k(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul Q3K dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Iq4Nl => grim_quant::dequant_iq4nl(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ4NL dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Iq4Xs => grim_quant::dequant_iq4xs(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ4XS dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Iq3Xxs => grim_quant::dequant_iq3xxs(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ3XXS dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Iq3S => grim_quant::dequant_iq3s(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ3S dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Iq2Xxs => grim_quant::dequant_iq2xxs(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ2XXS dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Iq2Xs => grim_quant::dequant_iq2xs(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ2XS dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Iq2S => grim_quant::dequant_iq2s(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul IQ2S dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Fp4 => grim_quant::dequant_mxfp4(b_bytes, k * n)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul MXFP4 dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Fp4Block16 => {
                    grim_quant::dequant_fp4_block16(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul FP4Block16 dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Fp8 => {
                    grim_quant::dequant_fp8(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul FP8 dequant: {e}"))
                    })?
                }
                grim_tensor::QuantFormat::Fp8Block16 => {
                    grim_quant::dequant_fp8_block16(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul FP8Block16 dequant: {e}"))
                    })?
                }
                // Self-describing blob: the 128x128 scale grid rides along
                // with the codes, so no shape argument is needed.
                grim_tensor::QuantFormat::Fp8Block128 => grim_quant::dequant_fp8_block128(b_bytes)
                    .map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul FP8Block128 dequant: {e}"))
                    })?,
                grim_tensor::QuantFormat::Nf4 => {
                    grim_quant::dequant_nf4(b_bytes, k * n).map_err(|e| {
                        Error::Backend(format!("CPU quantized_matmul NF4 dequant: {e}"))
                    })?
                }
            },
            // ── Storages with no host decode ─────────────────────────────
            // Named explicitly so the failure identifies the encoding. The
            // previous catch-all `_ =>` decoded these under whatever
            // `format` said, which reinterpreted AWQ / GPTQ / WNA16 /
            // CompressedTensors bytes as a scheme they were never packed
            // with and returned wrong numbers with no error.
            grim_tensor::dtype::Storage::Unsupported(u) => {
                return Err(Error::Backend(format!(
                    "CPU quantized_matmul: {} is recognized but has no CPU decode path ({})",
                    u.name, u.reason
                )));
            }
            // AWQ is a whole-tensor, three-segment layout (qweight / qzeros /
            // scales, each u64-length-prefixed), so it goes through the
            // row-granular table rather than the block table above.
            grim_tensor::dtype::Storage::Awq(cfg) => {
                let fmt = grim_quant::RowPackedFormat {
                    rows: k,
                    row_len: n,
                    ..grim_quant::ROW_PACKED_AWQ
                };
                let _ = cfg;
                let c = grim_quant::row_packed_gemm(&fmt, a_data, b_bytes, m, n, k)?;
                return Ok((
                    Box::new(CpuStorage::new(c, out_shape.clone(), DType::F32)),
                    Box::new(ReadyHandle),
                ));
            }
            other => {
                return Err(Error::Backend(format!(
                    "CPU quantized_matmul: storage {other:?} has no CPU decode path \
                         (format {format:?})"
                )));
            }
        };

        // Convert transposed [N, K] dequantized weights to row-major [K, N]
        let mut b_rm = vec![0.0f32; k * n];
        for col in 0..n {
            for p in 0..k {
                b_rm[p * n + col] = b_dequant_transposed[col * k + p];
            }
        }

        let mut c_vec = vec![0.0f32; m * n];
        gemm_dispatch(a_data, &b_rm, &mut c_vec, m, n, k);

        Ok((
            Box::new(CpuStorage::new(c_vec, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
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
        _residuals: Option<&grim_tensor::backend::QuantizedMatmulBackwardResiduals>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let dy_st = a_storage(dy)?;
        let dy_data = dy_st.data();

        let b_bytes: Vec<u8> = if let Some(cs) = b_packed.as_any().downcast_ref::<CpuStorage>() {
            if let Some(rb) = &cs.raw_bytes {
                (**rb).clone()
            } else {
                cs.data().iter().map(|&f| f as u8).collect()
            }
        } else {
            vec![0u8; k * n]
        };

        let prov = b_packed.provenance();
        let outliers: Vec<(u32, f32)> = match &prov {
            QuantProvenance::WithResiduals {
                outlier_indices,
                outlier_values_bits,
                ..
            } => outlier_indices
                .iter()
                .zip(outlier_values_bits.iter())
                .map(|(&idx, &bits)| (idx, f32::from_bits(bits)))
                .collect(),
            _ => Vec::new(),
        };

        // GGUF-native Q8_0 resident bytes (34-byte blocks, scales in headers): decode with the canonical dequant_q80, matching the forward path.
        // Other storage dtypes keep the legacy dequant_row path (ResidualPacked training / synthetic buffers with external.
        let mut dx_vec = vec![0.0f32; m * k];
        if matches!(
            b_packed.dtype().storage,
            grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80)
        ) {
            let b_dequant = grim_quant::dequant_q80(&b_bytes, k * n).map_err(|e| {
                Error::Backend(format!(
                    "CPU quantized_matmul_backward_dx Q8_0 dequant: {e}"
                ))
            })?;
            gemm_dispatch(dy_data, &b_dequant, &mut dx_vec, m, k, n);
            return Ok((
                Box::new(CpuStorage::new(dx_vec, out_shape.clone(), DType::F32)),
                Box::new(ReadyHandle),
            ));
        }

        let scales_u8: Vec<u8> = b_scales
            .iter()
            .map(|&s| (s * 255.0).clamp(0.0, 255.0) as u8)
            .collect();

        let mut b_dequant = vec![0.0f32; n * k];
        for col in 0..n {
            let row_vals = crate::dequant_gemm::dequant_row(
                col,
                k,
                &b_bytes,
                &scales_u8,
                default_bpw,
                None,
                &outliers,
            );
            let start = col * k;
            b_dequant[start..start + k].copy_from_slice(&row_vals[..k]);
        }
        let mut dx_vec = vec![0.0f32; m * k];
        gemm_dispatch(dy_data, &b_dequant, &mut dx_vec, m, k, n);

        Ok((
            Box::new(CpuStorage::new(dx_vec, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }
}

impl RecurrentOps for CpuDevice {
    fn short_conv1d_causal_step(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        conv_state: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = a_storage(x)?;
        let w_s = a_storage(weight)?;
        let st_s = a_storage(conv_state)?;

        let x_data = x_s.data();
        let w_data = w_s.data();
        let st_data = st_s.data();

        let hidden = x_s.shape().dims().last().cloned().unwrap_or(0);
        let k_size = if hidden > 0 {
            w_s.data().len().checked_div(hidden).unwrap_or(0)
        } else {
            1
        };

        // Validate before indexing. `hidden` comes from the input and `out` is
        // sized from `out_shape`; a caller passing an undersized `out_shape`
        // used to panic on `out[h]` instead of getting an error.
        let out_elems = out_shape.elem_count();
        if hidden > out_elems {
            return Err(Error::Shape(format!(
                "short_conv1d_causal_step: hidden {hidden} exceeds out_shape {out_elems}"
            )));
        }
        let taps = k_size.saturating_sub(1);
        if hidden > 0 && st_data.len() < hidden * taps {
            return Err(Error::Shape(format!(
                "short_conv1d_causal_step: conv_state has {} elems, need {} \
                 (hidden {hidden} x taps {taps})",
                st_data.len(),
                hidden * taps
            )));
        }

        let mut out = vec![0.0f32; out_elems];
        for h in 0..hidden {
            let mut sum = 0.0f32;
            // conv_state is channel-major flat: tap k of channel h lives at
            // `h * (taps - 1) + k`. This is the layout the GPU kernel
            // (`grim_short_conv1d_causal_step`: `state_offset + k`), the
            // graph `sc_state` ring ([channel][tap]), and the `short_conv1d`
            // host fallback all share — verified by
            // `cpu_device_impl_agrees_with_fallback`. A tap-major read here
            // diverges ~0.26 on nonzero state and breaks any multi-call
            // chain that mixes this impl with the fallback/kernel.
            for k in 0..k_size.saturating_sub(1) {
                sum += st_data[h * (k_size - 1) + k] * w_data[h * k_size + k];
            }
            sum += x_data[h] * w_data[h * k_size + (k_size - 1)];
            if let Some(b) = bias {
                let b_s = a_storage(b)?;
                sum += b_s.data()[h];
            }
            out[h] = sum;
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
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
        let q_s = a_storage(q)?;
        let k_s = a_storage(k)?;
        let v_s = a_storage(v)?;
        let beta_s = a_storage(beta)?;
        let gate_s = a_storage(a_gate)?;
        let s_s = a_storage(recurrent_state)?;

        let q_data = q_s.data();
        let k_data = k_s.data();
        let v_data = v_s.data();
        let beta_val = beta_s.data()[0];
        let gate_val = gate_s.data()[0];

        let decay = gate_val.exp();
        let mut out = vec![0.0f32; out_shape.elem_count()];

        for i in 0..d_v {
            let col: Vec<f32> = s_s.data()[i..]
                .iter()
                .step_by(d_v)
                .take(d_k)
                .copied()
                .collect();
            let mut k_s_decayed = 0.0f32;
            for (k, sc) in k_data.iter().zip(&col) {
                k_s_decayed += k * (decay * sc);
            }
            let delta_i = beta_val * (v_data[i] - k_s_decayed);
            let mut out_i = 0.0f32;
            for ((q, k), sc) in q_data.iter().zip(k_data.iter()).zip(&col) {
                let s_new_ji = decay * sc + k * delta_i;
                out_i += q * s_new_ji;
            }
            out[i] = out_i;
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    /// Batched KDA step over every value head of one token, state updated in
    /// place. This is the reference the ROCm batched kernel is checked against,
    /// so it spells out the same steps `qwen35.rs::gated_delta_net_forward`
    /// performs on the host today.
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
        let cm_s = a_storage(conv_out)?;
        let al_s = a_storage(alpha)?;
        let be_s = a_storage(beta)?;
        let db_s = a_storage(dt_bias)?;
        let sa_s = a_storage(ssm_a)?;
        let nw_s = a_storage(norm_weight)?;
        let z_s = z.map(a_storage).transpose()?;
        let st_s = a_storage(state)?;

        if head_dim == 0 || num_value_heads == 0 || num_key_heads == 0 {
            return Err(Error::Shape(format!(
                "kda_batched: degenerate geometry v={num_value_heads} k={num_key_heads} d={head_dim}"
            )));
        }
        let key_dim = num_key_heads * head_dim;
        let value_dim = num_value_heads * head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let state_len = head_dim * head_dim;

        // Every dimension the kernel derives from the geometry is checked here
        // too, so a caller that sizes the stream from the attention q+k+v width
        // fails loudly instead of reading the wrong channels.
        let cm_raw = cm_s.data();
        if cm_raw.len() < conv_dim {
            return Err(Error::Shape(format!(
                "kda_batched: conv_out holds {} elements, need 2*key_dim+value_dim = {conv_dim}",
                cm_raw.len()
            )));
        }
        if st_s.data().len() < num_value_heads * state_len {
            return Err(Error::Shape(format!(
                "kda_batched: state holds {} floats, need {num_value_heads} heads x {state_len}",
                st_s.data().len()
            )));
        }

        // The state is updated in place and `data()` only lends a shared slice,
        // so this uses the same `as *mut` seam as `rwkv_wkv_recurrence`.
        let s_ptr = st_s.data.as_ptr() as *mut f32;

        // The reference does `ggml_silu` on the whole conv stream and only then
        // takes the q/k/v views, so the SiLU is applied here rather than being
        // the caller's job. Same function, one less stream-sized launch.
        let cm_silu: Vec<f32> = cm_raw.iter().map(|&x| kda_silu(x)).collect();
        let cm = &cm_silu;

        let mut out = vec![0.0f32; out_shape.elem_count()];
        let mut acc = vec![0.0f32; head_dim];

        for h in 0..num_value_heads {
            let kh = h % num_key_heads;
            // The conv stream is [q | k | v], NOT [k | k | v]. q and k are each
            // num_key_heads wide and tile out to num_value_heads (llama.cpp's
            // `ggml_repeat_4d`); v is num_value_heads wide.
            //   llama.cpp qwen35.cpp:404-424 — q_conv at byte offset 0,
            //   k_conv at key_dim, v_conv at 2*key_dim.
            //   vLLM qwen_gdn_linear_attn.py:704 — "Qwen3.5: weights are in
            //   [q, k, v, z] order".
            // Reading section 0 as k and sharing section 2 between q and v
            // drives the recurrence with the query and projects with the
            // values, which is coherent arithmetic on the wrong channels.
            let q_base = kh * head_dim;
            let k_base = key_dim + kh * head_dim;
            let v_base = 2 * key_dim + h * head_dim;

            let a_biased = al_s.data().get(h).copied().unwrap_or(0.0)
                + db_s.data().get(h).copied().unwrap_or(0.0);
            let gate = kda_softplus(a_biased) * sa_s.data().get(h).copied().unwrap_or(1.0);
            let beta_val = 1.0 / (1.0 + (-be_s.data().get(h).copied().unwrap_or(0.0)).exp());
            let decay = gate.exp();

            let k_l2 = kda_l2_norm(&cm[k_base..k_base + head_dim], eps);
            let q_l2 = kda_l2_norm(&cm[q_base..q_base + head_dim], eps);
            let v = &cm[v_base..v_base + head_dim];
            // The reference scales the head output by 1/sqrt(S_v) before the
            // gated norm (llama.cpp `gated_delta_net.cu:281` + `attn_data[col] =
            // attn_col * scale`; the chunked path folds the same factor into
            // `q = ggml_scale(q, 1/sqrtf(S_k))` at `delta-net-base.cpp:47`).
            // The subsequent RMS norm cancels most of it, but not exactly,
            // because of its eps.
            let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

            let s_head =
                unsafe { std::slice::from_raw_parts_mut(s_ptr.add(h * state_len), state_len) };
            for (j, slot) in acc.iter_mut().enumerate() {
                let row = &mut s_head[j * head_dim..(j + 1) * head_dim];
                // decay BEFORE the key dot; beta scales the whole delta term.
                let pred: f32 = k_l2
                    .iter()
                    .zip(row.iter())
                    .map(|(k, s)| k * (decay * s))
                    .sum();
                let delta = beta_val * (v[j] - pred);
                let mut a = 0.0f32;
                for (i, kk) in k_l2.iter().enumerate() {
                    let s = decay * row[i] + kk * delta;
                    row[i] = s;
                    a += q_l2[i] * s;
                }
                *slot = a * inv_sqrt_d;
            }

            // build_norm: RMS over the whole head, then the norm weight, then
            // the z gate — the reference's ordering.
            let ss: f32 = acc.iter().map(|a| a * a).sum();
            let inv_rms = 1.0 / ((ss / head_dim as f32) + eps).sqrt();
            for i in 0..head_dim {
                let w = nw_s.data().get(i).copied().unwrap_or(1.0);
                let g = match z_s {
                    Some(t) => kda_silu(t.data().get(h * head_dim + i).copied().unwrap_or(0.0)),
                    None => 1.0,
                };
                out[h * head_dim + i] = acc[i] * inv_rms * w * g;
            }
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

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
        let cm_s = a_storage(conv_out)?;
        let al_s = a_storage(alpha)?;
        let be_s = a_storage(beta)?;
        let db_s = a_storage(dt_bias)?;
        let sa_s = a_storage(ssm_a)?;
        let nw_s = a_storage(norm_weight)?;
        let z_s = z.map(a_storage).transpose()?;
        let st_s = a_storage(state)?;

        let key_dim = num_key_heads * head_dim;
        let value_dim = num_value_heads * head_dim;
        let conv_dim = 2 * key_dim + value_dim;

        let mut out = vec![0.0f32; seq_len * value_dim];
        let _values_per_group = (num_value_heads / num_key_heads.max(1)).max(1);

        let s_ptr = st_s.data.as_ptr() as *mut f32;
        let state_head_len = head_dim * head_dim;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        for t in 0..seq_len {
            let conv_t = &cm_s.data()[t * conv_dim..(t + 1) * conv_dim];
            let q_raw = &conv_t[..key_dim];
            let k_raw = &conv_t[key_dim..2 * key_dim];
            let v_raw = &conv_t[2 * key_dim..2 * key_dim + value_dim];

            for h in 0..num_value_heads {
                let kh = h % num_key_heads;
                let k_head = &k_raw[kh * head_dim..(kh + 1) * head_dim];
                let q_head = &q_raw[kh * head_dim..(kh + 1) * head_dim];
                let v_head = &v_raw[h * head_dim..(h + 1) * head_dim];

                let a_val = sa_s.data().get(h).copied().unwrap_or(1.0);
                let dt = db_s.data().get(h).copied().unwrap_or(0.0);
                let alpha_val = al_s
                    .data()
                    .get(t * num_value_heads + h)
                    .copied()
                    .unwrap_or(0.0);
                let beta_raw = be_s
                    .data()
                    .get(t * num_value_heads + h)
                    .copied()
                    .unwrap_or(0.0);

                let gate = kda_softplus(alpha_val + dt) * a_val;
                let decay = gate.exp();
                let beta_val = 1.0 / (1.0 + (-beta_raw).exp());

                let k_l2 = kda_l2_norm(k_head, eps);
                let q_l2 = kda_l2_norm(q_head, eps);

                let s_head = unsafe {
                    std::slice::from_raw_parts_mut(s_ptr.add(h * state_head_len), state_head_len)
                };

                let mut acc = vec![0.0f32; head_dim];
                for j in 0..head_dim {
                    let row = &mut s_head[j * head_dim..(j + 1) * head_dim];
                    let pred: f32 = k_l2
                        .iter()
                        .zip(row.iter())
                        .map(|(k, s)| k * (decay * s))
                        .sum();
                    let delta = beta_val * (kda_silu(v_head[j]) - pred);
                    let mut a = 0.0f32;
                    for (i, kk) in k_l2.iter().enumerate() {
                        let s = decay * row[i] + kk * delta;
                        row[i] = s;
                        a += q_l2[i] * s;
                    }
                    acc[j] = a * inv_sqrt_d;
                }

                let ss: f32 = acc.iter().map(|a| a * a).sum();
                let inv_rms = 1.0 / ((ss / head_dim as f32) + eps).sqrt();
                for i in 0..head_dim {
                    let w = nw_s.data().get(i).copied().unwrap_or(1.0);
                    let g = match z_s {
                        Some(t_z) => kda_silu(
                            t_z.data()
                                .get(t * value_dim + h * head_dim + i)
                                .copied()
                                .unwrap_or(0.0),
                        ),
                        None => 1.0,
                    };
                    out[t * value_dim + h * head_dim + i] = acc[i] * inv_rms * w * g;
                }
            }
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn rwkv_wkv_recurrence(
        &self,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        r: &dyn BackendStorage,
        time_first: &dyn BackendStorage,
        time_decay: &dyn BackendStorage,
        state_aa: &dyn BackendStorage,
        state_bb: &dyn BackendStorage,
        state_pp: &dyn BackendStorage,
        dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let k_s = a_storage(k)?;
        let v_s = a_storage(v)?;
        let r_s = a_storage(r)?;
        let tf_s = a_storage(time_first)?;
        let td_s = a_storage(time_decay)?;
        let aa_s = a_storage(state_aa)?;
        let bb_s = a_storage(state_bb)?;
        let pp_s = a_storage(state_pp)?;

        let k_d = k_s.data();
        let v_d = v_s.data();
        let r_d = r_s.data();
        let tf_d = tf_s.data();
        let td_d = td_s.data();

        let mut out = vec![0.0f32; out_shape.elem_count()];

        unsafe {
            let aa_ptr = aa_s.data.as_ptr() as *mut f32;
            let bb_ptr = bb_s.data.as_ptr() as *mut f32;
            let pp_ptr = pp_s.data.as_ptr() as *mut f32;

            for i in 0..dim {
                let k_ch = k_d[i];
                let v_ch = v_d[i];
                let r_ch = r_d[i];
                let tf_ch = tf_d[i];
                let td_ch = td_d[i];

                let aa_val = *aa_ptr.add(i);
                let bb_val = *bb_ptr.add(i);
                let pp_val = *pp_ptr.add(i);

                let ww = tf_ch + k_ch;
                let p = pp_val.max(k_ch);
                let e1 = (pp_val - p).exp();
                let e2 = (ww - p).exp();
                let num = e1 * aa_val + e2 * v_ch;
                let den = e1 * bb_val + e2;

                let sig_r = 1.0f32 / (1.0f32 + (-r_ch).exp());
                out[i] = sig_r * if den != 0.0f32 { num / den } else { 0.0f32 };

                *aa_ptr.add(i) = num;
                *bb_ptr.add(i) = den;
                *pp_ptr.add(i) = p + td_ch;
            }
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn rwkv_channel_mix_full(
        &self,
        x: &dyn BackendStorage,
        mix_k: &dyn BackendStorage,
        mix_r: &dyn BackendStorage,
        ffn_xx: &dyn BackendStorage,
        dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = a_storage(x)?;
        let mk_s = a_storage(mix_k)?;
        let mr_s = a_storage(mix_r)?;
        let xx_s = a_storage(ffn_xx)?;

        let x_d = x_s.data();
        let mk_d = mk_s.data();
        let mr_d = mr_s.data();

        let mut out = vec![0.0f32; out_shape.elem_count()];

        unsafe {
            let xx_ptr = xx_s.data.as_ptr() as *mut f32;

            for i in 0..dim {
                let x_val = x_d[i];
                let mk = mk_d[i];
                let mr = mr_d[i];
                let xx_val = *xx_ptr.add(i);

                let k_mix = mk * x_val + (1.0f32 - mk) * xx_val;
                let r_mix = mr * x_val + (1.0f32 - mr) * xx_val;

                let sig_r = 1.0f32 / (1.0f32 + (-r_mix).exp());
                out[i] = sig_r * k_mix.max(0.0f32);

                *xx_ptr.add(i) = x_val;
            }
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    fn delta_rule_decode(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        beta: f32,
        state: &dyn BackendStorage,
        d_k: usize,
        d_v: usize,
        num_heads: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = a_storage(q)?;
        let k_s = a_storage(k)?;
        let v_s = a_storage(v)?;
        let state_s = a_storage(state)?;

        let q_d = q_s.data();
        let k_d = k_s.data();
        let v_d = v_s.data();
        // The recurrence mutates `state` in place through a raw pointer, so the
        // same uniqueness contract as the mutating copies applies.
        require_unique_dst(&state_s, "delta_rule_decode")?;

        // Validate every buffer the loop below indexes before entering it.
        // `state` is mutated through a raw pointer, so an undersized state is
        // a heap overflow rather than a wrong answer: the old code corrupted
        // the allocator when `num_heads * d_k * d_v` exceeded the state length.
        let state_elems = num_heads
            .checked_mul(d_k)
            .and_then(|x| x.checked_mul(d_v))
            .ok_or_else(|| Error::Shape("delta_rule_decode: state size overflow".into()))?;
        if state_s.data().len() < state_elems {
            return Err(Error::Shape(format!(
                "delta_rule_decode: state has {} elems, need {state_elems} \
                 (num_heads {num_heads} x d_k {d_k} x d_v {d_v})",
                state_s.data().len()
            )));
        }
        let qk_elems = num_heads
            .checked_mul(d_k)
            .ok_or_else(|| Error::Shape("delta_rule_decode: q/k size overflow".into()))?;
        if q_d.len() < qk_elems || k_d.len() < qk_elems {
            return Err(Error::Shape(format!(
                "delta_rule_decode: q has {} and k has {} elems, need {qk_elems}",
                q_d.len(),
                k_d.len()
            )));
        }
        let v_elems = num_heads
            .checked_mul(d_v)
            .ok_or_else(|| Error::Shape("delta_rule_decode: v size overflow".into()))?;
        if v_d.len() < v_elems {
            return Err(Error::Shape(format!(
                "delta_rule_decode: v has {} elems, need {v_elems}",
                v_d.len()
            )));
        }

        let mut out = vec![0.0f32; out_shape.elem_count()];
        if out.len() < v_elems {
            return Err(Error::Shape(format!(
                "delta_rule_decode: out_shape has {} elems, need {v_elems}",
                out.len()
            )));
        }

        unsafe {
            let state_ptr = state_s.data.as_ptr() as *mut f32;

            for head in 0..num_heads {
                let state_base = head * d_k * d_v;
                let q_base = head * d_k;
                let k_base = head * d_k;
                let v_base = head * d_v;
                let out_base = head * d_v;

                for i in 0..d_v {
                    let mut sk = 0.0f32;
                    for j in 0..d_k {
                        sk += *state_ptr.add(state_base + i * d_k + j) * k_d[k_base + j];
                    }

                    let delta_v = beta * (v_d[v_base + i] - sk);

                    for j in 0..d_k {
                        *state_ptr.add(state_base + i * d_k + j) += delta_v * k_d[k_base + j];
                    }

                    let mut acc = 0.0f32;
                    for j in 0..d_k {
                        acc += q_d[q_base + j] * *state_ptr.add(state_base + i * d_k + j);
                    }

                    out[out_base + i] = acc;
                }
            }
        }

        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    /// Host reference for the Mamba single-step selective scan.
    ///
    /// Mirrors `grim_selective_scan` (`grim-backend-rocm/src/kernels/selective_scan.rs:25`)
    /// operation for operation, so the CPU path is an oracle for the HIP one:
    ///
    /// ```text
    /// for s in 0..d_state:
    ///     h[n][s] = a[n][s] * h[n][s] + dt[n] * x[b][n] * b[n][s]
    ///     y[b][n] += c[n] * h[n][s]
    /// y[b][n] += d[n] * x[b][n]
    /// ```
    ///
    /// `a` is used **as given** — the kernel's contract is that the caller has
    /// already applied `A = exp(a_log + 1)` on the host, so applying `exp` here
    /// as well would double-transform and diverge from the device. The trait's
    /// `d` argument is both the dt bias and the D bypass, matching the ROCm
    /// launcher, which passes one pointer for both.
    ///
    /// `state` is `[batch, d_inner, d_state]` and is updated in place, so the
    /// same uniqueness contract as the other mutating ops applies.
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
        _seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = a_storage(x)?;
        let a_s = a_storage(a)?;
        let b_s = a_storage(b)?;
        let c_s = a_storage(c)?;
        let d_s = a_storage(d)?;
        let state_s = a_storage(state)?;
        require_unique_dst(&state_s, "selective_scan")?;

        let (x_d, a_d, b_d, c_d, d_d) =
            (x_s.data(), a_s.data(), b_s.data(), c_s.data(), d_s.data());
        let n_elems = batch
            .checked_mul(dim_dinner)
            .ok_or_else(|| Error::Shape("selective_scan: batch*dim_dinner overflow".into()))?;
        let state_elems = n_elems
            .checked_mul(dim_dstate)
            .ok_or_else(|| Error::Shape("selective_scan: state size overflow".into()))?;
        if x_d.len() < n_elems {
            return Err(Error::Shape(format!(
                "selective_scan: x has {} elements, need {n_elems}",
                x_d.len()
            )));
        }
        if a_d.len() < n_elems * dim_dstate || b_d.len() < n_elems * dim_dstate {
            return Err(Error::Shape(format!(
                "selective_scan: a has {} and b has {} elements, need {} each",
                a_d.len(),
                b_d.len(),
                n_elems * dim_dstate
            )));
        }
        if c_d.len() < dim_dinner || d_d.len() < dim_dinner {
            return Err(Error::Shape(format!(
                "selective_scan: c has {} and d has {} elements, need {dim_dinner}",
                c_d.len(),
                d_d.len()
            )));
        }
        if state_s.data().len() < state_elems {
            return Err(Error::Shape(format!(
                "selective_scan: state has {} elements, need {state_elems} \
                 (batch {batch} x d_inner {dim_dinner} x d_state {dim_dstate})",
                state_s.data().len()
            )));
        }
        let out_elems = out_shape.elem_count();
        if out_elems < n_elems {
            return Err(Error::Shape(format!(
                "selective_scan: out_shape has {out_elems} elements, need {n_elems}"
            )));
        }

        // The trait's `d` argument is both the D bypass and the dt bias: the
        // ROCm launcher passes the same pointer for `d_tensor` and `dt_tensor`
        // (`device_recurrent.rs:1073-1074`). Both uses below read `d_d[n]`.
        let mut out = vec![0.0f32; out_elems];
        // SAFETY: `require_unique_dst` proved this is the only owner of the
        // state allocation, and every index written is bounds-checked above
        // (`state_s.data().len() >= state_elems`).
        let state_ptr = state_s.data.as_ptr() as *mut f32;
        unsafe {
            for bi in 0..batch {
                for n in 0..dim_dinner {
                    let x_n = x_d[bi * dim_dinner + n];
                    let a_row = &a_d[n * dim_dstate..(n + 1) * dim_dstate];
                    let b_row = &b_d[n * dim_dstate..(n + 1) * dim_dstate];
                    let h_row = state_ptr.add((bi * dim_dinner + n) * dim_dstate);
                    let mut y = 0.0f32;
                    for s in 0..dim_dstate {
                        let h_new = a_row[s] * *h_row.add(s) + d_d[n] * x_n * b_row[s];
                        *h_row.add(s) = h_new;
                        y += c_d[n] * h_new;
                    }
                    out[bi * dim_dinner + n] = y + d_d[n] * x_n;
                }
            }
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }

    /// Host reference for the **headed** Mamba selective scan.
    ///
    /// Mirrors `grim_selective_scan_headed` (`kernels/selective_scan.rs:120`):
    /// per-head decay and dt, a shared `b`/`c` state vector, and a per-head
    /// bypass. `d_inner = n_heads * head_dim_ssm`; head `h` owns rows
    /// `[h * head_dim_ssm, (h + 1) * head_dim_ssm)`.
    ///
    /// ```text
    /// decay_h = exp(dt[h] * a[h])
    /// h[n][s] = decay_h * h[n][s] + b[s] * x[n] * dt[h]
    /// y[n]    = Σ_s c[s] * h[n][s] + d[h] * x[n] * dt[h]
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn selective_scan_headed(
        &self,
        x: &dyn BackendStorage,
        dt: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        c: &dyn BackendStorage,
        d: &dyn BackendStorage,
        state: &dyn BackendStorage,
        n_heads: usize,
        d_state: usize,
        head_dim_ssm: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = a_storage(x)?;
        let dt_s = a_storage(dt)?;
        let a_s = a_storage(a)?;
        let b_s = a_storage(b)?;
        let c_s = a_storage(c)?;
        let d_s = a_storage(d)?;
        let state_s = a_storage(state)?;
        require_unique_dst(&state_s, "selective_scan_headed")?;

        let d_inner = n_heads.checked_mul(head_dim_ssm).ok_or_else(|| {
            Error::Shape("selective_scan_headed: n_heads*head_dim overflow".into())
        })?;
        let state_elems = d_inner
            .checked_mul(d_state)
            .ok_or_else(|| Error::Shape("selective_scan_headed: state size overflow".into()))?;

        let (x_d, dt_d, a_d, b_d, c_d, d_d) = (
            x_s.data(),
            dt_s.data(),
            a_s.data(),
            b_s.data(),
            c_s.data(),
            d_s.data(),
        );
        if x_d.len() < d_inner {
            return Err(Error::Shape(format!(
                "selective_scan_headed: x has {} elements, need {d_inner}",
                x_d.len()
            )));
        }
        if dt_d.len() < n_heads || a_d.len() < n_heads || d_d.len() < n_heads {
            return Err(Error::Shape(format!(
                "selective_scan_headed: dt has {}, a has {}, d has {}; need {n_heads} each",
                dt_d.len(),
                a_d.len(),
                d_d.len()
            )));
        }
        if b_d.len() < d_state || c_d.len() < d_state {
            return Err(Error::Shape(format!(
                "selective_scan_headed: b has {} and c has {} elements, need {d_state}",
                b_d.len(),
                c_d.len()
            )));
        }
        if state_s.data().len() < state_elems {
            return Err(Error::Shape(format!(
                "selective_scan_headed: state has {} elements, need {state_elems} \
                 (d_inner {d_inner} x d_state {d_state})",
                state_s.data().len()
            )));
        }
        let out_elems = out_shape.elem_count();
        if out_elems < d_inner {
            return Err(Error::Shape(format!(
                "selective_scan_headed: out_shape has {out_elems} elements, need {d_inner}"
            )));
        }

        let mut out = vec![0.0f32; out_elems];
        // SAFETY: sole ownership proven above; every index is bounds-checked.
        let state_ptr = state_s.data.as_ptr() as *mut f32;
        unsafe {
            for n in 0..d_inner {
                let h = n / head_dim_ssm;
                let dt_h = dt_d[h];
                let decay = (dt_h * a_d[h]).exp();
                let h_row = state_ptr.add(n * d_state);
                let mut y = 0.0f32;
                for s in 0..d_state {
                    let h_new = decay * *h_row.add(s) + b_d[s] * x_d[n] * dt_h;
                    *h_row.add(s) = h_new;
                    y += c_d[s] * h_new;
                }
                out[n] = y + d_d[h] * x_d[n] * dt_h;
            }
        }
        Ok((
            Box::new(CpuStorage::new(out, out_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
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
        let a_s = a_storage(a_log)?;
        let b_s = a_storage(b)?;
        let d_s = a_storage(d)?;
        let dy_s = a_storage(d_y)?;
        let x_s = a_storage(x)?;

        let a_d = a_s.data();
        let b_d = b_s.data();
        let d_d = d_s.data();
        let dy_d = dy_s.data();
        let _x_d = x_s.data();

        let b_idx = batch_index as usize;
        let d_in = d_inner as usize;
        let d_st = d_state as usize;

        let mut dx_vec = vec![0.0f32; d_x_shape.elem_count()];
        let mut dh_vec = vec![0.0f32; d_h_prev_shape.elem_count()];

        for n in 0..d_in {
            let dy_n = dy_d.get(b_idx * d_in + n).copied().unwrap_or(0.0);
            let d_val = d_d.get(n).copied().unwrap_or(0.0);
            let mut dx_val = d_val * dy_n;

            for s in 0..d_st {
                let a_val = a_d.get(n * d_st + s).copied().unwrap_or(0.0);
                let b_val = b_d.get(n * d_st + s).copied().unwrap_or(0.0);

                // d_h_prev[s] = a[s] * dy_n
                dh_vec[(b_idx * d_in + n) * d_st + s] = a_val * dy_n;
                dx_val += b_val * dy_n;
            }

            dx_vec[b_idx * d_in + n] = dx_val;
        }

        Ok((
            Box::new(CpuStorage::new(dx_vec, d_x_shape.clone(), DType::F32)),
            Box::new(CpuStorage::new(dh_vec, d_h_prev_shape.clone(), DType::F32)),
            Box::new(ReadyHandle),
        ))
    }
}

impl CollectiveOps for CpuDevice {}

impl MemoryOps for CpuDevice {
    fn from_cpu_bytes(
        &self,
        data: &[u8],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        // U8 arith is BYTE-addressed on every backend: the packed KV pages
        // (WhiteCrow 67 B per 128-value group, int4 half-byte codes, ...)
        // upload staging buffers whose length need not be a multiple of 4.
        // Keying on `Storage::Native` alone interpreted U8 blobs as f32 and
        // rejected any non-multiple-of-4 length; the ROCm dispatcher checks
        // `arith` first, so the same call succeeded there while the CPU
        // paged-quant path faulted with "expected [268], got [67]".
        if dtype.arith == grim_tensor::ArithType::U8 {
            return Ok(Box::new(CpuStorage::from_raw_bytes(
                data.to_vec(),
                shape.clone(),
                dtype,
            )));
        }
        // Native f32: interpret bytes as f32.
        match dtype.storage {
            grim_tensor::dtype::Storage::Native => {
                if data.len() % 4 != 0 {
                    return Err(Error::ShapeMismatch {
                        expected: vec![shape.elem_count() * 4],
                        got: vec![data.len()],
                    });
                }
                let f32_data: Vec<f32> = data
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect();
                Ok(Box::new(CpuStorage::new(f32_data, shape.clone(), dtype)))
            }
            _ => Ok(Box::new(CpuStorage::from_raw_bytes(
                data.to_vec(),
                shape.clone(),
                dtype,
            ))),
        }
    }

    fn alloc_storage(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        ensure_cpu_native(&dtype)?;
        let n = shape.elem_count();
        // Task 2.3 follow-up: U8 arith is BYTE-addressed (packed KV pages).
        // Allocate a zeroed raw-byte buffer, not an f32 vec, so
        // `copy_bytes_into` has a raw_bytes target to write into.
        if dtype.arith == grim_tensor::ArithType::U8 {
            return Ok(Box::new(CpuStorage::from_raw_bytes(
                vec![0u8; n],
                shape.clone(),
                dtype,
            )));
        }
        Ok(Box::new(CpuStorage::new(
            vec![0.0f32; n],
            shape.clone(),
            dtype,
        )))
    }

    fn copy_slice_into(
        &self,
        dst: &dyn BackendStorage,
        src: &dyn BackendStorage,
        dst_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        self.copy_slice_range(dst, dst_elem_offset, src, 0, count)
    }

    fn copy_slice_range(
        &self,
        dst: &dyn BackendStorage,
        dst_elem_offset: usize,
        src: &dyn BackendStorage,
        src_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        let dst_st = a_storage(dst)?;
        let src_st = a_storage(src)?;
        require_unique_dst(&dst_st, "copy_slice_range")?;
        let src_data = src_st.data();
        if src_elem_offset + count > src_data.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![src_elem_offset + count],
                got: vec![src_data.len()],
            });
        }
        let dst_len = dst_st.data.len();
        if dst_elem_offset + count > dst_len {
            return Err(Error::IndexOutOfBounds(format!(
                "copy_slice_range: offset {} + count {} > dst len {}",
                dst_elem_offset, count, dst_len
            )));
        }
        unsafe {
            let dst_ptr = dst_st.data.as_ptr() as *mut f32;
            let dst_slice = std::slice::from_raw_parts_mut(dst_ptr.add(dst_elem_offset), count);
            dst_slice.copy_from_slice(&src_data[src_elem_offset..src_elem_offset + count]);
        }
        Ok(())
    }

    /// Task 2.3 follow-up: byte-exact copy for PACKED KV pages. The paged
    /// quant path stages raw bytes (WhiteCrow 67 B groups, int4 half-bytes)
    /// whose length is not a multiple of 4 and whose dst is a `raw_bytes`
    /// storage — the f32-indexed `copy_slice_range` cannot serve it.
    /// Byte-counted offsets and count, same raw-pointer mutation through the
    /// Arc as `copy_slice_range` above.
    fn copy_bytes_into(
        &self,
        dst: &dyn BackendStorage,
        dst_byte_offset: usize,
        src: &dyn BackendStorage,
        src_byte_offset: usize,
        count: usize,
    ) -> Result<()> {
        let dst_st = a_storage(dst)?;
        let src_st = a_storage(src)?;
        require_unique_raw_dst(&dst_st, "copy_bytes_into")?;
        let dst_rb = dst_st
            .raw_bytes
            .as_deref()
            .ok_or_else(|| Error::Backend("copy_bytes_into: dst has no raw_bytes buffer".into()))?;
        let src_rb = src_st
            .raw_bytes
            .as_deref()
            .ok_or_else(|| Error::Backend("copy_bytes_into: src has no raw_bytes buffer".into()))?;
        if src_byte_offset + count > src_rb.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![src_byte_offset + count],
                got: vec![src_rb.len()],
            });
        }
        if dst_byte_offset + count > dst_rb.len() {
            return Err(Error::IndexOutOfBounds(format!(
                "copy_bytes_into: dst [{}, {}) out of bounds for {} raw bytes",
                dst_byte_offset,
                dst_byte_offset + count,
                dst_rb.len()
            )));
        }
        unsafe {
            let dst_ptr = dst_rb.as_ptr() as *mut u8;
            let dst_slice = std::slice::from_raw_parts_mut(dst_ptr.add(dst_byte_offset), count);
            dst_slice.copy_from_slice(&src_rb[src_byte_offset..src_byte_offset + count]);
        }
        Ok(())
    }
}

impl GraphCaptureOps for CpuDevice {
    // Bridge the inherent CPU graph-capture implementation into the `BackendDevice` trait contract so generic `&dyn BackendDevice` callers (model
    // runners, the same path GPU backends use) see the real CPU capture instead of the trait default `Err(Unimplemented)`.
    fn begin_graph_capture(&self, key: &str) -> Result<()> {
        CpuDevice::begin_graph_capture(self, key)
    }

    fn end_graph_capture(&self, key: &str) -> Result<()> {
        CpuDevice::end_graph_capture(self, key)
    }

    fn replay_graph(&self, key: &str) -> Result<bool> {
        CpuDevice::replay_graph(self, key)
    }

    fn has_captured_graph(&self, key: &str) -> bool {
        self.graphs.has_captured(key)
    }
}

impl grim_tensor::BackendDevice for CpuDevice {
    /// The CPU backend's declared capability surface.
    ///
    /// Every entry here is backed by a real host kernel and a test in this
    /// crate; everything omitted refuses loudly with a named `Err` rather than
    /// guessing. `grim-backend-tests::backend_capability_matrix` asserts this
    /// declaration matches observed behaviour, so the list cannot drift into a
    /// lie the way the pre-Phase-1 runtime refusals did.
    fn capabilities(&self) -> grim_tensor::CapabilitySet {
        use grim_tensor::{AttentionKind, OpCapability, RecurrentKind};
        let mut set = grim_tensor::CapabilitySet::none();
        set.insert(OpCapability::CoreTensor);
        set.insert(OpCapability::Elementwise);
        set.insert(OpCapability::Memory);
        set.insert(OpCapability::GraphCapture);
        // Sampling is declared because the trait's default `sample_on_device`
        // is a real host implementation (greedy / top-k / top-p over
        // `to_cpu_vec_f32`), not a refusal. The penalty and speculative
        // variants are *not* declared — those defaults do refuse.
        set.insert(OpCapability::Sampling);
        // Attention: dense, paged and absorbed-MLA serve. The quantized-KV,
        // tree and cross variants still refuse by name.
        set.insert(OpCapability::Attention(AttentionKind::Dense));
        set.insert(OpCapability::Attention(AttentionKind::Paged));
        set.insert(OpCapability::Attention(AttentionKind::MlaAbsorbed));
        // Sage is declared because it *answers*: the CPU override forwards to
        // dense f32 `qkv_attention` rather than refusing. That is a documented
        // precision-class fallback, not a native INT8/FP8 block-scaled kernel —
        // Phase 5 is what would make the declaration mean what it says.
        set.insert(OpCapability::Attention(AttentionKind::Sage));
        // Recurrent: the KDA family, the RWKV-4 WKV recurrence, the fused
        // channel mix and the Mamba single-step scan are real host recurrences.
        // `rwkv_time_mix` is *not* overridden and its default refuses;
        // `selective_scan_headed` has no CPU kernel yet. `delta_rule_decode` is
        // a real host recurrence.
        set.insert(OpCapability::Recurrent(RecurrentKind::ShortConv));
        set.insert(OpCapability::Recurrent(RecurrentKind::Kda));
        set.insert(OpCapability::Recurrent(RecurrentKind::RwkvChannelMix));
        set.insert(OpCapability::Recurrent(RecurrentKind::DeltaRule));
        set.insert(OpCapability::Recurrent(RecurrentKind::SelectiveScan));
        set.insert(OpCapability::Recurrent(RecurrentKind::SelectiveScanHeaded));
        // Fusion: the two scalar epilogues that exist.
        set.insert(OpCapability::Fusion);
        set.insert(OpCapability::Autograd);
        // Quantized GEMM: exactly the formats with a packed host kernel. The
        // rest decode to f32 and run the generic GEMM, which is a real (slow)
        // implementation rather than a refusal, so they are declared too — the
        // performance tier is Phase 3/4 work, not a capability question.
        for fmt in [
            grim_tensor::QuantFormat::Q8_0,
            grim_tensor::QuantFormat::Q4K,
            grim_tensor::QuantFormat::Q5K,
            grim_tensor::QuantFormat::Q6K,
            grim_tensor::QuantFormat::Q2K,
            grim_tensor::QuantFormat::Q2_0,
            grim_tensor::QuantFormat::Q3K,
            grim_tensor::QuantFormat::Iq1S,
            grim_tensor::QuantFormat::Iq1M,
            grim_tensor::QuantFormat::Iq2S,
            grim_tensor::QuantFormat::Iq2Xs,
            grim_tensor::QuantFormat::Iq2Xxs,
            grim_tensor::QuantFormat::Iq3S,
            grim_tensor::QuantFormat::Iq3Xxs,
            grim_tensor::QuantFormat::Iq4Nl,
            grim_tensor::QuantFormat::Iq4Xs,
            grim_tensor::QuantFormat::GsqRco3p5,
            grim_tensor::QuantFormat::Fp4,
            grim_tensor::QuantFormat::Fp4Block16,
            grim_tensor::QuantFormat::Fp8,
            grim_tensor::QuantFormat::Fp8Block16,
            grim_tensor::QuantFormat::Fp8Block128,
            grim_tensor::QuantFormat::Fp8Blocked16,
            grim_tensor::QuantFormat::Fp8Sparse24,
            grim_tensor::QuantFormat::Fp8Sparse24Hw,
            grim_tensor::QuantFormat::Int8PerChannel,
            grim_tensor::QuantFormat::TreePie,
            grim_tensor::QuantFormat::Nf4,
            grim_tensor::QuantFormat::W4A16,
            grim_tensor::QuantFormat::W4A4OstQuant,
        ] {
            // WhiteCrow is the one format with no host decode at all; it is
            // deliberately absent from this list.
            set.insert(OpCapability::QuantGemm(fmt));
        }
        set
    }
}

impl BackendStorage for CpuStorage {
    fn dtype(&self) -> DType {
        self.dtype.clone()
    }
    fn provenance(&self) -> QuantProvenance {
        self.provenance.clone()
    }
    fn shape(&self) -> &Shape {
        &self.shape
    }
    fn quant_scales(&self) -> Option<&[f32]> {
        self.quant_scales.as_deref()
    }
    /// CPU canonical layout is `Vec<f32>` (integers stored as f32 values), so the u32 view is a straight cast - correct for F32, U32 and I64 dtypes alike.
    /// Mirrors the `to_cpu_vec_f32` dequant fallback for quantized storage.
    fn to_cpu_vec_u32(&self) -> Result<Vec<u32>> {
        Ok(self
            .to_cpu_vec_f32()?
            .into_iter()
            .map(|v| v as u32)
            .collect())
    }
    fn to_cpu_vec_f32(&self) -> Result<Vec<f32>> {
        if !self.data.is_empty() || self.dtype.storage == Storage::Native {
            return Ok((*self.data).clone());
        }
        let raw = self.raw_bytes.as_deref().ok_or_else(|| {
            Error::Backend("to_cpu_vec_f32: quantized storage with no raw_bytes".into())
        })?;
        // Quantized storage with raw_bytes: dequantize to f32 (mirrors the ROCm `to_cpu_vec_f32` host-dequant fallback) rather than casting
        // bytes to f32, which would produce one f32 per byte and blow past the element count.
        let n = self.shape.elem_count();
        match &self.dtype.storage {
            Storage::Native => Ok((*self.data).clone()),
            Storage::KQuant(scheme) => match scheme {
                grim_tensor::dtype::KQuantScheme::Q2K => grim_quant::dequant_q2k(raw, n),
                grim_tensor::dtype::KQuantScheme::Q3K => grim_quant::dequant_q3k(raw, n),
                grim_tensor::dtype::KQuantScheme::Q4K => grim_quant::dequant_q4k(raw, n),
                grim_tensor::dtype::KQuantScheme::Q5K => grim_quant::dequant_q5k(raw, n),
                grim_tensor::dtype::KQuantScheme::Q6K => grim_quant::dequant_q6k(raw, n),
                grim_tensor::dtype::KQuantScheme::Q80 => grim_quant::dequant_q80(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ4NL => grim_quant::dequant_iq4nl(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ4XS => grim_quant::dequant_iq4xs(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ3XXS => grim_quant::dequant_iq3xxs(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ3S => grim_quant::dequant_iq3s(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ2XXS => grim_quant::dequant_iq2xxs(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ2XS => grim_quant::dequant_iq2xs(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ2S => grim_quant::dequant_iq2s(raw, n),
                // Upstream Q2_0 (tag 42): 64 weights per 18-byte block, codebook {-1,0,+1,+2}.
                grim_tensor::dtype::KQuantScheme::Q2_0 => grim_quant::dequant_q2_0(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ1S => grim_quant::dequant_iq1s(raw, n),
                grim_tensor::dtype::KQuantScheme::IQ1M => grim_quant::dequant_iq1_m(raw, n),
                // Prism GSQRCO (tag 81): same geometry, codebook {-2,-1,0,+1}.
                grim_tensor::dtype::KQuantScheme::GsqRco3p5 => {
                    grim_quant::dequant_gsq_rco_3p5(raw, n)
                }
            },
            Storage::FloatPack(fp) => match fp {
                grim_tensor::dtype::FloatPackScheme::Fp4 => grim_quant::dequant_fp4(raw, n),
                grim_tensor::dtype::FloatPackScheme::Nf4 => grim_quant::dequant_nf4(raw, n),
                grim_tensor::dtype::FloatPackScheme::Fp8 => grim_quant::dequant_fp8(raw, n),
                grim_tensor::dtype::FloatPackScheme::Fp8Blocked16 => {
                    // Blocked WhiteRaven layout needs (n, k) to unblock;
                    // dequant_fp8 would misread codes as a scale header.
                    let dims = self.shape.dims();
                    if dims.len() < 2 {
                        return Err(Error::Backend(format!(
                            "Fp8Blocked16 host dequant needs [n, k] shape, got {:?}",
                            dims
                        )));
                    }
                    let (nn, kk) = (dims[dims.len() - 2], dims[dims.len() - 1]);
                    grim_quant::dequant_fp8_blocked16(raw, nn, kk)
                }
                grim_tensor::dtype::FloatPackScheme::TreePie => {
                    Ok(grim_quant::tree_pie::dequant_tree_pie_bytes(raw, n))
                }
                grim_tensor::dtype::FloatPackScheme::MxFp4 => grim_quant::dequant_mxfp4(raw, n),
                grim_tensor::dtype::FloatPackScheme::MxFp8 => grim_quant::dequant_mxfp8(raw, n),
                grim_tensor::dtype::FloatPackScheme::NvFp4 => grim_quant::dequant_nvfp4(raw, n),
                grim_tensor::dtype::FloatPackScheme::NutFp4 => {
                    grim_quant::dequant_nutcracker(raw, n)
                }
            },
            Storage::Block(block_type) => match block_type {
                grim_tensor::dtype::BlockDtype::Q4_0 => grim_quant::dequant_q4_0(raw, n),
                grim_tensor::dtype::BlockDtype::Q4_1 => grim_quant::dequant_q4_1(raw, n),
                grim_tensor::dtype::BlockDtype::Fp4 => grim_quant::dequant_fp4(raw, n),
                grim_tensor::dtype::BlockDtype::Nf4 => grim_quant::dequant_nf4(raw, n),
                grim_tensor::dtype::BlockDtype::Fp8 => grim_quant::dequant_fp8(raw, n),
                grim_tensor::dtype::BlockDtype::Fp8Block128 => {
                    grim_quant::dequant_fp8_block128(raw)
                }
                grim_tensor::dtype::BlockDtype::Fp4Block16 => {
                    grim_quant::dequant_fp4_block16(raw, n)
                }
                // GreyRaven 2:4: the packed form exists (`pack_grey_raven`);
                // decode to the pruned dense model. What does not exist yet
                // is the production SWMMAC kernel, not the bytes.
                grim_tensor::dtype::BlockDtype::Fp8Sparse24 => {
                    grim_quant::grey_raven::dequant_grey_raven(raw, n)
                        .map_err(|e| Error::Backend(format!("CPU GreyRaven dequant: {e}")))
                }
                // GreyRaven-HW: same shape problem as Int8PerChannel below --
                // tiling needs (rows, cols), this entry point has only an
                // element count. Use a shaped path.
                grim_tensor::dtype::BlockDtype::Fp8Sparse24Hw => {
                    Err(Error::Backend(
                        "CPU to_cpu_vec_f32: Fp8Sparse24Hw needs (rows, cols) tiling geometry; use a shaped decode path".to_string(),
                    ))
                }
                // ForestRaven: per-row absmax INT8. This shape-less entry point
                // (`raw`, `n`) cannot recover the row count the scale stream
                // needs -- use the shaped paths (varbuilder materialization,
                // CPU quantized_matmul, convert dequant), which pass (n, k).
                // Refusing beats decoding with a guessed geometry.
                grim_tensor::dtype::BlockDtype::Int8PerChannel => {
                    Err(Error::Backend(
                        "CPU to_cpu_vec_f32: Int8PerChannel needs (n, k) geometry for the scale stream; use a shaped decode path".to_string(),
                    ))
                }
                grim_tensor::dtype::BlockDtype::Fp8Block16 => {
                    grim_quant::dequant_fp8_block16(raw, n)
                }
                // Prism PQ2_0: flat 128-weight blocks — the flat entry point
                // has exactly the geometry the decoder needs.
                grim_tensor::dtype::BlockDtype::Pq2_0 => {
                    grim_quant::dequant_pq2_0(raw, n)
                }
            },
            // ResidualPacked is the one quant storage whose layout is *not*
            // self-describing: codes are mixed-bitwidth with an optional
            // additive backup layer and outlier overrides, all driven by
            // `QuantProvenance`. `dequant_gemm::dequant_row` already implements
            // exactly that decode (and is what `quantized_matmul` uses), so the
            // flat entry point iterates rows through it. Row scales come from
            // `quant_scales`; a table without them decodes at scale 1.0, which
            // is what `dequant_row` does for an empty scale slice.
            Storage::ResidualPacked(cfg) => {
                let dims = self.shape.dims();
                let cols = dims.last().copied().unwrap_or(n);
                if cols == 0 || n % cols != 0 {
                    return Err(Error::Backend(format!(
                        "to_cpu_vec_f32: ResidualPacked needs a shape whose last dim divides \
                         {n} elements, got {dims:?}"
                    )));
                }
                let rows = n / cols;
                let outliers: Vec<(u32, f32)> = match &self.provenance {
                    QuantProvenance::WithResiduals {
                        outlier_indices,
                        outlier_values_bits,
                        ..
                    } => outlier_indices
                        .iter()
                        .zip(outlier_values_bits.iter())
                        .map(|(&idx, &bits)| (idx, f32::from_bits(bits)))
                        .collect(),
                    _ => Vec::new(),
                };
                let scales_u8: Vec<u8> = self
                    .quant_scales
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|&s| (s * 255.0).clamp(0.0, 255.0) as u8)
                    .collect();
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let vals =
                        crate::dequant_gemm::dequant_row(r, cols, raw, &scales_u8, cfg.bpw, None, &outliers);
                    out[r * cols..(r + 1) * cols].copy_from_slice(&vals[..cols]);
                }
                Ok(out)
            }
            // GroupInt (GPTQ / EfficientQAT) is four length-prefixed segments —
            // qweight, qzeros, scales, g_idx — each preceded by a u64 LE length.
            // The split is the same one `grim_nn::varbuilder::dequant_to_f32`
            // performs, so both host paths agree on the layout by construction.
            Storage::GroupInt(cfg) => {
                let mut cursor = 0usize;
                let mut read_segment = |what: &str| -> Result<Vec<u8>> {
                    if cursor + 8 > raw.len() {
                        return Err(Error::Backend(format!(
                            "to_cpu_vec_f32: truncated GroupInt header before {what}"
                        )));
                    }
                    let len =
                        u64::from_le_bytes(raw[cursor..cursor + 8].try_into().unwrap()) as usize;
                    cursor += 8;
                    if cursor + len > raw.len() {
                        return Err(Error::Backend(format!(
                            "to_cpu_vec_f32: truncated GroupInt segment {what} \
                             (expected {len} bytes)"
                        )));
                    }
                    let seg = raw[cursor..cursor + len].to_vec();
                    cursor += len;
                    Ok(seg)
                };
                let qweight = read_segment("qweight")?;
                let qzeros = read_segment("qzeros")?;
                let scales = read_segment("scales")?;
                let g_idx = read_segment("g_idx")?;
                let g_idx_opt = if g_idx.is_empty() {
                    None
                } else {
                    Some(g_idx.as_slice())
                };
                grim_quant::dequant_gptq_group_int(
                    &qweight,
                    &qzeros,
                    &scales,
                    g_idx_opt,
                    self.shape.dims(),
                    cfg.bits as u32,
                    cfg.group_size,
                )
                .map_err(|e| Error::Backend(format!("CPU to_cpu_vec_f32 GroupInt: {e}")))
            }
            other => Err(Error::Unimplemented(format!(
                "to_cpu_vec_f32: storage variant {:?} not supported on CPU",
                other
            ))),
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn relabel_storage(&self, new_shape: &Shape) -> Result<Box<dyn BackendStorage>> {
        if self.shape.elem_count() != new_shape.elem_count() {
            return Err(Error::Shape(format!(
                "relabel_storage: element count mismatch (current {} vs requested {})",
                self.shape.elem_count(),
                new_shape.elem_count()
            )));
        }
        let relabeled = CpuStorage {
            data: Arc::clone(&self.data),
            shape: new_shape.clone(),
            dtype: self.dtype.clone(),
            provenance: self.provenance.clone(),
            quant_scales: self.quant_scales.clone(),
            raw_bytes: self.raw_bytes.as_ref().map(Arc::clone),
        };
        Ok(Box::new(relabeled))
    }
}

// ---------- helpers ----------

/// Softplus, `log1p(exp(x))`, stable for large `|x|`. Used to turn the fused
/// (alpha + dt_bias) logit into a decay rate.
fn kda_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// SiLU, `x * sigmoid(x)`.
fn kda_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// L2-normalise a head vector. Returns the input unchanged when the norm
/// underflows to zero, so a dead head cannot produce NaN.
fn kda_l2_norm(v: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = v.iter().map(|x| x * x).sum();
    let denom = (ss + eps).sqrt();
    if denom <= 0.0 {
        return v.to_vec();
    }
    v.iter().map(|x| x / denom).collect()
}
fn a_storage(s: &dyn BackendStorage) -> Result<&CpuStorage> {
    s.as_any()
        .downcast_ref::<CpuStorage>()
        .ok_or_else(|| Error::Backend("storage is not CpuStorage".into()))
}

/// Largest M for which the fused Q6_K kernel beats the dequant-then-BLAS path.
///
/// The fused kernel is a scalar dot per (row, column); above this M the generic
/// path's single dequantisation plus `matrixmultiply::sgemm` wins. Measured on
/// `LFM2.5-230M-Q4_K_M`: decode (M=1) 71.56 ms/token with the fused path vs
/// 739.78 without; prefill (M=29) regressed 1249 -> 1954 ms when the fused path
/// was unconditional. Raise this only with a measurement.
const Q6K_PACKED_MAX_M: usize = 4;

/// Weights per block for a K-quant scheme, or `None` when the CPU backend has
/// no row decoder for it.
///
/// One table, consulted by both the `embedding_packed` scheme gate and its
/// decode match, so a format cannot be admitted by one and forgotten by the
/// other. A new `KQuantScheme` without an entry here fails the embedding gate
/// loudly instead of silently gathering nothing.
fn kquant_block_width(scheme: grim_tensor::dtype::KQuantScheme) -> Option<usize> {
    use grim_tensor::dtype::KQuantScheme as K;
    match scheme {
        K::Q80 => Some(32),
        K::Q2_0 => Some(64),
        K::Q2K | K::Q3K | K::Q4K | K::Q5K | K::Q6K => Some(256),
        K::IQ1S | K::IQ1M | K::IQ2S | K::IQ2XS | K::IQ2XXS => Some(256),
        K::IQ3S | K::IQ3XXS | K::IQ4NL | K::IQ4XS => Some(256),
        K::GsqRco3p5 => Some(64),
    }
}

fn b_storage(s: &dyn BackendStorage) -> Result<&CpuStorage> {
    a_storage(s)
}

/// Refuse a mutating copy into a `CpuStorage` whose buffer is aliased.
///
/// `CpuStorage::data` is an `Arc<Vec<f32>>`, and `CpuStorage` is `Clone`, so
/// `from_arc` / `data_arc` can hand out two storages backed by the same
/// allocation. The mutating copies write through the `Arc`'s pointer, which is
/// only sound while this is the sole owner: with a second owner the write is a
/// data race, and even single-threaded it silently breaks copy-on-write — the
/// other holder observes a mutation it never asked for.
///
/// The ops traits hand us `&dyn BackendStorage`, so uniqueness cannot be
/// expressed in the type; it is checked here instead. The loud refusal is the
/// contract: callers that need aliasing must copy first.
fn require_unique_dst(dst: &CpuStorage, op: &str) -> Result<()> {
    let holders = Arc::strong_count(&dst.data);
    if holders != 1 {
        return Err(Error::Backend(format!(
            "{op}: dst buffer is shared by {holders} owners; refusing to mutate through a \
             shared Arc (clone the storage first)"
        )));
    }
    Ok(())
}

/// `copy_bytes_into` writes the `raw_bytes` buffer, not the f32 one, so the
/// uniqueness check applies to that `Arc` instead.
fn require_unique_raw_dst(dst: &CpuStorage, op: &str) -> Result<()> {
    let Some(raw) = dst.raw_bytes.as_ref() else {
        return Ok(());
    };
    let holders = Arc::strong_count(raw);
    if holders != 1 {
        return Err(Error::Backend(format!(
            "{op}: dst raw buffer is shared by {holders} owners; refusing to mutate through a \
             shared Arc (clone the storage first)"
        )));
    }
    Ok(())
}

fn ensure_cpu_native(dtype: &DType) -> Result<()> {
    match dtype.storage {
        Storage::Native => Ok(()),
        _ => Err(Error::Unimplemented(
            "CPU backend v1 is F32/Native only".into(),
        )),
    }
}

// ---------- GEMM dispatch (§4.1 OxiBLAS) ----------

/// Row-major `(M,K) @ (K,N) → (M,N)`. Selection: GEMV fast path, `oxiblas` SIMD, scalar fallback.
pub(crate) fn gemm_dispatch(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    // Fast path: M=1 (single-token decode), dot-product per column.
    if m == 1 {
        gemv_row(a, b, out, n, k);
        return;
    }

    // SIMD path: matrixmultiply::sgemm.
    #[cfg(feature = "oxiblas")]
    {
        oxiblas_sgemm(a, b, out, m, n, k);
    }

    // Scalar fallback (compiled when `oxiblas` is disabled).
    #[cfg(not(feature = "oxiblas"))]
    gemm_scalar(a, b, out, m, n, k);
}

/// SPEED-ROC-16: `(M,K) @ (N,K)^T → (M,N)`. out[i,j] = sum_k A[i,k] * B[j,k].
///
/// This is the scalar floor of [`gemm_b_transposed_dispatch_tiered`], used when the
/// `oxiblas` feature is off; with the feature on the SIMD kernel serves every
/// M > 1, so this is only reachable in scalar-fallback builds.
#[cfg_attr(feature = "oxiblas", allow(dead_code))]
pub(crate) fn gemm_b_transposed(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    for o in out[..m * n].iter_mut() {
        *o = 0.0;
    }
    for i in 0..m {
        for j in 0..n {
            let a_row = &a[i * k..(i + 1) * k];
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a_row[p] * b_row[p];
            }
            out[i * n + j] = acc;
        }
    }
}

/// GEMV fast path for M=1: `y = A[0] · B`. Walks K rows of B sequentially.
fn gemv_row(a: &[f32], b: &[f32], out: &mut [f32], n: usize, k: usize) {
    // Zero out pre-allocated buffer.
    for o in out[..n].iter_mut() {
        *o = 0.0;
    }
    // Accumulate: for each k, scatter a[k] * B[k,*] into out.
    for p in 0..k {
        let ap = a[p];
        let b_row = &b[p * n..(p + 1) * n];
        for (oj, &bv) in out[..n].iter_mut().zip(b_row.iter()) {
            *oj += ap * bv;
        }
    }
}

/// `matrixmultiply::sgemm` — pure-Rust SIMD BLAS, no C/Fortran toolchain. Unsafe.
#[cfg(feature = "oxiblas")]
fn oxiblas_sgemm(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    // SAFETY: Rust-slice pointers (lifetime/alignment), sizes validated by caller,
    // alpha=1.0 beta=0.0 overwriting a fresh Vec<f32>.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0_f32, // alpha
            a.as_ptr(),
            k as isize,
            1, // rsa, csa
            b.as_ptr(),
            n as isize,
            1,       // rsb, csb
            0.0_f32, // beta (overwrite out)
            out.as_mut_ptr(),
            n as isize,
            1, // rsc, csc
        );
    }
}

/// `C[m, n] = A[m, k] · B[n, k]ᵀ` through `matrixmultiply::sgemm`.
///
/// `B` is the natural weight layout `[n, k]`, so it is passed as the *transpose*
/// of the library's `k × n` operand. `matrixmultiply` addresses an operand at
/// `row * r + col * c`, so for `Bᵀ[p][j]` to land on `b[j * k + p]` the strides
/// are `rsb = 1`, `csb = k` — no materialised transpose, no extra pass over the
/// weights.
#[cfg(feature = "oxiblas")]
fn sgemm_b_transposed_simd(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    // SAFETY: Rust-slice pointers (lifetime/alignment), sizes validated by the
    // caller, alpha=1.0 beta=0.0 overwriting a caller-provided buffer.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0_f32, // alpha
            a.as_ptr(),
            k as isize,
            1, // rsa, csa  (A is [m, k] row-major)
            b.as_ptr(),
            1,          // rsb = 1
            k as isize, // csb = k  (B is [n, k], addressed as Bᵀ)
            0.0_f32,    // beta (overwrite out)
            out.as_mut_ptr(),
            n as isize,
            1, // rsc, csc  (out is [m, n] row-major)
        );
    }
}

/// Dispatch for the natural-weight layout `C = A · Bᵀ` with `B` as `[n, k]`.
///
/// M=1 is a matrix-vector product: one dot per output column, which is both
/// cheaper than a GEMM call and avoids the library's packing overhead. Larger M
/// goes to the blocked SIMD kernel when the `oxiblas` feature is on, and to the
/// scalar triple loop otherwise. `CoreTensorOps::matmul` routes here — it used
/// to call the scalar loop unconditionally, so every prefill tile and every
/// multi-row decode step ignored the SIMD path entirely.
/// `gemm_b_transposed_dispatch_tiered` with the tier supplied by the caller's
/// [`crate::cache::DispatchCache`] instead of re-probed.
///
/// The tier only gates the *SIMD* path: `Scalar` and `Neon` on x86 both mean
/// "no AVX2/AVX512 kernel for this shape", and M=1 is a GEMV regardless.
pub(crate) fn gemm_b_transposed_dispatch_tiered(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    tier: crate::cache::CpuKernelTier,
) {
    if m == 1 {
        gemv_b_transposed(a, b, out, n, k);
        return;
    }
    #[cfg(feature = "oxiblas")]
    {
        let _ = tier;
        sgemm_b_transposed_simd(a, b, out, m, n, k);
    }
    #[cfg(not(feature = "oxiblas"))]
    {
        let _ = tier;
        gemm_b_transposed(a, b, out, m, n, k);
    }
}

/// `y[j] = A[0] · B[j]` for `B` stored `[n, k]`. One dot per output column.
fn gemv_b_transposed(a: &[f32], b: &[f32], out: &mut [f32], n: usize, k: usize) {
    for o in out[..n].iter_mut() {
        *o = 0.0;
    }
    for j in 0..n {
        let row = &b[j * k..(j + 1) * k];
        let mut acc = 0.0f32;
        for p in 0..k {
            acc += a[p] * row[p];
        }
        out[j] = acc;
    }
}

/// Scalar triple-loop GEMM with cache-friendly loop order and blocking.
/// The original O(m·n·k) triple loop accessed `b` with stride-`n`, causing cache-line misses for every inner.
#[allow(dead_code)]
fn gemm_scalar(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    // Zero the output buffer first.
    for o in out[..m * n].iter_mut() {
        *o = 0.0;
    }

    // Cache-friendly loop order: i (row block), p (inner dim), j (col block).
    // The `j` loop over contiguous output entries hits `b[p*n + j]` sequentially.
    const BLOCK: usize = 64;
    for i in 0..m {
        for p in 0..k {
            let ap = a[i * k + p];
            if ap == 0.0 {
                continue;
            }
            let b_row = &b[p * n..];
            let out_row = &mut out[i * n..(i + 1) * n];
            let mut jj = 0;
            while jj < n {
                let end = (jj + BLOCK).min(n);
                for j in jj..end {
                    out_row[j] += ap * b_row[j];
                }
                jj = end;
            }
        }
    }
}

fn broadcast_index(linear: usize, src_dims: &[usize], out_dims: &[usize]) -> usize {
    // out is row-major; src may have lower rank (left-pad 1s) and broadcasting dims.
    let rank = out_dims.len();
    let mut src = vec![1usize; rank];
    let src_rank = src_dims.len();
    for i in 0..src_rank {
        src[rank - src_rank + i] = src_dims[i];
    }
    let mut idx = vec![0usize; rank];
    let mut rem = linear;
    for d in (0..rank).rev() {
        let sz = out_dims[d];
        idx[d] = rem % sz;
        rem /= sz;
    }
    let mut src_linear = 0usize;
    let mut stride = 1usize;
    for d in (0..rank).rev() {
        let dim = src[d];
        let i = if dim == 1 { 0 } else { idx[d] };
        src_linear += i * stride;
        stride *= dim;
    }
    src_linear
}

/// Build a host tensor owned by `CpuDevice`.
pub fn cpu_tensor(data: Vec<f32>, shape: Shape) -> grim_tensor::Tensor {
    // Debug-mode panic catches fake-embedding bug (WI-F4-close). Release skips check.
    assert!(
        data.len() == shape.elem_count(),
        "cpu_tensor: data.len() ({}) must equal shape.elem_count() ({:?} -> {} elements)",
        data.len(),
        shape.dims(),
        shape.elem_count()
    );
    grim_tensor::Tensor::new(
        Arc::new(CpuStorage::new(data, shape.clone(), DType::F32)),
        shape,
        DType::F32,
        QuantProvenance::default(),
        Device::Cpu,
    )
}

/// Add two tensors element-wise (broadcasting allowed across rank differences).
pub fn add_tensors(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let target_shape = a.shape().broadcast_shape(b.shape())?;
    let dev = CpuDevice::new();
    let (s, h) = grim_tensor::CoreTensorOps::add(
        &dev,
        a.storage().as_ref(),
        b.storage().as_ref(),
        &target_shape,
    )?;
    h.synchronize()?;
    Ok(Tensor::new(
        Arc::from(s),
        target_shape,
        DType::F32,
        a.provenance().clone(),
        a.device().clone(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::dtype::{
        AwqStorageConfig, BlockDtype, FloatPackScheme, GpuIntConfig, GroupQuantScheme,
        KQuantScheme, OstQuantConfig, Storage, W4A16Config,
    };

    // Helper: run gemm_scalar and return result.
    fn scalar(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        gemm_scalar(a, b, &mut out, m, n, k);
        out
    }

    // Helper: run gemv_row and return result.
    fn gemv(a: &[f32], b: &[f32], n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        gemv_row(a, b, &mut out, n, k);
        out
    }

    fn approx_eq(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
    }

    // ── Gate: `quantized_matmul` refuses storages it cannot decode ────────────
    //
    // The dispatch used to key on `QuantFormat` alone and funnel every unlisted
    // `Storage` through a catch-all `_ =>` arm. A caller passing AWQ / GPTQ /
    // WNA16 / CompressedTensors bytes with any format therefore got the bytes
    // reinterpreted under a scheme they were never packed with — wrong numbers,
    // no error. Totality is the contract: every `Storage` variant is named, and
    // one without a host decode fails loudly and names itself.
    //
    // This walks the enum rather than a hand-written list, so adding a `Storage`
    // variant without deciding its CPU fate fails here instead of at inference.

    /// Storages that legitimately reach the format-keyed decoder.
    const DECODABLE_STORAGES: [fn() -> Storage; 8] = [
        || Storage::KQuant(KQuantScheme::Q80),
        || Storage::FloatPack(FloatPackScheme::Fp8),
        || Storage::Block(BlockDtype::Fp8),
        || Storage::W4A16(W4A16Config { group_size: 128 }),
        || Storage::W4A4OstQuant(OstQuantConfig { group_size: 128 }),
        // Row-granular table.
        || {
            Storage::Awq(AwqStorageConfig {
                bits: 4,
                group_size: 128,
            })
        },
        || {
            Storage::GroupInt(GpuIntConfig {
                bits: 4,
                group_size: 128,
                scheme: GroupQuantScheme::Symmetric,
                desc_act: false,
            })
        },
        || Storage::FloatPack(FloatPackScheme::Fp4),
    ];

    /// Storages with no CPU decode, each paired with the token the error must
    /// contain: the `Debug` variant name, or the GGUF name for `Unsupported`.
    fn undecodable_storages() -> Vec<(Storage, &'static str)> {
        vec![
            (Storage::Native, "Native"),
            (Storage::W8A8Mxfp8, "W8A8Mxfp8"),
            (
                Storage::CompressedTensorsW8A8Int8,
                "CompressedTensorsW8A8Int8",
            ),
            (
                Storage::CompressedTensorsW8A8Fp8,
                "CompressedTensorsW8A8Fp8",
            ),
            (Storage::WNA16, "WNA16"),
            (Storage::EmbeddingWNA16Int, "EmbeddingWNA16Int"),
            (
                Storage::Unsupported(grim_tensor::dtype::UnsupportedFormat {
                    name: "PQ2_0",
                    block_size: Some(128),
                    bytes_per_block: Some(34),
                    reason: "no backend".into(),
                }),
                "PQ2_0",
            ),
        ]
    }

    fn packed_storage(storage: Storage, bytes: Vec<u8>) -> CpuStorage {
        let shape = Shape::new(vec![bytes.len()]);
        CpuStorage::from_raw_bytes(
            bytes,
            shape,
            DType {
                arith: grim_tensor::dtype::ArithType::F32,
                storage,
            },
        )
    }

    #[test]
    fn quantized_matmul_names_every_undecodable_storage() {
        let dev = CpuDevice::new();
        let a_shape = Shape::new(vec![1, 256]);
        let a = dev
            .from_cpu(&vec![0.0f32; 256], &a_shape, DType::F32)
            .expect("from_cpu");
        let out_shape = Shape::new(vec![1, 4]);

        for (storage, token) in undecodable_storages() {
            let label = format!("{storage:?}");
            // A non-empty payload: an empty one could pass by accident on a
            // length check rather than by refusing the scheme.
            let b = packed_storage(storage.clone(), vec![0u8; 576]);
            let err = dev
                .quantized_matmul(
                    a.as_ref(),
                    &b,
                    &[],
                    grim_tensor::QuantFormat::Q8_0,
                    &out_shape,
                )
                .err()
                .unwrap_or_else(|| panic!("{label} decoded instead of refusing"));
            let msg = err.to_string();
            assert!(
                msg.contains(token),
                "{label}: error does not name the storage (expected {token:?}): {msg}"
            );
        }
    }

    #[test]
    fn every_storage_variant_is_classified() {
        // Guards the two lists above against a new `Storage` variant being
        // added without a decision. Exhaustive match, so a new variant breaks
        // the build here rather than silently defaulting to "decodable".
        fn classify(s: &Storage) -> &'static str {
            match s {
                // Block table: fixed-geometry super-blocks keyed by format.
                Storage::KQuant(_) | Storage::Block(_) | Storage::W4A4OstQuant(_) => "decodable",
                // Row-granular table: AWQ and GPTQ are `[in_features,
                // out_features]` with length-prefixed segments (rank-1
                // accumulate); Marlin W4A16 and MXFP4 are `[n, k]` row-major
                // (dot). FloatPack is listed by its one served scheme because
                // the others still refuse.
                Storage::Awq(_) | Storage::GroupInt(_) | Storage::W4A16(_) => "decodable",
                // FloatPack is served twice: Fp4 by the row-granular arm above,
                // and the rest by the format-keyed group.
                Storage::FloatPack(_) => "decodable",
                Storage::ResidualPacked(_) => "residual",
                Storage::Native
                | Storage::W8A8Mxfp8
                | Storage::CompressedTensorsW8A8Int8
                | Storage::CompressedTensorsW8A8Fp8
                | Storage::WNA16
                | Storage::EmbeddingWNA16Int
                | Storage::Unsupported(_) => "refused",
            }
        }

        for make in DECODABLE_STORAGES {
            assert_eq!(classify(&make()), "decodable");
        }
        for (storage, _) in undecodable_storages() {
            assert_eq!(classify(&storage), "refused", "{storage:?}");
        }
    }

    // ── Gate: unrecognised KV quant widths are refused, not guessed ───────────
    //
    // `dequant_packed_kv` used to treat every `quant_bits` other than 3 and 8
    // as 4-bit, so a width the caller meant as something else decoded to
    // nibbles and produced a plausible-looking but wrong cache.

    fn packed_kv(row_bytes: usize, rows: usize) -> (CpuStorage, CpuStorage) {
        let packed = CpuStorage::from_raw_bytes(
            vec![0x7Bu8; row_bytes * rows],
            Shape::new(vec![row_bytes * rows]),
            DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: Storage::Native,
            },
        );
        let scales = CpuStorage::new(vec![1.0f32; rows], Shape::new(vec![rows]), DType::F32);
        (packed, scales)
    }

    #[test]
    fn kv_dequant_refuses_unknown_quant_bits() {
        for bits in [0u32, 1, 2, 5, 6, 7, 9, 16, 32] {
            let (packed, scales) = packed_kv(64, 2);
            let err = dequant_packed_kv(&packed, &scales, 1, 2, 64, bits)
                .err()
                .unwrap_or_else(|| panic!("quant_bits {bits} decoded instead of refusing"));
            let msg = err.to_string();
            assert!(
                msg.contains(&bits.to_string()),
                "quant_bits {bits}: error does not name the width: {msg}"
            );
        }
    }

    #[test]
    fn kv_dequant_accepts_the_three_supported_widths() {
        const HEAD_DIM: usize = 64;
        const ROWS: usize = 2;
        // Q4KHalf is self-contained per row; 4-bit and 8-bit are nibble/byte packed.
        let row_bytes = [3u32, 4, 8].map(|bits| match bits {
            3 => grim_quant::q4khalf_row_bytes(HEAD_DIM),
            4 => HEAD_DIM / 2,
            _ => HEAD_DIM,
        });
        for (bits, rb) in [3u32, 4, 8].into_iter().zip(row_bytes) {
            let (packed, scales) = packed_kv(rb, ROWS);
            let out = dequant_packed_kv(&packed, &scales, 1, ROWS, HEAD_DIM, bits)
                .unwrap_or_else(|e| panic!("quant_bits {bits} refused: {e}"));
            assert_eq!(
                out.len(),
                ROWS * HEAD_DIM,
                "quant_bits {bits}: wrong length"
            );
        }
    }

    // ── Gate: `silu_mul_quantize` refuses formats it cannot emit ─────────────
    //
    // The `format` argument used to be discarded, so a request for any block
    // format silently received per-tensor int8 and the caller decoded it under
    // the scheme it asked for.

    #[test]
    fn silu_mul_quantize_refuses_formats_it_cannot_emit() {
        use grim_tensor::dtype::QuantFormat;
        let dev = CpuDevice::new();
        let shape = Shape::new(vec![1, 8]);
        let storage = |dev: &CpuDevice| {
            dev.from_cpu(&vec![0.5f32; 8], &shape, DType::F32)
                .expect("from_cpu")
        };
        let gate = storage(&dev);
        let up = storage(&dev);

        for fmt in [
            QuantFormat::Q4K,
            QuantFormat::Q5K,
            QuantFormat::Q6K,
            QuantFormat::Q8_0,
            QuantFormat::Iq4Nl,
            QuantFormat::Fp8,
            QuantFormat::Fp4,
        ] {
            let res = dev.silu_mul_quantize(gate.as_ref(), up.as_ref(), fmt, &shape);
            if fmt == QuantFormat::Q8_0 {
                let (bytes, scales, _h) = res.unwrap_or_else(|e| panic!("Q8_0 refused: {e}"));
                assert_eq!(bytes.shape().elem_count(), 8);
                assert_eq!(scales.to_cpu_vec_f32().expect("scales").len(), 1);
            } else {
                let err = res
                    .err()
                    .unwrap_or_else(|| panic!("{fmt:?} produced bytes instead of refusing"));
                assert!(
                    err.to_string().contains(&format!("{fmt:?}")),
                    "{fmt:?}: error does not name the format: {err}"
                );
            }
        }
    }

    // ── Gate: mutating copies refuse an aliased destination ──────────────────
    //
    // `CpuStorage` is `Clone` over `Arc<Vec<f32>>`, and `from_arc`/`data_arc`
    // hand out aliases on purpose. Writing through one alias used to be visible
    // through the other: a copy-on-write violation single-threaded and a data
    // race once the copies are threaded. The refusal is the contract.

    #[test]
    fn copy_slice_range_refuses_an_aliased_destination() {
        let dev = CpuDevice::new();
        let shape = Shape::new(vec![4]);
        let dst = CpuStorage::new(vec![0.0f32; 4], shape.clone(), DType::F32);
        let alias = CpuStorage::from_arc(dst.data_arc(), shape.clone(), DType::F32);
        let src = dev
            .from_cpu(&[1.0f32, 2.0, 3.0, 4.0], &shape, DType::F32)
            .expect("from_cpu");

        let err = dev
            .copy_slice_range(&alias as &dyn BackendStorage, 0, src.as_ref(), 0, 4)
            .expect_err("aliased dst must be refused");
        assert!(
            err.to_string().contains("shared"),
            "error does not explain the aliasing: {err}"
        );
        // The original is untouched: the refusal happened before any write.
        assert_eq!(dst.data(), &[0.0f32; 4]);
    }

    #[test]
    fn copy_slice_range_writes_a_unique_destination() {
        let dev = CpuDevice::new();
        let shape = Shape::new(vec![4]);
        let dst = dev.alloc_storage(&shape, DType::F32).expect("alloc");
        let src = dev
            .from_cpu(&[1.0f32, 2.0, 3.0, 4.0], &shape, DType::F32)
            .expect("from_cpu");
        dev.copy_slice_range(dst.as_ref(), 0, src.as_ref(), 0, 4)
            .expect("unique dst must be writable");
        assert_eq!(
            dst.to_cpu_vec_f32().expect("read"),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn copy_bytes_into_refuses_an_aliased_destination() {
        let dev = CpuDevice::new();
        let shape = Shape::new(vec![4]);
        let dst = CpuStorage::from_raw_bytes(
            vec![0u8; 4],
            shape.clone(),
            DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: Storage::Native,
            },
        );
        let alias = CpuStorage::from_raw_bytes(
            Vec::new(),
            shape.clone(),
            DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: Storage::Native,
            },
        );
        // Re-point the alias at the same raw buffer the dst owns.
        let alias = CpuStorage {
            raw_bytes: dst.raw_bytes.clone(),
            ..alias
        };
        let src = CpuStorage::from_raw_bytes(
            vec![9u8; 4],
            shape,
            DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: Storage::Native,
            },
        );

        let err = dev
            .copy_bytes_into(&alias, 0, &src, 0, 4)
            .expect_err("aliased raw dst must be refused");
        assert!(
            err.to_string().contains("shared"),
            "error does not explain the aliasing: {err}"
        );
    }

    // ── Gate: `write_rows` lands rows in place, with copy-on-write ───────────
    //
    // Speculative decoding composes sub-blocks this way
    // (`grim-engine/src/engine/speculative.rs:250`). The op used to be refused
    // outright because CPU storage is `Arc`-shared; `&mut dyn` plus
    // `Arc::make_mut` makes it both safe and correct.

    fn write_rows_dst(dev: &CpuDevice, n: usize) -> Box<dyn BackendStorage> {
        dev.alloc_storage(&Shape::new(vec![n]), DType::F32)
            .expect("alloc")
    }

    /// `write_rows` needs `&mut dyn`, and `expect_err` needs `Debug` on the Ok
    /// type, which `Box<dyn ComputeHandle>` is not — so failures are matched.
    fn write_rows_err(
        dev: &CpuDevice,
        dst: &mut Box<dyn BackendStorage>,
        start_row: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> String {
        match dev.write_rows(dst.as_mut(), start_row, src, rows, cols) {
            Ok(_) => panic!("write_rows succeeded where it was expected to fail"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn write_rows_places_each_row_at_its_offset() {
        let dev = CpuDevice::new();
        let mut dst = write_rows_dst(&dev, 12);
        let src = dev
            .from_cpu(
                &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
                &Shape::new(vec![6]),
                DType::F32,
            )
            .expect("from_cpu");

        dev.write_rows(dst.as_mut(), 1, src.as_ref(), 2, 3)
            .expect("write_rows failed");

        assert_eq!(
            dst.to_cpu_vec_f32().expect("read"),
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn write_rows_rejects_an_undersized_source_or_destination() {
        let dev = CpuDevice::new();
        let src = dev
            .from_cpu(&[1.0f32, 2.0], &Shape::new(vec![2]), DType::F32)
            .expect("from_cpu");

        let mut small = write_rows_dst(&dev, 4);
        let err = write_rows_err(&dev, &mut small, 1, src.as_ref(), 2, 3);
        assert!(err.contains("source"), "{err}");

        // A 3-element source so the bounds check is what fails, not the size check.
        let src3 = dev
            .from_cpu(&[1.0f32, 2.0, 3.0], &Shape::new(vec![3]), DType::F32)
            .expect("from_cpu");
        let mut big = write_rows_dst(&dev, 4);
        let err = write_rows_err(&dev, &mut big, 3, src3.as_ref(), 1, 3);
        assert!(err.contains("exceed"), "{err}");
    }

    #[test]
    fn write_rows_copies_on_write_when_the_destination_is_shared() {
        let dev = CpuDevice::new();
        let shape = Shape::new(vec![6]);
        let dst = CpuStorage::new(vec![0.0f32; 6], shape.clone(), DType::F32);
        // An alias over the same allocation: the write must not be visible here.
        let alias = CpuStorage::from_arc(dst.data_arc(), shape, DType::F32);
        let src = dev
            .from_cpu(&[9.0f32, 9.0, 9.0], &Shape::new(vec![3]), DType::F32)
            .expect("from_cpu");

        let mut boxed: Box<dyn BackendStorage> = Box::new(dst);
        dev.write_rows(boxed.as_mut(), 0, src.as_ref(), 1, 3)
            .expect("write_rows failed");

        assert_eq!(
            boxed.to_cpu_vec_f32().expect("read"),
            vec![9.0, 9.0, 9.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            alias.data(),
            &[0.0f32; 6],
            "copy-on-write failed: the alias observed the mutation"
        );
    }

    // ── Gate: ResidualPacked rows decode through the shared row decoder ───────

    #[test]
    fn to_cpu_vec_f32_decodes_residual_packed_rows() {
        const BPW: u8 = 4;
        const COLS: usize = 256;
        const ROWS: usize = 2;
        // 256 4-bit codes = 128 bytes, padded to the 256-byte row stride
        // `dequant_row` expects.
        let row_bytes = ((COLS * BPW as usize).div_ceil(8) + 255) & !255;
        let mut raw = vec![0u8; row_bytes * ROWS];
        for (i, b) in raw.iter_mut().enumerate() {
            // Distinct per row, otherwise both rows decode identically and the
            // row-stride assertion below cannot fail.
            let lo = ((i + (i / row_bytes) * 7) % 16) as u8;
            *b = lo | ((15 - lo) << 4);
        }
        // 2-D so the last dim is the row width; a flat [ROWS * COLS] shape
        // would be decoded as a single row and the stride assertion could not
        // fail.
        let storage = CpuStorage::from_raw_bytes(
            raw,
            Shape::new(vec![ROWS, COLS]),
            DType {
                arith: grim_tensor::dtype::ArithType::F32,
                storage: Storage::ResidualPacked(grim_tensor::dtype::ResidualPackedConfig {
                    bpw: BPW,
                }),
            },
        )
        .with_quant_scales(vec![1.0f32; ROWS]);

        let out = storage.to_cpu_vec_f32().expect("ResidualPacked decode");
        assert_eq!(out.len(), ROWS * COLS);

        // The second row must be an independent decode of its own bytes, not a
        // repeat of the first — a row-stride bug shows up exactly here.
        assert_ne!(
            &out[..COLS],
            &out[COLS..],
            "both rows decoded identically: the row stride is wrong"
        );
        // Every value must be inside the 4-bit code range scaled by 1.0.
        for v in &out {
            assert!((-1.0..=1.0).contains(v), "decoded {v} outside [-1, 1]");
        }
    }

    #[test]
    fn to_cpu_vec_f32_decodes_a_flat_residual_packed_table() {
        // A 1-D shape has no row structure, so the whole table is one row. The
        // decode must still produce exactly `n` values.
        const BPW: u8 = 4;
        const COLS: usize = 256;
        let row_bytes = ((COLS * BPW as usize).div_ceil(8) + 255) & !255;
        let storage = CpuStorage::from_raw_bytes(
            vec![0x5Au8; row_bytes],
            Shape::new(vec![COLS]),
            DType {
                arith: grim_tensor::dtype::ArithType::F32,
                storage: Storage::ResidualPacked(grim_tensor::dtype::ResidualPackedConfig {
                    bpw: BPW,
                }),
            },
        );
        let out = storage.to_cpu_vec_f32().expect("flat decode");
        assert_eq!(out.len(), COLS);
    }

    // ── Gate: `sample_on_device_with_penalty` applies the shared rule ────────
    //
    // The op used to inherit `Err(Unimplemented)`, which is the dangerous
    // direction: a caller that ignores the error silently samples WITHOUT the
    // penalty. These gates pin both halves — that the penalty is applied, and
    // that it is applied by the same function the sampler uses.

    fn logits_with_a_clear_winner() -> Vec<f32> {
        // Token 3 wins by a wide margin; token 1 is the runner-up.
        let mut v = vec![0.0f32; 8];
        v[3] = 10.0;
        v[1] = 1.0;
        v
    }

    #[test]
    fn sample_with_penalty_is_greedy_without_history() {
        let dev = CpuDevice::new();
        let storage = CpuStorage::new(
            logits_with_a_clear_winner(),
            Shape::new(vec![8]),
            DType::F32,
        );
        // temperature 0 => argmax, so the penalty is the only thing that can
        // change the answer.
        let picked = dev
            .sample_on_device_with_penalty(&storage, 0.0, 1.0, 0, 0, 1.0, &[])
            .expect("sample failed");
        assert_eq!(picked, 3, "no history must leave the argmax alone");
    }

    #[test]
    fn sample_with_penalty_can_overturn_the_argmax() {
        let dev = CpuDevice::new();
        let storage = CpuStorage::new(
            logits_with_a_clear_winner(),
            Shape::new(vec![8]),
            DType::F32,
        );
        // Penalising token 3 hard enough makes the runner-up win. If the
        // penalty were ignored this would still return 3.
        let picked = dev
            .sample_on_device_with_penalty(&storage, 0.0, 1.0, 0, 0, 1000.0, &[3])
            .expect("sample failed");
        assert_eq!(picked, 1, "the repeat penalty did not change the winner");
    }

    #[test]
    fn sample_with_penalty_uses_the_shared_rule() {
        // The CPU path must agree with `grim_tensor::apply_repeat_penalty`
        // followed by the plain sampler — not a second copy of the rule.
        let dev = CpuDevice::new();
        let logits = logits_with_a_clear_winner();
        let storage = CpuStorage::new(logits.clone(), Shape::new(vec![8]), DType::F32);
        let history = [3u32, 1, 3];
        for &(temp, top_p, top_k, seed, rp) in &[
            (0.0f32, 1.0f32, 0u32, 0u64, 4.0f32),
            (0.7, 0.9, 5, 42, 1.5),
            (1.0, 1.0, 0, 7, 2.0),
        ] {
            let via_penalty = dev
                .sample_on_device_with_penalty(&storage, temp, top_p, top_k, seed, rp, &history)
                .expect("penalty sample failed");
            let penalised = grim_tensor::apply_repeat_penalty(&logits, rp, &history);
            let expected = dev
                .sample_on_device(
                    &CpuStorage::new(penalised, Shape::new(vec![8]), DType::F32),
                    temp,
                    top_p,
                    top_k,
                    seed,
                )
                .expect("plain sample failed");
            assert_eq!(
                via_penalty, expected,
                "temp={temp} rp={rp}: penalty path diverged from the shared rule"
            );
        }
    }

    #[test]
    fn sample_with_penalty_refuses_empty_logits() {
        let dev = CpuDevice::new();
        let empty = CpuStorage::new(Vec::new(), Shape::new(vec![0]), DType::F32);
        let err = dev
            .sample_on_device_with_penalty(&empty, 1.0, 1.0, 0, 0, 1.0, &[])
            .expect_err("empty logits must be refused");
        assert!(err.to_string().contains("empty"), "{err}");
    }

    // ── Gate: `selective_scan` matches an independent recurrence ─────────────
    //
    // The oracle below is written from the mathematical definition, not from the
    // implementation, so a transcription slip in the kernel cannot pass by
    // agreeing with itself.

    /// Independent scalar oracle for the Mamba single-step scan.
    fn selective_scan_oracle(
        x: &[f32],
        a: &[f32],
        b: &[f32],
        c: &[f32],
        d: &[f32],
        state: &mut [f32],
        batch: usize,
        d_inner: usize,
        d_state: usize,
    ) -> Vec<f32> {
        let mut y = vec![0.0f32; batch * d_inner];
        for bi in 0..batch {
            for n in 0..d_inner {
                let base = (bi * d_inner + n) * d_state;
                let mut acc = 0.0f32;
                for s in 0..d_state {
                    let h = a[n * d_state + s] * state[base + s]
                        + d[n] * x[bi * d_inner + n] * b[n * d_state + s];
                    state[base + s] = h;
                    acc += c[n] * h;
                }
                y[bi * d_inner + n] = acc + d[n] * x[bi * d_inner + n];
            }
        }
        y
    }

    #[test]
    fn selective_scan_matches_the_independent_recurrence() {
        const BATCH: usize = 2;
        const D_INNER: usize = 3;
        const D_STATE: usize = 4;
        let n = BATCH * D_INNER;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3).sin()).collect();
        let a: Vec<f32> = (0..n * D_STATE).map(|i| 0.5 + (i as f32 * 0.01)).collect();
        let b: Vec<f32> = (0..n * D_STATE).map(|i| (i as f32 * 0.07).cos()).collect();
        let c: Vec<f32> = (0..D_INNER).map(|i| 0.5 + i as f32 * 0.1).collect();
        let d: Vec<f32> = (0..D_INNER).map(|i| 0.25 + i as f32 * 0.05).collect();
        let init: Vec<f32> = (0..n * D_STATE).map(|i| (i as f32 * 0.02).sin()).collect();

        let dev = CpuDevice::new();
        let mk = |v: &[f32], len: usize| {
            dev.from_cpu(v, &Shape::new(vec![len]), DType::F32)
                .expect("from_cpu")
        };
        let state = mk(&init, n * D_STATE);
        let out_shape = Shape::new(vec![BATCH, D_INNER]);

        let (out, _h) = dev
            .selective_scan(
                mk(&x, n).as_ref(),
                mk(&a, n * D_STATE).as_ref(),
                mk(&b, n * D_STATE).as_ref(),
                mk(&c, D_INNER).as_ref(),
                mk(&d, D_INNER).as_ref(),
                state.as_ref(),
                BATCH,
                D_STATE,
                D_INNER,
                1,
                &out_shape,
            )
            .expect("selective_scan failed");

        let mut expected_state = init.clone();
        let expected = selective_scan_oracle(
            &x,
            &a,
            &b,
            &c,
            &d,
            &mut expected_state,
            BATCH,
            D_INNER,
            D_STATE,
        );
        let actual = out.to_cpu_vec_f32().expect("read");
        assert_eq!(actual.len(), expected.len());
        for (i, (g, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() < 1e-5, "y[{i}]: got {g}, expected {e}");
        }

        // The state must have been advanced to the same values, not left alone.
        let after = state.to_cpu_vec_f32().expect("state read");
        for (i, (g, e)) in after.iter().zip(expected_state.iter()).enumerate() {
            assert!((g - e).abs() < 1e-5, "state[{i}]: got {g}, expected {e}");
        }
    }

    #[test]
    fn selective_scan_refuses_an_undersized_state() {
        const BATCH: usize = 1;
        const D_INNER: usize = 4;
        const D_STATE: usize = 8;
        let dev = CpuDevice::new();
        let mk = |v: Vec<f32>, len: usize| {
            dev.from_cpu(&v, &Shape::new(vec![len]), DType::F32)
                .expect("from_cpu")
        };
        // One element short: the old code would have written past the end.
        let short = D_INNER * D_STATE - 1;
        let state = mk(vec![0.0f32; short], short);
        let err = match dev.selective_scan(
            mk(vec![0.1; D_INNER], D_INNER).as_ref(),
            mk(vec![0.5; D_INNER * D_STATE], D_INNER * D_STATE).as_ref(),
            mk(vec![0.1; D_INNER * D_STATE], D_INNER * D_STATE).as_ref(),
            mk(vec![0.1; D_INNER], D_INNER).as_ref(),
            mk(vec![0.1; D_INNER], D_INNER).as_ref(),
            state.as_ref(),
            BATCH,
            D_STATE,
            D_INNER,
            1,
            &Shape::new(vec![BATCH, D_INNER]),
        ) {
            Ok(_) => panic!("undersized state was accepted"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("state"), "{err}");
    }

    // ── Gate: paged-quant attention equals a dense dequant reference ─────────
    //
    // Fixture contract, learned the hard way (the first attempt at this gate
    // failed three times on shape, not on math):
    //   * `out_shape` is 3-D `[1, num_heads, head_dim]`, matching the production
    //     caller (`grim-models/transformer/src/shared_attention.rs:1143`). The
    //     impl reads `head_dim` from the LAST dim and `num_heads` from dim 1, so
    //     a 2-D `[heads, head_dim]` shape makes `num_heads` the head_dim and a
    //     flat shape makes it 0 — both wrong, neither an error.
    //   * the block table holds one `(block_id, page_size)` pair per LOGICAL
    //     position (length `kv_seq_len * 2`), not per page, and each word is an
    //     f32 whose *bit pattern* carries the integer (`f32::from_bits`).
    //   * `n_values = kv_seq_len * num_kv_heads * head_dim` is the dequant
    //     length for the whole page buffer.
    //
    // The oracle dequantises the same pages and uses a plain two-pass softmax,
    // so a slip in the streaming form cannot agree with itself.

    #[test]
    fn qkv_attention_paged_quant_matches_a_dense_reference() {
        use grim_tensor::PagedKvQuantFormat;
        use grim_tensor::dtype::ArithType;
        const HEADS: usize = 2;
        const KV_HEADS: usize = 1;
        const HEAD_DIM: usize = 8;
        const PAGE: usize = 4;
        const KV_SEQ: usize = 8;
        const KV_DIM: usize = KV_HEADS * HEAD_DIM;
        const N_VALUES: usize = KV_SEQ * KV_DIM;

        let dev = CpuDevice::new();
        let q: Vec<f32> = (0..HEADS * HEAD_DIM)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let k_codes: Vec<u8> = (0..N_VALUES)
            .map(|i| ((i as i32 % 64) - 32) as i8 as u8)
            .collect();
        let v_codes: Vec<u8> = (0..N_VALUES)
            .map(|i| ((i as i32 % 32) - 16) as i8 as u8)
            .collect();
        let (k_scale, v_scale) = (0.05f32, 0.07f32);

        let mk_u8 = |v: &[u8], n: usize| {
            CpuStorage::from_raw_bytes(
                v.to_vec(),
                Shape::new(vec![n]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
        };
        // One (block_id, page_size) pair per logical position, bit-pattern coded.
        let table: Vec<f32> = (0..KV_SEQ * 2)
            .map(|i| {
                let v = if i % 2 == 0 { (i / 2) / PAGE } else { PAGE };
                f32::from_bits(v as u32)
            })
            .collect();
        // 3-D [1, heads, head_dim]: dims[1] is num_heads, last is head_dim.
        let out_shape = Shape::new(vec![1, HEADS, HEAD_DIM]);

        let (out, _h) = dev
            .qkv_attention_paged_quant(
                dev.from_cpu(&q, &Shape::new(vec![HEADS * HEAD_DIM]), DType::F32)
                    .expect("q")
                    .as_ref(),
                dev.from_cpu(&table, &Shape::new(vec![table.len()]), DType::F32)
                    .expect("table")
                    .as_ref(),
                &mk_u8(&k_codes, N_VALUES),
                &mk_u8(&v_codes, N_VALUES),
                KV_HEADS,
                KV_SEQ.div_ceil(PAGE),
                PAGE,
                KV_SEQ,
                0,
                &out_shape,
                PagedKvQuantFormat::Int8,
                k_scale,
                v_scale,
            )
            .expect("qkv_attention_paged_quant");
        let got = out.to_cpu_vec_f32().expect("read");
        assert_eq!(got.len(), HEADS * HEAD_DIM);

        // Dense two-pass reference over the same dequantised pages.
        let kd: Vec<f32> = k_codes.iter().map(|&c| c as i8 as f32 * k_scale).collect();
        let vd: Vec<f32> = v_codes.iter().map(|&c| c as i8 as f32 * v_scale).collect();
        let inv_sqrt = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for h in 0..HEADS {
            let h_kv = h / (HEADS / KV_HEADS);
            let q_row = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let mut scores = Vec::with_capacity(KV_SEQ);
            for s in 0..KV_SEQ {
                let row = s * KV_DIM + h_kv * HEAD_DIM;
                let mut dot = 0.0f32;
                for d in 0..HEAD_DIM {
                    dot += q_row[d] * kd[row + d];
                }
                scores.push(dot * inv_sqrt);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f32;
                for s in 0..KV_SEQ {
                    let row = s * KV_DIM + h_kv * HEAD_DIM;
                    acc += (exps[s] / sum) * vd[row + d];
                }
                assert!(
                    (got[h * HEAD_DIM + d] - acc).abs() < 1e-4,
                    "h={h} d={d}: got {} want {acc}",
                    got[h * HEAD_DIM + d]
                );
            }
        }
    }

    // ── Gate: `selective_scan_headed` matches an independent recurrence ──────

    #[test]
    fn selective_scan_headed_matches_the_independent_recurrence() {
        const HEADS: usize = 2;
        const HEAD_DIM: usize = 3;
        const D_STATE: usize = 4;
        let d_inner = HEADS * HEAD_DIM;
        let x: Vec<f32> = (0..d_inner).map(|i| (i as f32 * 0.3).sin()).collect();
        let dt: Vec<f32> = (0..HEADS).map(|i| 0.4 + i as f32 * 0.1).collect();
        let a: Vec<f32> = (0..HEADS).map(|i| -0.5 - i as f32 * 0.2).collect();
        let b: Vec<f32> = (0..D_STATE).map(|i| (i as f32 * 0.2).cos()).collect();
        let c: Vec<f32> = (0..D_STATE).map(|i| (i as f32 * 0.1).sin()).collect();
        let d: Vec<f32> = (0..HEADS).map(|i| 0.3 + i as f32 * 0.1).collect();
        let init: Vec<f32> = (0..d_inner * D_STATE)
            .map(|i| (i as f32 * 0.05).cos())
            .collect();

        let dev = CpuDevice::new();
        let mk = |v: &[f32], n: usize| {
            dev.from_cpu(v, &Shape::new(vec![n]), DType::F32)
                .expect("from_cpu")
        };
        let state = mk(&init, d_inner * D_STATE);
        let (out, _h) = dev
            .selective_scan_headed(
                mk(&x, d_inner).as_ref(),
                mk(&dt, HEADS).as_ref(),
                mk(&a, HEADS).as_ref(),
                mk(&b, D_STATE).as_ref(),
                mk(&c, D_STATE).as_ref(),
                mk(&d, HEADS).as_ref(),
                state.as_ref(),
                HEADS,
                D_STATE,
                HEAD_DIM,
                &Shape::new(vec![d_inner]),
            )
            .expect("selective_scan_headed failed");

        // Independent oracle: scalar, written from the recurrence definition.
        let mut want_state = init.clone();
        let mut want = vec![0.0f32; d_inner];
        for n in 0..d_inner {
            let h = n / HEAD_DIM;
            let decay = (dt[h] * a[h]).exp();
            let mut y = 0.0f32;
            for s in 0..D_STATE {
                let idx = n * D_STATE + s;
                let h_new = decay * want_state[idx] + b[s] * x[n] * dt[h];
                want_state[idx] = h_new;
                y += c[s] * h_new;
            }
            want[n] = y + d[h] * x[n] * dt[h];
        }

        let got = out.to_cpu_vec_f32().expect("read");
        for i in 0..d_inner {
            assert!(
                (got[i] - want[i]).abs() < 1e-5,
                "y[{i}]: got {} want {}",
                got[i],
                want[i]
            );
        }
        let after = state.to_cpu_vec_f32().expect("state read");
        for i in 0..want_state.len() {
            assert!(
                (after[i] - want_state[i]).abs() < 1e-5,
                "state[{i}]: got {} want {}",
                after[i],
                want_state[i]
            );
        }
    }

    #[test]
    fn selective_scan_headed_refuses_an_undersized_state() {
        const HEADS: usize = 2;
        const HEAD_DIM: usize = 4;
        const D_STATE: usize = 8;
        let d_inner = HEADS * HEAD_DIM;
        let short = d_inner * D_STATE - 1;
        let dev = CpuDevice::new();
        let mk = |v: Vec<f32>, n: usize| {
            dev.from_cpu(&v, &Shape::new(vec![n]), DType::F32)
                .expect("from_cpu")
        };
        let res = dev.selective_scan_headed(
            mk(vec![0.1; d_inner], d_inner).as_ref(),
            mk(vec![0.1; HEADS], HEADS).as_ref(),
            mk(vec![0.1; HEADS], HEADS).as_ref(),
            mk(vec![0.1; D_STATE], D_STATE).as_ref(),
            mk(vec![0.1; D_STATE], D_STATE).as_ref(),
            mk(vec![0.1; HEADS], HEADS).as_ref(),
            mk(vec![0.0; short], short).as_ref(),
            HEADS,
            D_STATE,
            HEAD_DIM,
            &Shape::new(vec![d_inner]),
        );
        let err = match res {
            Ok(_) => panic!("undersized state was accepted"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("state"), "{err}");
    }

    // ── Gate: GroupInt splits its four length-prefixed segments ──────────────
    //
    // There is no GPTQ packer in `grim-quant`, so this gate cannot be a
    // round-trip. It pins what a wrong segment split cannot satisfy: the decode
    // succeeds with the right element count, and a truncated segment is refused
    // *naming which segment* — a split that read the wrong offsets would either
    // error differently or produce the wrong length.

    fn groupint_blob(segments: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for s in segments {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s);
        }
        out
    }

    #[test]
    fn to_cpu_vec_f32_decodes_a_groupint_blob() {
        const BITS: u8 = 4;
        const GROUP: usize = 128;
        const IN_FEATURES: usize = 128;
        const OUT_FEATURES: usize = 2;
        // 4-bit codes: 8 u32 words per output row.
        let words_per_row = IN_FEATURES / 8;
        let qweight: Vec<u8> = (0..OUT_FEATURES * words_per_row * 4)
            .map(|i| (i % 251) as u8)
            .collect();
        // One group per output row: 4-bit zeros packed 8 per word.
        let qzeros: Vec<u8> = (0..OUT_FEATURES * 4).map(|i| (i % 17) as u8).collect();
        // f32 scales, one per (row, group).
        let scales: Vec<u8> = (0..OUT_FEATURES)
            .flat_map(|r| (0.5f32 + r as f32 * 0.25).to_le_bytes())
            .collect();
        let g_idx: Vec<u8> = Vec::new();

        let blob = groupint_blob(&[&qweight, &qzeros, &scales, &g_idx]);
        let storage = CpuStorage::from_raw_bytes(
            blob,
            Shape::new(vec![OUT_FEATURES, IN_FEATURES]),
            DType {
                arith: grim_tensor::dtype::ArithType::F32,
                storage: Storage::GroupInt(grim_tensor::dtype::GpuIntConfig {
                    bits: BITS,
                    group_size: GROUP,
                    scheme: grim_tensor::dtype::GroupQuantScheme::Symmetric,
                    desc_act: false,
                }),
            },
        );

        let out = storage.to_cpu_vec_f32().expect("GroupInt decode");
        assert_eq!(
            out.len(),
            OUT_FEATURES * IN_FEATURES,
            "wrong element count: the segment split is off"
        );
        assert!(
            out.iter().all(|v| v.is_finite()),
            "non-finite values: the split produced garbage segments"
        );
    }

    #[test]
    fn to_cpu_vec_f32_names_the_truncated_groupint_segment() {
        let full = groupint_blob(&[&[1u8; 16], &[2u8; 16], &[3u8; 16], &[]]);
        for cut in [1usize, 3] {
            let truncated = &full[..full.len() - cut];
            let storage = CpuStorage::from_raw_bytes(
                truncated.to_vec(),
                Shape::new(vec![16]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: Storage::GroupInt(grim_tensor::dtype::GpuIntConfig {
                        bits: 4,
                        group_size: 128,
                        scheme: grim_tensor::dtype::GroupQuantScheme::Symmetric,
                        desc_act: false,
                    }),
                },
            );
            let err = match storage.to_cpu_vec_f32() {
                Ok(v) => panic!("truncated blob decoded to {} values", v.len()),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("GroupInt"),
                "cut={cut}: error does not name the storage: {err}"
            );
        }
    }

    // ── Gate: the four table formats take the packed kernel ──────────────────
    //
    // Same proof shape as the Q6_K gate: bit-identity with the packed kernel is
    // only achievable through the fast path, because the generic path dequantises
    // in a different order. A silent fall-through fails here.

    #[test]
    fn quantized_matmul_table_formats_take_the_packed_kernel() {
        use grim_tensor::dtype::KQuantScheme;
        const M: usize = 2;
        const K: usize = 256;
        const N: usize = 4;
        let dev = CpuDevice::new();
        let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).sin()).collect();
        let w: Vec<f32> = (0..N * K).map(|i| (i as f32 * 0.02).cos() * 0.1).collect();
        let a_s = dev
            .from_cpu(&a, &Shape::new(vec![M, K]), DType::F32)
            .expect("from_cpu a");
        let out_shape = Shape::new(vec![M, N]);

        let cases: [(
            grim_tensor::QuantFormat,
            KQuantScheme,
            fn(&[f32], &[u8], usize, usize, usize) -> Result<Vec<f32>>,
        ); 4] = [
            (
                grim_tensor::QuantFormat::Q6K,
                KQuantScheme::Q6K,
                grim_quant::gemm_q6k_packed,
            ),
            (
                grim_tensor::QuantFormat::Q5K,
                KQuantScheme::Q5K,
                grim_quant::gemm_q5k_packed,
            ),
            (
                grim_tensor::QuantFormat::Q2K,
                KQuantScheme::Q2K,
                grim_quant::gemm_q2k_packed,
            ),
            (
                grim_tensor::QuantFormat::Q3K,
                KQuantScheme::Q3K,
                grim_quant::gemm_q3k_packed,
            ),
        ];

        for (format, scheme, kernel) in cases {
            let mut packed = Vec::new();
            for col in 0..N {
                let enc = match format {
                    grim_tensor::QuantFormat::Q6K => {
                        grim_quant::quant_q6k(&w[col * K..(col + 1) * K])
                    }
                    grim_tensor::QuantFormat::Q5K => {
                        grim_quant::quant_q5k(&w[col * K..(col + 1) * K])
                    }
                    grim_tensor::QuantFormat::Q2K => {
                        grim_quant::quant_q2k(&w[col * K..(col + 1) * K])
                    }
                    grim_tensor::QuantFormat::Q3K => {
                        grim_quant::quant_q3k(&w[col * K..(col + 1) * K])
                    }
                    _ => unreachable!("case list is fixed"),
                }
                .expect("quantise row");
                packed.extend_from_slice(&enc);
            }
            let b_s = dev
                .from_cpu_bytes(
                    &packed,
                    &Shape::new(vec![packed.len()]),
                    DType {
                        arith: grim_tensor::dtype::ArithType::F32,
                        storage: Storage::KQuant(scheme),
                    },
                )
                .expect("from_cpu_bytes");
            let (out, _h) = dev
                .quantized_matmul(a_s.as_ref(), b_s.as_ref(), &[], format, &out_shape)
                .unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let got = out.to_cpu_vec_f32().expect("read");
            let want = kernel(&a, &packed, M, N, K).expect("packed kernel");
            assert_eq!(
                got, want,
                "{format:?} did not go through its packed kernel: the generic dequant path ran"
            );
        }
    }

    // ── Gate: AWQ goes through the row-granular kernel ───────────────────────
    //
    // AWQ is a three-segment whole-tensor layout, so it cannot ride the block
    // table. This proves the row-granular path is taken and agrees with the
    // whole-tensor reference decoder.

    #[test]
    fn quantized_matmul_awq_uses_the_row_granular_kernel() {
        const N: usize = 4;
        const K: usize = 256;
        const M: usize = 2;
        let dev = CpuDevice::new();
        let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).sin()).collect();
        // Codes 5, zeros 2, f16 scale 0.5 -> every weight is 1.5.
        let vpw = 8usize;
        let words_qw = K.div_ceil(vpw) * N;
        let groups = K.div_ceil(128);
        let words_qz = groups * N.div_ceil(vpw);
        let mut blob = Vec::new();
        for seg in [
            vec![0x55u8; words_qw * 4],
            vec![0x22u8; words_qz * 4],
            (0..groups * N)
                .flat_map(|_| 0x38_00u16.to_le_bytes())
                .collect::<Vec<u8>>(),
        ] {
            blob.extend_from_slice(&(seg.len() as u64).to_le_bytes());
            blob.extend_from_slice(&seg);
        }

        let a_s = dev
            .from_cpu(&a, &Shape::new(vec![M, K]), DType::F32)
            .expect("from_cpu a");
        let b_s = dev
            .from_cpu_bytes(
                &blob,
                &Shape::new(vec![blob.len()]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: Storage::Awq(grim_tensor::dtype::AwqStorageConfig {
                        bits: 4,
                        group_size: 128,
                    }),
                },
            )
            .expect("from_cpu_bytes");
        let (out, _h) = dev
            .quantized_matmul(
                a_s.as_ref(),
                b_s.as_ref(),
                &[],
                grim_tensor::QuantFormat::W4A16,
                &Shape::new(vec![M, N]),
            )
            .expect("quantized_matmul AWQ");
        let got = out.to_cpu_vec_f32().expect("read");

        // Oracle: every weight is 1.5, so C[r][c] = 1.5 * sum_k A[r][k].
        for r in 0..M {
            let sum: f32 = a[r * K..(r + 1) * K].iter().sum();
            for c in 0..N {
                let want = 1.5 * sum;
                assert!(
                    (got[r * N + c] - want).abs() < 1e-3,
                    "r={r} c={c}: got {} want {want}",
                    got[r * N + c]
                );
            }
        }
    }

    // ── Gate: the SIMD transposed-B GEMM agrees with the scalar oracle ───────
    //
    // `sgemm_b_transposed_simd` addresses `B` as `Bᵀ` through strides alone. The
    // strides are inverted relative to the obvious reading, and getting them
    // wrong produces plausible numbers rather than an error — this gate is what
    // pins them. Rectangular shapes with m > 1 and k != n are deliberate: a
    // square case cannot tell a transposed read from a straight one.

    #[test]
    fn gemm_b_transposed_dispatch_matches_the_scalar_oracle() {
        let cases: &[(usize, usize, usize)] = &[
            (1, 3, 5),
            (2, 3, 2),
            (4, 8, 16),
            (3, 16, 4),
            (8, 32, 7),
            (5, 6, 6),
        ];
        for &(m, n, k) in cases {
            let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.05).sin()).collect();
            let b: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.03).cos()).collect();

            let mut scalar = vec![0.0f32; m * n];
            gemm_b_transposed(&a, &b, &mut scalar, m, n, k);

            let mut dispatched = vec![0.0f32; m * n];
            let spec = crate::hardware_spec::CpuHardwareSpec::probe();
            let tier = crate::cache::CpuKernelTier::for_spec(&spec);
            gemm_b_transposed_dispatch_tiered(&a, &b, &mut dispatched, m, n, k, tier);

            for i in 0..m * n {
                assert!(
                    (scalar[i] - dispatched[i]).abs() < 1e-4,
                    "m={m} n={n} k={k} at {i}: dispatch {} != scalar {}",
                    dispatched[i],
                    scalar[i]
                );
            }
        }
    }

    #[test]
    fn matmul_uses_the_dispatch_and_stays_correct() {
        // The trait path, not the helper: this is what production callers hit.
        let dev = CpuDevice::new();
        for &(m, n, k) in &[(1usize, 4usize, 8usize), (3, 5, 16), (8, 8, 32)] {
            let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.02).sin()).collect();
            let b: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.04).cos()).collect();
            let a_s = dev
                .from_cpu(&a, &Shape::new(vec![m, k]), DType::F32)
                .expect("from_cpu a");
            let b_s = dev
                .from_cpu(&b, &Shape::new(vec![n, k]), DType::F32)
                .expect("from_cpu b");
            let (out, _h) = dev
                .matmul(a_s.as_ref(), b_s.as_ref(), &Shape::new(vec![m, n]))
                .expect("matmul");
            let got = out.to_cpu_vec_f32().expect("read");

            let mut want = vec![0.0f32; m * n];
            gemm_b_transposed(&a, &b, &mut want, m, n, k);
            for i in 0..m * n {
                assert!(
                    (got[i] - want[i]).abs() < 1e-4,
                    "m={m} n={n} k={k} at {i}: matmul {} != oracle {}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    // ── Gate: Q6_K goes through the packed kernel, not the generic path ──────
    //
    // Q6_K is 36.5% of `LFM2.5-230M-Q4_K_M` and carries the 67M-param
    // `token_embd.weight` / lm_head matmul. The generic path dequantises the
    // whole matrix to f32 and then runs a scalar GEMM; the fast path fuses the
    // dequant into the dot. Both are "correct" within tolerance, so the only
    // way to prove which one ran is bit-identity with the packed kernel — the
    // generic path accumulates in a different order and cannot match exactly.

    #[test]
    fn quantized_matmul_q6_k_takes_the_packed_kernel() {
        const M: usize = 2;
        const K: usize = 256;
        const N: usize = 4;
        let dev = CpuDevice::new();
        let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).sin()).collect();
        let w: Vec<f32> = (0..N * K).map(|i| (i as f32 * 0.02).cos() * 0.1).collect();

        let mut packed = Vec::new();
        for col in 0..N {
            packed.extend_from_slice(
                &grim_quant::quant_q6k(&w[col * K..(col + 1) * K]).expect("quant_q6k"),
            );
        }
        let a_s = dev
            .from_cpu(&a, &Shape::new(vec![M, K]), DType::F32)
            .expect("from_cpu a");
        let b_s = dev
            .from_cpu_bytes(
                &packed,
                &Shape::new(vec![packed.len()]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: Storage::KQuant(KQuantScheme::Q6K),
                },
            )
            .expect("from_cpu_bytes");

        let (out, _h) = dev
            .quantized_matmul(
                a_s.as_ref(),
                b_s.as_ref(),
                &[],
                grim_tensor::QuantFormat::Q6K,
                &Shape::new(vec![M, N]),
            )
            .expect("quantized_matmul");
        let got = out.to_cpu_vec_f32().expect("read");

        let want = grim_quant::gemm_q6k_packed(&a, &packed, M, N, K).expect("gemm_q6k_packed");
        assert_eq!(
            got, want,
            "Q6_K did not go through gemm_q6k_packed: the generic dequant path ran instead"
        );
    }

    // ── Gate: the online-softmax attention equals the shipped partial oracle ──
    //
    // `strict_kernels::strict_attention_partial_online` + `merge_all` is the
    // reference online-softmax recurrence already in this crate. The rewired
    // `qkv_attention` must reproduce it exactly (no ALiBi, no softcap, which are
    // the only two inputs the partial API lacks).

    #[test]
    fn qkv_attention_flat_arena_shape_matches_the_3d_contract() {
        // heads=4, kv_heads=2 so the packed arena's last dim (16) differs from
        // head_dim (8) - the GQA case the old validation rejected.
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 8;
        const SEQ: usize = 2;
        const KV_SEQ: usize = 6;
        let dev = CpuDevice::new();
        let q: Vec<f32> = (0..SEQ * HEADS * HEAD_DIM)
            .map(|i| (i as f32 * 0.031).sin())
            .collect();
        let k: Vec<f32> = (0..KV_SEQ * KV_HEADS * HEAD_DIM)
            .map(|i| (i as f32 * 0.017).cos())
            .collect();
        let v: Vec<f32> = (0..KV_SEQ * KV_HEADS * HEAD_DIM)
            .map(|i| (i as f32 * 0.013).sin())
            .collect();
        let q_st = dev
            .from_cpu(&q, &Shape::new(vec![SEQ, HEADS * HEAD_DIM]), DType::F32)
            .unwrap();
        let k_st = dev
            .from_cpu(&k, &Shape::new(vec![KV_SEQ, KV_HEADS * HEAD_DIM]), DType::F32)
            .unwrap();
        let v_st = dev
            .from_cpu(&v, &Shape::new(vec![KV_SEQ, KV_HEADS * HEAD_DIM]), DType::F32)
            .unwrap();

        let per_head = dev
            .qkv_attention(
                q_st.as_ref(), k_st.as_ref(), v_st.as_ref(), KV_HEADS, KV_SEQ, 0, None,
                &Shape::new(vec![SEQ, HEADS, HEAD_DIM]), None, None,
            )
            .expect("3-D out_shape")
            .0
            .to_cpu_vec_f32()
            .unwrap();
        let flat = dev
            .qkv_attention(
                q_st.as_ref(), k_st.as_ref(), v_st.as_ref(), KV_HEADS, KV_SEQ, 0, None,
                &Shape::new(vec![SEQ, HEADS * HEAD_DIM]), None, None,
            )
            .expect("flat arena out_shape")
            .0
            .to_cpu_vec_f32()
            .unwrap();
        assert_eq!(per_head.len(), flat.len());
        for (a, b) in per_head.iter().zip(&flat) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn qkv_attention_rejects_inconsistent_shapes() {
        let dev = CpuDevice::new();
        let q = dev
            .from_cpu(&[0f32; 16], &Shape::new(vec![2, 8]), DType::F32)
            .unwrap();
        let k = dev
            .from_cpu(&[0f32; 8], &Shape::new(vec![4, 2]), DType::F32)
            .unwrap();
        let v = dev
            .from_cpu(&[0f32; 8], &Shape::new(vec![4, 2]), DType::F32)
            .unwrap();
        // out_shape disagrees with q.
        assert!(dev
            .qkv_attention(q.as_ref(), k.as_ref(), v.as_ref(), 1, 4, 0, None, &Shape::new(vec![2, 4]), None, None)
            .is_err());
        // K rows shorter than kv_seq_len (the kernel would read past them).
        assert!(dev
            .qkv_attention(q.as_ref(), k.as_ref(), v.as_ref(), 1, 5, 0, None, &Shape::new(vec![2, 8]), None, None)
            .is_err());
        // Zero KV heads would divide by zero.
        assert!(dev
            .qkv_attention(q.as_ref(), k.as_ref(), v.as_ref(), 0, 4, 0, None, &Shape::new(vec![2, 8]), None, None)
            .is_err());
    }

    #[test]
    fn qkv_attention_online_matches_the_partial_oracle() {
        const HEADS: usize = 2;
        const KV_HEADS: usize = 1;
        const HEAD_DIM: usize = 8;
        const SEQ: usize = 3;
        const KV_SEQ: usize = 8;
        let dev = CpuDevice::new();
        let q: Vec<f32> = (0..SEQ * HEADS * HEAD_DIM)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let k: Vec<f32> = (0..KV_SEQ * KV_HEADS * HEAD_DIM)
            .map(|i| (i as f32 * 0.019).cos())
            .collect();
        let v: Vec<f32> = (0..KV_SEQ * KV_HEADS * HEAD_DIM)
            .map(|i| (i as f32 * 0.023).sin())
            .collect();
        let out_shape = Shape::new(vec![SEQ, HEADS, HEAD_DIM]);

        let (out, _h) = dev
            .qkv_attention(
                dev.from_cpu(&q, &Shape::new(vec![SEQ, HEADS * HEAD_DIM]), DType::F32)
                    .expect("q")
                    .as_ref(),
                dev.from_cpu(
                    &k,
                    &Shape::new(vec![KV_SEQ, KV_HEADS * HEAD_DIM]),
                    DType::F32,
                )
                .expect("k")
                .as_ref(),
                dev.from_cpu(
                    &v,
                    &Shape::new(vec![KV_SEQ, KV_HEADS * HEAD_DIM]),
                    DType::F32,
                )
                .expect("v")
                .as_ref(),
                KV_HEADS,
                KV_SEQ,
                0,
                None,
                &out_shape,
                None,
                None,
            )
            .expect("qkv_attention");
        let got = out.to_cpu_vec_f32().expect("read");

        // Oracle: one partial per (head, query), h-major then query. Indexing
        // the specific partial matters — merging all of them together would
        // average across heads and queries and compare nothing meaningful.
        let partials = crate::strict_kernels::strict_attention_partial_online(
            &q, &k, &v, SEQ, HEADS, KV_HEADS, HEAD_DIM, KV_SEQ, 0, 0, KV_SEQ,
        );
        assert_eq!(partials.len(), HEADS * SEQ);
        for h in 0..HEADS {
            for t in 0..SEQ {
                let want = partials[h * SEQ + t].finalize();
                let idx = (t * HEADS + h) * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    assert!(
                        (got[idx + d] - want[d]).abs() < 1e-5,
                        "h={h} t={t} d={d}: got {} expected {}",
                        got[idx + d],
                        want[d]
                    );
                }
            }
        }
    }

    // ── Gate: MLA absorbed decode matches an independent oracle ──────────────
    //
    // The oracle below is written from the MLA definition (softmax over
    // `q_abs·c_kv + q_rope·k_pe`, accumulator is the **latent** vector), not
    // from the implementation, so a transcription slip cannot agree with itself.

    /// Independent MLA decode oracle. Returns the normalized latent, or the
    /// `W_UV`-projected vector when `w_uv` is supplied.
    fn mla_decode_oracle(
        q_abs: &[f32],
        q_rope: &[f32],
        kv: &[f32],
        w_uv: Option<&[f32]>,
        num_heads: usize,
        rank: usize,
        rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_base: usize,
        w_stride: usize,
        inv_sqrt_d: f32,
    ) -> Vec<f32> {
        let total = rank + rope_dim;
        let mut out = vec![0.0f32; num_heads * v_head_dim];
        for h in 0..num_heads {
            let q_c = &q_abs[h * rank..(h + 1) * rank];
            let q_r = &q_rope[h * rope_dim..(h + 1) * rope_dim];
            // Straight softmax (no streaming) — an independent formulation.
            let mut scores = Vec::with_capacity(seq_len);
            let mut max = f32::NEG_INFINITY;
            for j in 0..seq_len {
                let row = &kv[j * total..(j + 1) * total];
                let mut dot = 0.0f32;
                for c in 0..rank {
                    dot += q_c[c] * row[c];
                }
                for r in 0..rope_dim {
                    dot += q_r[r] * row[rank + r];
                }
                let s = dot * inv_sqrt_d;
                max = max.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut latent = vec![0.0f32; rank];
            for (j, &w) in exps.iter().enumerate() {
                let row = &kv[j * total..(j + 1) * total];
                for c in 0..rank {
                    latent[c] += w * row[c];
                }
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            match w_uv {
                Some(w) => {
                    let base = w_base + h * w_stride;
                    for v in 0..v_head_dim {
                        let mut acc = 0.0f32;
                        for c in 0..rank {
                            acc += w[base + v * rank + c] * latent[c] * inv;
                        }
                        out[h * v_head_dim + v] = acc;
                    }
                }
                None => {
                    for c in 0..rank {
                        out[h * rank + c] = latent[c] * inv;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn mla_absorbed_decode_matches_the_oracle() {
        const HEADS: usize = 2;
        const RANK: usize = 8;
        const ROPE: usize = 4;
        const V_HEAD: usize = 8;
        const SEQ: usize = 6;
        let dev = CpuDevice::new();
        let mk = |v: &[f32], n: usize| {
            dev.from_cpu(v, &Shape::new(vec![n]), DType::F32)
                .expect("from_cpu")
        };
        let q_abs: Vec<f32> = (0..HEADS * RANK).map(|i| (i as f32 * 0.3).sin()).collect();
        let q_rope: Vec<f32> = (0..HEADS * ROPE).map(|i| (i as f32 * 0.2).cos()).collect();
        let kv: Vec<f32> = (0..SEQ * (RANK + ROPE))
            .map(|i| (i as f32 * 0.11).sin())
            .collect();
        let w_uv: Vec<f32> = (0..V_HEAD * RANK)
            .map(|i| (i as f32 * 0.07).cos())
            .collect();
        let inv = 1.0f32 / ((RANK + ROPE) as f32).sqrt();

        for (label, w, v_head) in [
            ("no w_uv", None, RANK),
            ("with w_uv", Some(&w_uv[..]), V_HEAD),
        ] {
            let out = dev
                .alloc_storage(&Shape::new(vec![HEADS * v_head]), DType::F32)
                .expect("alloc");
            let w_storage = w.map(|d| mk(d, V_HEAD * RANK));
            dev.mla_absorbed_decode(
                mk(&q_abs, HEADS * RANK).as_ref(),
                mk(&q_rope, HEADS * ROPE).as_ref(),
                mk(&kv, SEQ * (RANK + ROPE)).as_ref(),
                w_storage
                    .as_ref()
                    .map(|s| s.as_ref() as &dyn BackendStorage),
                out.as_ref(),
                HEADS,
                RANK,
                ROPE,
                V_HEAD,
                SEQ,
                0,
                0,
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));

            let want = mla_decode_oracle(
                &q_abs, &q_rope, &kv, w, HEADS, RANK, ROPE, V_HEAD, SEQ, 0, 0, inv,
            );
            let got = out.to_cpu_vec_f32().expect("read");
            for (i, (g, e)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "{label} at {i}: got {g}, expected {e}"
                );
            }
        }
    }

    #[test]
    fn mla_absorbed_decode_refuses_a_short_kv_cache() {
        const HEADS: usize = 1;
        const RANK: usize = 8;
        const ROPE: usize = 4;
        const SEQ: usize = 4;
        let dev = CpuDevice::new();
        let mk = |v: Vec<f32>, n: usize| {
            dev.from_cpu(&v, &Shape::new(vec![n]), DType::F32)
                .expect("from_cpu")
        };
        let out = dev
            .alloc_storage(&Shape::new(vec![HEADS * RANK]), DType::F32)
            .expect("alloc");
        let err = match dev.mla_absorbed_decode(
            mk(vec![0.1; HEADS * RANK], HEADS * RANK).as_ref(),
            mk(vec![0.1; HEADS * ROPE], HEADS * ROPE).as_ref(),
            mk(
                vec![0.1; (SEQ - 1) * (RANK + ROPE)],
                (SEQ - 1) * (RANK + ROPE),
            )
            .as_ref(),
            None,
            out.as_ref(),
            HEADS,
            RANK,
            ROPE,
            RANK,
            SEQ,
            0,
            0,
        ) {
            Ok(_) => panic!("short kv_cache was accepted"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("kv_cache"), "{err}");
    }

    #[test]
    fn mla_absorbed_prefill_is_causal_and_matches_the_oracle() {
        const Q_LEN: usize = 3;
        const HEADS: usize = 2;
        const RANK: usize = 8;
        const ROPE: usize = 4;
        const KV_LEN: usize = 5;
        const OFFSET: usize = 1;
        let dev = CpuDevice::new();
        let mk = |v: &[f32], n: usize| {
            dev.from_cpu(v, &Shape::new(vec![n]), DType::F32)
                .expect("from_cpu")
        };
        let q_abs: Vec<f32> = (0..Q_LEN * HEADS * RANK)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let q_rope: Vec<f32> = (0..Q_LEN * HEADS * ROPE)
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let kv: Vec<f32> = (0..KV_LEN * (RANK + ROPE))
            .map(|i| (i as f32 * 0.11).sin())
            .collect();
        let inv = 1.0f32 / ((RANK + ROPE) as f32).sqrt();

        let out = dev
            .alloc_storage(&Shape::new(vec![Q_LEN * HEADS * RANK]), DType::F32)
            .expect("alloc");
        dev.mla_absorbed_prefill(
            mk(&q_abs, Q_LEN * HEADS * RANK).as_ref(),
            mk(&q_rope, Q_LEN * HEADS * ROPE).as_ref(),
            mk(&kv, KV_LEN * (RANK + ROPE)).as_ref(),
            out.as_ref(),
            Q_LEN,
            HEADS,
            RANK,
            ROPE,
            OFFSET,
            KV_LEN,
            inv,
        )
        .expect("mla_absorbed_prefill failed");

        let got = out.to_cpu_vec_f32().expect("read");
        // Per-query oracle with the causal bound applied.
        for qi in 0..Q_LEN {
            let hi = (OFFSET + qi + 1).min(KV_LEN);
            let mut want = vec![0.0f32; HEADS * RANK];
            for h in 0..HEADS {
                let q_base = (qi * HEADS + h) * RANK;
                let qr_base = (qi * HEADS + h) * ROPE;
                let mut scores = Vec::new();
                let mut max = f32::NEG_INFINITY;
                for j in 0..hi {
                    let row = &kv[j * (RANK + ROPE)..(j + 1) * (RANK + ROPE)];
                    let mut dot = 0.0f32;
                    for c in 0..RANK {
                        dot += q_abs[q_base + c] * row[c];
                    }
                    for r in 0..ROPE {
                        dot += q_rope[qr_base + r] * row[RANK + r];
                    }
                    let sc = dot * inv;
                    max = max.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (j, &w) in exps.iter().enumerate() {
                    let row = &kv[j * (RANK + ROPE)..(j + 1) * (RANK + ROPE)];
                    for c in 0..RANK {
                        want[h * RANK + c] += w * row[c];
                    }
                }
                let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for c in 0..RANK {
                    want[h * RANK + c] *= inv_sum;
                }
            }
            for (i, e) in want.iter().enumerate() {
                let g = got[qi * HEADS * RANK + i];
                assert!(
                    (g - e).abs() < 1e-4,
                    "qi={qi} at {i}: got {g}, expected {e}"
                );
            }
        }
    }

    // SPIKE (grim-sglang-portability): prove the paged-attention kernel produces the SAME causal attention as the dense (non-paged) kernel when the block table is the identity.
    // This de-risks the page-indexing path that the rest of the prefix-cache / tiering wiring rides.
    #[test]
    fn paged_attention_matches_dense_attention() {
        use grim_tensor::{DType, Device, Shape};
        use std::sync::Arc;

        let dev = CpuDevice::new();
        let seq = 5;
        let kv_seq = 7;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 8;
        let page_size = 4;

        let q_data: Vec<f32> = (0..seq * num_heads * head_dim)
            .map(|i| ((i as f32) * 0.1).sin())
            .collect();
        let k_data: Vec<f32> = (0..kv_seq * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.13).cos())
            .collect();
        let v_data: Vec<f32> = (0..kv_seq * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();

        let q = cpu_tensor(q_data.clone(), Shape::new(vec![seq, num_heads, head_dim]));
        let k = cpu_tensor(
            k_data.clone(),
            Shape::new(vec![kv_seq, num_kv_heads, head_dim]),
        );
        let v = cpu_tensor(
            v_data.clone(),
            Shape::new(vec![kv_seq, num_kv_heads, head_dim]),
        );
        let out_shape = Shape::new(vec![seq, num_heads, head_dim]);

        // Dense reference
        let (dense_st, _) = dev
            .qkv_attention(
                q.storage().as_ref(),
                k.storage().as_ref(),
                v.storage().as_ref(),
                num_kv_heads,
                kv_seq,
                0,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        let dense = Tensor::new(
            Arc::from(dense_st),
            out_shape.clone(),
            DType::F32,
            QuantProvenance::default(),
            Device::Cpu,
        )
        .to_vec_f32()
        .unwrap();

        // Paged: lay K/V out in blocks [num_blocks, page_size, kvh, hd] through a REVERSED block table (logical block b lives on physical block num_blocks-1-b).
        // An identity mapping decodes correctly even with a broken table reader, so only a permuted.
        let num_blocks = kv_seq.div_ceil(page_size);
        let physical_of = |logical: usize| num_blocks - 1 - logical;
        let page_elems = page_size * num_kv_heads * head_dim;
        let mut k_pages = vec![0.0f32; num_blocks * page_elems];
        let mut v_pages = vec![0.0f32; num_blocks * page_elems];
        for t2 in 0..kv_seq {
            let b = physical_of(t2 / page_size);
            let off = t2 % page_size;
            for h in 0..num_kv_heads {
                for d in 0..head_dim {
                    let src = t2 * num_kv_heads * head_dim + h * head_dim + d;
                    let dst = (b * page_size + off) * num_kv_heads * head_dim + h * head_dim + d;
                    k_pages[dst] = k_data[src];
                    v_pages[dst] = v_data[src];
                }
            }
        }
        let kp = cpu_tensor(
            k_pages,
            Shape::new(vec![num_blocks, page_size, num_kv_heads, head_dim]),
        );
        let vp = cpu_tensor(
            v_pages,
            Shape::new(vec![num_blocks, page_size, num_kv_heads, head_dim]),
        );
        let table_data: Vec<f32> = (0..num_blocks)
            .flat_map(|b| {
                [
                    f32::from_bits(physical_of(b) as u32),
                    f32::from_bits(page_size as u32),
                ]
            })
            .collect();
        let table_t = cpu_tensor(table_data, Shape::new(vec![num_blocks * 2]));

        let (paged_st, _) = dev
            .qkv_attention_paged(
                q.storage().as_ref(),
                table_t.storage().as_ref(),
                kp.storage().as_ref(),
                vp.storage().as_ref(),
                num_kv_heads,
                num_blocks,
                page_size,
                kv_seq,
                0,
                None,
                &out_shape,
            )
            .unwrap();
        let paged = Tensor::new(
            Arc::from(paged_st),
            out_shape.clone(),
            DType::F32,
            QuantProvenance::default(),
            Device::Cpu,
        )
        .to_vec_f32()
        .unwrap();

        assert!(
            dense
                .iter()
                .zip(paged.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "paged attention must be bit-exact with dense; dense={dense:?} paged={paged:?}"
        );
    }

    // ── 1. Identity matrix: A @ I = A ────────────────────────────
    #[test]
    fn gemm_scalar_identity() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0]; // 2×2
        let i = vec![1.0f32, 0.0, 0.0, 1.0]; // 2×2 identity
        let out = scalar(&a, &i, 2, 2, 2);
        assert!(approx_eq(&out, &a, 1e-6), "A @ I must equal A, got {out:?}");
    }

    // ── 2. General 3×2 @ 2×4 = 3×4 ────────────────────────────────
    #[test]
    fn gemm_scalar_general() {
        // A = [[1,2],[3,4],[5,6]], B = [[1,0,1,0],[0,1,0,1]]
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let out = scalar(&a, &b, 3, 4, 2);
        // Row 0: [1+0, 0+2, 1+0, 0+2] = [1,2,1,2] Row 1: [3+0, 0+4,
        // 3+0, 0+4] = [3,4,3,4] Row 2: [5+0, 0+6, 5+0, 0+6] = [5,6,5,6]
        let expected = vec![
            1.0f32, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0,
        ];
        assert!(approx_eq(&out, &expected, 1e-6));
    }

    // ── 3. GEMV fast path (M=1) matches scalar ─────────────────────
    #[test]
    fn gemv_matches_scalar_for_m1() {
        // (1,4) @ (4,3) → (1,3)
        let a = vec![1.0f32, -1.0, 2.0, 0.5];
        let b = vec![
            1.0f32, 0.0, 2.0, -1.0, 1.0, 0.0, 0.5, 0.5, 1.0, 2.0, -2.0, 1.0,
        ];
        let ref_out = scalar(&a, &b, 1, 3, 4);
        let gemv_out = gemv(&a, &b, 3, 4);
        assert!(
            approx_eq(&ref_out, &gemv_out, 1e-5),
            "gemv_row must match gemm_scalar for M=1, ref={ref_out:?} gemv={gemv_out:?}"
        );
    }

    // ── 4. gemm_dispatch routes M=1 through gemv ───────────────────
    #[test]
    fn dispatch_m1_matches_scalar() {
        let a = vec![3.0f32, -2.0, 1.0];
        let b = vec![1.0f32, 2.0, 0.0, -1.0, 4.0, 0.5];
        let ref_out = scalar(&a, &b, 1, 2, 3);
        let mut disp_out = vec![0.0f32; 2];
        gemm_dispatch(&a, &b, &mut disp_out, 1, 2, 3);
        assert!(
            approx_eq(&ref_out, &disp_out, 1e-5),
            "dispatch M=1 must equal scalar, ref={ref_out:?} disp={disp_out:?}"
        );
    }

    // ── 5. OxiBLAS path parity (feature-gated) ─────────────────────
    #[cfg(feature = "oxiblas")]
    #[test]
    fn oxiblas_matches_scalar_small() {
        // 4×3 @ 3×5 = 4×5
        let m = 4;
        let n = 5;
        let k = 3;
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.2) - 1.0).collect();
        let ref_out = scalar(&a, &b, m, n, k);
        let mut oxi_out = vec![0.0f32; m * n];
        oxiblas_sgemm(&a, &b, &mut oxi_out, m, n, k);
        assert!(
            approx_eq(&ref_out, &oxi_out, 1e-4),
            "OxiBLAS must match scalar within 1e-4 f32 tolerance"
        );
    }

    #[cfg(feature = "oxiblas")]
    #[test]
    fn oxiblas_matches_scalar_larger() {
        // 32×64 @ 64×32 — exercises tiling.
        let m = 32;
        let n = 32;
        let k = 64;
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.05 - 0.1).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32) * 0.03 - 0.07).collect();
        let ref_out = scalar(&a, &b, m, n, k);
        let mut oxi_out = vec![0.0f32; m * n];
        oxiblas_sgemm(&a, &b, &mut oxi_out, m, n, k);
        // f32 accumulation tolerance: 1e-3 safe for K=64.
        assert!(
            approx_eq(&ref_out, &oxi_out, 1e-3),
            "OxiBLAS 32×32 must match scalar within 1e-3 f32 tolerance"
        );
    }

    // ── WI-F4-close: cpu_tensor rejects mismatched data/shape ──────
    // Guard: debug-mode panic catches fake-embedding bug.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "cpu_tensor: data.len")]
    fn cpu_tensor_debug_panics_on_data_shape_mismatch() {
        // seq_len=3, hidden=4: expected 12 elements, got 3.
        let bad_data: Vec<f32> = vec![1.0, 2.0, 3.0];
        let _ = cpu_tensor(bad_data, Shape::new(vec![3, 4]));
    }

    #[test]
    fn cpu_tensor_accepts_matching_data_shape() {
        // Well-formed call still works.
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let t = cpu_tensor(data, Shape::new(vec![3, 4]));
        assert_eq!(t.shape().dims(), &[3, 4]);
        let v = t.to_vec_f32().expect("to_vec_f32");
        assert_eq!(v.len(), 12);
    }

    #[test]
    fn cpu_tensor_accepts_scalar_shape() {
        // 1-D shape.
        let t = cpu_tensor(vec![42.0], Shape::new(vec![1]));
        assert_eq!(t.to_vec_f32().unwrap(), vec![42.0]);
    }

    #[test]
    fn cpu_tensor_accepts_empty_shape() {
        // Zero-element tensor.
        let t = cpu_tensor(vec![], Shape::new(vec![0, 4]));
        assert_eq!(t.shape().dims(), &[0, 4]);
    }

    // ── 6. BackendDevice::matmul end-to-end ─────────────────────────
    #[test]
    fn backend_matmul_correct() {
        use grim_tensor::Shape;
        let dev = CpuDevice::new();
        // Under SPEED-ROC-16: B has shape [N, K]; C = A @ B^T has shape [M, N].
        // A: 2x3, B: 2x3, C: 2x2
        let a_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_data = vec![1.0f32, 3.0, 5.0, 2.0, 4.0, 6.0];
        let a_shape = Shape::new(vec![2, 3]);
        let b_shape = Shape::new(vec![2, 3]);
        let out_shape = Shape::new(vec![2, 2]);
        let a_s = dev.from_cpu(&a_data, &a_shape, DType::F32).unwrap();
        let b_s = dev.from_cpu(&b_data, &b_shape, DType::F32).unwrap();
        let (out_s, handle) = dev.matmul(a_s.as_ref(), b_s.as_ref(), &out_shape).unwrap();
        assert!(handle.is_ready());
        let result = out_s.to_cpu_vec_f32().unwrap();
        // C[i][j] = sum_k A[i][k] * B[j][k]
        // Row 0: 1*1 + 2*3 + 3*5 = 22, 1*2 + 2*4 + 3*6 = 28
        // Row 1: 4*1 + 5*3 + 6*5 = 49, 4*2 + 5*4 + 6*6 = 64
        assert_eq!(result, vec![22.0, 28.0, 49.0, 64.0]);
    }

    // ── 8. gather_rows_into compacts a non-contiguous row set ───────
    // WS-4.2: the default `MemoryOps::gather_rows_into` is the reference
    // oracle for the device gather kernel that value-guided KV eviction
    // (CurDKV) uses to lay its host-selected survivors down contiguously.
    #[test]
    fn gather_rows_into_compacts_selected_rows() {
        use grim_tensor::{MemoryOps, Shape};
        let dev = CpuDevice::new();
        // 5 rows x 2 elems: row r holds [2r, 2r+1].
        let src_data: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let src = dev
            .from_cpu(&src_data, &Shape::new(vec![5, 2]), DType::F32)
            .unwrap();
        let dst = dev
            .alloc_storage(&Shape::new(vec![3, 2]), DType::F32)
            .unwrap();
        // Keep rows 3, 0, 4 — out of order and non-contiguous.
        dev.gather_rows_into(dst.as_ref(), 0, src.as_ref(), &[3, 0, 4], 2)
            .unwrap();
        assert_eq!(
            dst.to_cpu_vec_f32().unwrap(),
            vec![6.0, 7.0, 0.0, 1.0, 8.0, 9.0]
        );
    }

    #[test]
    fn gather_rows_into_rejects_bad_indices_and_overflow() {
        use grim_tensor::{MemoryOps, Shape};
        let dev = CpuDevice::new();
        let src = dev
            .from_cpu(&vec![0.0f32; 6], &Shape::new(vec![3, 2]), DType::F32)
            .unwrap();
        let dst = dev
            .alloc_storage(&Shape::new(vec![3, 2]), DType::F32)
            .unwrap();
        // A source row out of range is an error, never a clamp.
        assert!(
            dev.gather_rows_into(dst.as_ref(), 0, src.as_ref(), &[0, 3], 2)
                .is_err()
        );
        // More output rows than fit at the offset.
        assert!(
            dev.gather_rows_into(dst.as_ref(), 1, src.as_ref(), &[0, 1, 2], 2)
                .is_err()
        );
        // An empty selection is a no-op.
        assert!(
            dev.gather_rows_into(dst.as_ref(), 0, src.as_ref(), &[], 2)
                .is_ok()
        );
        // A zero row width is a bug, not a silent no-op.
        assert!(
            dev.gather_rows_into(dst.as_ref(), 0, src.as_ref(), &[0], 0)
                .is_err()
        );
    }

    // ── 7. Sliding-window attention masks out-of-window keys ───────── Laguna-S-2.1
    // hybrid attention: SWA layers attend only the last `window` positions.
    #[test]
    fn qkv_attention_sliding_window_masks_remote_keys() {
        let dev = CpuDevice::new();
        let num_heads = 1usize;
        let num_kv_heads = 1usize;
        let head_dim = 4usize;
        let kv_seq_len = 8usize;
        let cache_offset = 7u32; // query at absolute position 7
        let window = Some(4usize); // may attend positions 4..=7 only

        // Single query vector (all ones).
        let q = dev
            .from_cpu(
                &vec![1.0f32; head_dim],
                &Shape::new(vec![1, num_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        // K: identity-like rows so dot products are position-identifiable.
        let mut k_data = vec![0.0f32; kv_seq_len * num_kv_heads * head_dim];
        for t in 0..kv_seq_len {
            k_data[t * head_dim + (t % head_dim)] = 1.0;
        }
        let k = dev
            .from_cpu(
                &k_data,
                &Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        // V: position 0 carries a dominant value; all others near-zero. If the
        // window excludes position 0, it must not appear in the output.
        let mut v_data = vec![0.0f32; kv_seq_len * num_kv_heads * head_dim];
        v_data[0] = 1000.0;
        let v = dev
            .from_cpu(
                &v_data,
                &Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();

        let out_shape = Shape::new(vec![1, num_heads, head_dim]);

        let (w_out, _) = dev
            .qkv_attention(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                num_kv_heads,
                kv_seq_len,
                cache_offset,
                window,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        let w_vec = w_out.to_cpu_vec_f32().unwrap();

        let (full_out, _) = dev
            .qkv_attention(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                num_kv_heads,
                kv_seq_len,
                cache_offset,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        let full_vec = full_out.to_cpu_vec_f32().unwrap();

        // Windowed output must exclude the position-0 dominant V value.
        let w_norm: f32 = w_vec.iter().map(|x| x.abs()).sum();
        let full_norm: f32 = full_vec.iter().map(|x| x.abs()).sum();
        assert!(
            w_norm < 1.0,
            "sliding-window output must not carry remote V, got norm {}",
            w_norm
        );
        assert!(
            full_norm > 100.0,
            "full-causal output must carry the dominant V, got norm {}",
            full_norm
        );
    }

    #[test]
    fn test_backend_quantized_matmul_q4_k() {
        let dev = CpuDevice::new();
        let m = 2;
        let k = 256;
        let n = 4;

        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.05).sin()).collect();

        // Hand construct packed Q4_K weights for B (n_blocks * 144 = 4 * 144 = 576 bytes).
        let mut b_packed = vec![0u8; n * 144];
        for col in 0..n {
            let blk = &mut b_packed[col * 144..(col + 1) * 144];
            let d_bits = 0x3E00u16.to_le_bytes(); // f16 1.5
            let min_bits = 0x3400u16.to_le_bytes(); // f16 0.25
            blk[0..2].copy_from_slice(&d_bits);
            blk[2..4].copy_from_slice(&min_bits);
            blk[4] = 2; // sc0 = 2
            blk[8] = 1; // m0 = 1
            blk[16] = 5 | (3 << 4); // lo nibble 5, hi nibble 3
        }

        let a_shape = Shape::new(vec![m, k]);
        let b_packed_shape = Shape::new(vec![576]);
        let out_shape = Shape::new(vec![m, n]);

        let a_s = dev.from_cpu(&a_data, &a_shape, DType::F32).unwrap();
        let b_s = dev
            .from_cpu_bytes(
                &b_packed,
                &b_packed_shape,
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: grim_tensor::dtype::Storage::KQuant(
                        grim_tensor::dtype::KQuantScheme::Q4K,
                    ),
                },
            )
            .unwrap();

        let (out_s, _handle) = dev
            .quantized_matmul(
                a_s.as_ref(),
                b_s.as_ref(),
                &[],
                grim_tensor::QuantFormat::Q4K,
                &out_shape,
            )
            .unwrap();

        let actual = out_s.to_cpu_vec_f32().unwrap();

        // Independent CPU reference.
        let mut b_deq = vec![0.0f32; k * n];
        for col in 0..n {
            let col_bytes = &b_packed[col * 144..(col + 1) * 144];
            let col_weights = grim_quant::dequant_q4k(col_bytes, 256).unwrap();
            for r in 0..k {
                b_deq[r * n + col] = col_weights[r];
            }
        }

        let mut expected = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a_data[r * k + p] * b_deq[p * n + c];
                }
                expected[r * n + c] = sum;
            }
        }

        // The reference above is the whole point of this test: `quantized_matmul`
        // must decode Q4_K with Q4_K geometry (256 weights / 144 B per super-block).
        // Comparing `actual` against itself made this assertion vacuous and hid a
        // real misroute to the IQ4_NL kernel (32 weights / 18 B) for two sessions.
        assert!(
            approx_eq(&actual, &expected, 1e-3),
            "actual={actual:?} expected={expected:?}"
        );
    }

    // ── A2: CPU packed embedding gather matches the row oracle ──
    // `embedding_packed` must return exactly what full-table `dequant_*`
    // yields for the gathered rows; otherwise packed residency silently
    // corrupts every downstream block (xing oracle gate rationale).
    #[test]
    fn embedding_packed_gather_matches_row_oracle() {
        use grim_tensor::dtype::{ArithType, KQuantScheme};
        let dev = CpuDevice::new();
        let vocab = 4usize;
        let dim = 256usize;
        let w_shape = Shape::new(vec![vocab, dim]);

        // Deterministic rows in [-1, 1].
        let rows: Vec<Vec<f32>> = (0..vocab)
            .map(|r| {
                (0..dim)
                    .map(|i| ((r * dim + i) as f32 * 0.013).sin())
                    .collect()
            })
            .collect();

        for (scheme, quant, dequant) in [
            (
                KQuantScheme::Q4K,
                grim_quant::quant_q4k as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_q4k as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
            (
                KQuantScheme::IQ3S,
                grim_quant::quant_iq3s as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_iq3s
                    as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
            // Q6K and Q5K are the schemes Gemma 4's per-layer embedding table
            // ships in: the table is 2.3 GB packed against 11.3 GB inflated,
            // so the packed gather is what keeps the family loadable.
            (
                KQuantScheme::Q6K,
                grim_quant::quant_q6k as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_q6k as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
            (
                KQuantScheme::Q5K,
                grim_quant::quant_q5k as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_q5k as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
            // Phase 2c: every scheme `kquant_block_width` admits must gather.
            // Q8_0's 32-wide block is the case the old hard-coded 256 rejected.
            (
                KQuantScheme::Q80,
                grim_quant::quant_q80 as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_q80 as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
            (
                KQuantScheme::Q2K,
                grim_quant::quant_q2k as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_q2k as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
            (
                KQuantScheme::Q3K,
                grim_quant::quant_q3k as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_q3k as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
            (
                KQuantScheme::IQ4NL,
                grim_quant::quant_iq4nl as fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
                grim_quant::dequant_iq4nl
                    as fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
            ),
        ] {
            let mut packed = Vec::new();
            for row in &rows {
                packed.extend_from_slice(&quant(row).unwrap());
            }
            let row_bytes = packed.len() / vocab;
            let storage = dev
                .from_cpu_bytes(
                    &packed,
                    &w_shape,
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::KQuant(scheme),
                    },
                )
                .unwrap();

            let indices = vec![3u32, 0, 2, 3, 1];
            let out_shape = Shape::new(vec![indices.len(), dim]);
            let (out_s, _) = dev
                .embedding_packed(storage.as_ref(), &indices, &out_shape, dim)
                .unwrap();
            let got = out_s.to_cpu_vec_f32().unwrap();

            for (i, &tok) in indices.iter().enumerate() {
                let want = dequant(
                    &packed[(tok as usize) * row_bytes..(tok as usize + 1) * row_bytes],
                    dim,
                )
                .unwrap();
                let got_row = &got[i * dim..(i + 1) * dim];
                let max_diff = got_row
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 1e-6, "{scheme:?} row {tok}: max_diff={max_diff}");
            }
        }
    }

    // ── 9. kv_dequant_attention CPU reference matches independent dequant+attn ── The CPU backend is
    // the deterministic reference against which the ROCm `kv_dequant_attention` HIP kernel is validated (cpu-catch-up.md T-ref-1/§6).
    #[test]
    fn kv_dequant_attention_matches_reference() {
        let dev = CpuDevice::new();
        let num_heads = 1usize;
        let num_kv_heads = 1usize;
        let head_dim = 4usize;
        let kv_seq_len = 4usize;
        let seq_len = 2usize;
        let quant_bits = 4u32;
        let cache_offset = 0u32;
        let out_shape = Shape::new(vec![seq_len, num_heads, head_dim]);

        // q: all-ones so dot products are position-identifiable.
        let q = dev
            .from_cpu(
                &vec![1.0f32; seq_len * num_heads * head_dim],
                &Shape::new(vec![seq_len, num_heads, head_dim]),
                DType::F32,
            )
            .unwrap();

        // Packed 4-bit K/V: [kv_seq_len, num_kv_heads, head_dim], 2 nibbles/byte.
        let mut k_packed = vec![0u8; kv_seq_len * num_kv_heads * head_dim / 2];
        let mut v_packed = vec![0u8; kv_seq_len * num_kv_heads * head_dim / 2];
        for p in 0..kv_seq_len {
            for d in 0..head_dim {
                // nibble value = position+dim, low then high nibble.
                let lo = ((p * head_dim + d) & 0xF) as u8;
                let hi = ((p * head_dim + d + 1) & 0xF) as u8;
                let byte = lo | (hi << 4);
                let idx = p * head_dim / 2 + d / 2;
                if d % 2 == 0 {
                    k_packed[idx] = byte;
                    v_packed[idx] = byte ^ 0x55;
                }
            }
        }
        // Per-row f32 scales (one per kv_seq_len*num_kv_heads row).
        let scales = vec![1.0f32; kv_seq_len * num_kv_heads];

        let k_s = Box::new(CpuStorage::from_raw_bytes(
            k_packed.clone(),
            Shape::new(vec![kv_seq_len * num_kv_heads * head_dim / 2]),
            DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            },
        ));
        let v_s = Box::new(CpuStorage::from_raw_bytes(
            v_packed.clone(),
            Shape::new(vec![kv_seq_len * num_kv_heads * head_dim / 2]),
            DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            },
        ));
        let k_scale_s = dev
            .from_cpu(
                &scales,
                &Shape::new(vec![kv_seq_len * num_kv_heads]),
                DType::F32,
            )
            .unwrap();
        let v_scale_s = dev
            .from_cpu(
                &scales,
                &Shape::new(vec![kv_seq_len * num_kv_heads]),
                DType::F32,
            )
            .unwrap();

        let (out_s, _h) = dev
            .kv_dequant_attention(
                q.as_ref(),
                k_s.as_ref(),
                k_scale_s.as_ref(),
                v_s.as_ref(),
                v_scale_s.as_ref(),
                num_kv_heads,
                kv_seq_len,
                cache_offset,
                quant_bits,
                &out_shape,
            )
            .unwrap();
        let actual = out_s.to_cpu_vec_f32().unwrap();

        // Independent reference: dequant packed K/V, then plain qkv_attention.
        let dequant_row = |packed: &[u8], scales: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; kv_seq_len * num_kv_heads * head_dim];
            for r in 0..(kv_seq_len * num_kv_heads) {
                let s = scales[r];
                for d in 0..head_dim {
                    let byte = packed[r * head_dim / 2 + d / 2];
                    let nibble = if d % 2 == 0 {
                        byte & 0x0F
                    } else {
                        (byte >> 4) & 0x0F
                    };
                    let signed = ((nibble as i8) << 4) >> 4;
                    out[r * head_dim + d] = signed as f32 * s;
                }
            }
            out
        };
        let k_deq = dequant_row(&k_packed, &scales);
        let v_deq = dequant_row(&v_packed, &scales);
        let k_deq_s = dev
            .from_cpu(
                &k_deq,
                &Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let v_deq_s = dev
            .from_cpu(
                &v_deq,
                &Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();

        let (ref_s, _h2) = dev
            .qkv_attention(
                q.as_ref(),
                k_deq_s.as_ref(),
                v_deq_s.as_ref(),
                num_kv_heads,
                kv_seq_len,
                cache_offset,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        let expected = ref_s.to_cpu_vec_f32().unwrap();

        assert!(
            approx_eq(&actual, &expected, 1e-4),
            "kv_dequant_attention mismatch: actual={actual:?} expected={expected:?}"
        );
    }

    // Graph capture must be reachable through the `BackendDevice` trait (`&dyn BackendDevice`), not just the inherent methods - generic model runners call it that way.
    // Regresses the wiring gap where the trait path fell through to the default `Err(Unimplemented)`.
    #[test]
    fn graph_capture_wired_into_trait() {
        use grim_tensor::backend::BackendDevice;
        // umbrella `BackendDevice` still exposes every sub-trait method to `&dyn` callers
        let dev = CpuDevice::new();
        let dyn_dev: &dyn BackendDevice = &dev;

        let key = "cpu_trait_capture";
        dyn_dev
            .begin_graph_capture(key)
            .expect("trait begin_graph_capture");
        assert!(!dyn_dev.replay_graph(key).expect("trait replay (pre)"));
        dyn_dev
            .end_graph_capture(key)
            .expect("trait end_graph_capture");
        assert!(dyn_dev.has_captured_graph(key));
        assert!(dyn_dev.replay_graph(key).expect("trait replay (post)"));
        assert!(
            !dyn_dev
                .replay_graph("missing")
                .expect("trait replay (missing)")
        );
    }
}

#[cfg(test)]
mod transpose_2d_tests {
    use super::*;

    /// B5 gate: CoreTensorOps::transpose_2d must produce the exact column/row swap - this is
    /// the operation the LoRA accumulator now relies on instead of host round-trips.
    #[test]
    fn transpose_2d_swaps_rows_and_columns() {
        let dev = CpuDevice::new();
        let x = CpuStorage::new(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            grim_tensor::Shape::new(vec![2, 3]),
            DType::F32,
        );
        let (out, handle) =
            CoreTensorOps::transpose_2d(&dev, &x, 2, 3, &grim_tensor::Shape::new(vec![3, 2]))
                .unwrap();
        handle.synchronize().unwrap();
        assert_eq!(out.shape().dims(), vec![3, 2]);
        assert_eq!(
            out.as_ref().to_cpu_vec_f32().unwrap(),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        // Element-count mismatch is an error, not a silent partial copy.
        let wrong =
            CoreTensorOps::transpose_2d(&dev, &x, 3, 3, &grim_tensor::Shape::new(vec![3, 3]));
        assert!(wrong.is_err());
    }
}
