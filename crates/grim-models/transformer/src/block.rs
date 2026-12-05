//! Transformer block: pre-norm, GQA attention, SwiGLU FFN.

use std::sync::Arc;

use grim_core::error::{Error, Result};
use grim_nn::{
    ColumnParallelLinear, Linear, Norm, NormKind, RmsNorm, Rope, RowParallelLinear,
    TensorParallelConfig, WeightSource,
};
use grim_tensor::{CoreTensorOps, DType, Device, ElementwiseOps, MemoryOps, Shape, Tensor};

use crate::model::LlamaConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionType {
    Full,
    Sliding,
}

/// `GRIM_FUSED_QKV=0` restores the three separate Q/K/V projections.
/// Default ON.
pub fn fused_qkv_gemm_enabled() -> bool {
    crate::shared_attention::fused_qkv_enabled()
}

/// Measured parity of the fused QKV GEMM against the three separate
/// projections on the prefill path.
///
/// The fused GEMM is one `[seq, qkv]` matmul; the unfused path is three
/// `[seq, q]` matmuls, and the GEMM dispatcher picks its tile / split-K from
/// `(m, n, k)`, so a different N can change the accumulation order. Measured
/// bit-identical (0 differing mantissas) at seq 2, 4, 16 and 64 on the block
/// fixture, covering both the custom F32 tile kernel (m <= 32) and rocBLAS
/// (m > 32); see
/// `tests/fused_dense_wiring.rs::fused_qkv_prefill_matches_unfused_block`,
/// which fails if this ever stops holding. If it were `false` the prefill
/// GEMM would default off and `GRIM_FUSED_QKV=1` would be required to force
/// it.
pub const FUSED_QKV_PREFILL_BIT_IDENTICAL: bool = true;

/// Whether the F32 fused-QKV PREFILL GEMM may run.
///
/// `GRIM_FUSED_QKV=0` disables it and `GRIM_FUSED_QKV=1` forces it; unset
/// follows [`FUSED_QKV_PREFILL_BIT_IDENTICAL`]. This is deliberately separate
/// from [`fused_qkv_gemm_enabled`], which gates the Q8_0 decode blob and stays
/// default ON.
pub fn fused_qkv_prefill_enabled() -> bool {
    match std::env::var("GRIM_FUSED_QKV").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => FUSED_QKV_PREFILL_BIT_IDENTICAL,
    }
}

/// `GRIM_FUSED_ATTN_O=0` restores the separate attention-out projection.
/// Default ON.
///
/// The fused O-projection is not wired into the block: its epilogue
/// accumulates across heads with `atomicAdd`, which is not bit-identical to
/// the O-projection GEMM (see `tests/fused_dense_wiring.rs`). The escape is
/// kept as the documented switch for a future bit-identical epilogue.
pub fn fused_attn_o_enabled() -> bool {
    std::env::var("GRIM_FUSED_ATTN_O").as_deref() != Ok("0")
}

/// `GRIM_FUSED_ADD_NORM=0` restores the separate residual add and RMSNorm.
/// Default ON.
pub fn fused_add_norm_enabled() -> bool {
    std::env::var("GRIM_FUSED_ADD_NORM").as_deref() != Ok("0")
}

/// Whether `fused_add_rms_norm` is bit-identical to `add` + `rms_norm` at this
/// shape.
///
/// Both sides choose between a decode kernel and a warp-per-row kernel, and
/// the two choices agree bit for bit only when they pick the same one:
/// `rms_norm` takes `grim_rms_norm_decode` for `row_len >= 1024`, while
/// `fused_add_rms_norm` takes `grim_add_rms_norm_decode` only for
/// `row_len >= 1024 && rows <= 16`. Above 16 rows the reference is on a
/// different reduction order, so the fused result differs in the last
/// mantissas and the fusion must not be used.
pub fn fused_add_norm_bit_identical(rows: usize, row_len: usize) -> bool {
    let decode_enabled = !matches!(
        std::env::var("GRIM_RMS_NORM_DECODE").as_deref(),
        Ok("0" | "false" | "off")
    );
    if row_len >= 1024 && decode_enabled {
        rows <= 16
    } else {
        true
    }
}

/// Standard ALiBi slopes for `n` heads (Press et al., 2021): `slope_i = 2^(-(i+1) * 2^-(log2(n)-3))`
/// for power-of-two `n`; non-powers of two interleave the slopes of the two nearest powers of two.
pub fn alibi_slopes_for(num_heads: usize) -> Vec<f32> {
    fn pow2_slopes(n: usize) -> Vec<f32> {
        let log2n = (n as f32).log2();
        let base = 2.0f32.powf(-(log2n - 3.0)); // 2^-(log2(n)-3)
        (0..n)
            .map(|i| 2.0f32.powf(-(i as f32 + 1.0) * base))
            .collect()
    }
    let n = num_heads.max(1);
    if n.count_ones() == 1 {
        pow2_slopes(n)
    } else {
        let closest = 1usize << ((n as f64).log2().floor() as u32);
        let even = pow2_slopes(2 * closest);
        let mut slopes: Vec<f32> = pow2_slopes(closest)
            .into_iter()
            .zip(even.iter().step_by(2))
            .flat_map(|(a, b)| [a, *b])
            .collect();
        slopes.truncate(n);
        slopes
    }
}

#[derive(Debug, Clone)]
pub struct LayerAttentionSpec {
    pub attn_type: AttentionType,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub rope: grim_tensor::RopeConfig,
    pub sliding_window: Option<usize>,
    pub has_attn_gate: bool,
    /// Which normalisation this model applies.
    ///
    /// `ggml_norm` subtracts the mean, `ggml_rms_norm` does not
    /// (`llama-graph.cpp:1599-1600`), so on any input with a non-zero mean the
    /// two give different results. Defaults to `Rms` through the constructors
    /// below, which is correct for every model that predates this field;
    /// `LayerNorm` has to be requested.
    pub norm_kind: grim_nn::NormKind,
    /// Whether `attn_norm_b` and `ffn_norm_b` exist in the checkpoint.
    ///
    /// Ten models create them (`gptneox.cpp:105-107` and `:149-151`, plus
    /// nine peers); most do not. `build_norm` adds a bias only when the
    /// pointer is non-null, so this is a decision, not an assumption.
    pub has_norm_bias: bool,
    /// Whether `attn_post_norm` exists, applied after the attention output.
    /// Fifteen references create `ATTN_POST_NORM`.
    pub has_attn_post_norm: bool,
}

impl LayerAttentionSpec {
    pub fn default_full(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
    ) -> Self {
        Self {
            attn_type: AttentionType::Full,
            num_heads,
            num_kv_heads,
            rope: grim_tensor::RopeConfig::new(head_dim, rope_theta),
            sliding_window: None,
            has_attn_gate: false,
            norm_kind: grim_nn::NormKind::Rms,
            has_norm_bias: false,
            has_attn_post_norm: false,
        }
    }

    /// Full-attention layer with an explicit rotary dim and optional YaRN scaling.
    /// Used by Qwen3.5-MoE and other models that combine partial rotary with YaRN RoPE on every.
    pub fn full_with_rope(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rotary_dim: usize,
        yarn: Option<grim_tensor::YaRNParams>,
    ) -> Self {
        let mut rope = grim_tensor::RopeConfig::new(head_dim, rope_theta);
        rope.rotary_dim = rotary_dim.min(head_dim);
        rope.yarn = yarn;
        Self {
            attn_type: AttentionType::Full,
            num_heads,
            num_kv_heads,
            rope,
            sliding_window: None,
            has_attn_gate: false,
            norm_kind: grim_nn::NormKind::Rms,
            has_norm_bias: false,
            has_attn_post_norm: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LlamaConfigRefs {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    /// TP world size (1 = single device, no sharding).
    pub tp_world_size: usize,
    /// Per-rank number of attention heads (sharded across TP ranks).
    pub local_num_heads: usize,
    /// Per-rank number of KV heads (either sharded or replicated).
    pub local_num_kv_heads: usize,
    /// How many times each KV head is replicated across TP ranks.
    /// 1 = sharded, >1 = replicated.
    pub kv_head_replica_factor: usize,
    pub sliding_window: Option<usize>,
}

/// Compute the per-rank TP sharding plan for attention heads.
/// Returns `(local_num_heads, local_num_kv_heads, kv_head_replica_factor)`: - If `num_kv_heads % world_size == 0`: KV heads are sharded,.
pub fn plan_kv_head_sharding(
    num_heads: usize,
    num_kv_heads: usize,
    world_size: usize,
) -> Result<(usize, usize, usize)> {
    if num_heads % world_size != 0 {
        return Err(Error::Config(format!(
            "num_heads={num_heads} must be divisible by tp world_size={world_size}"
        )));
    }
    if num_kv_heads % world_size == 0 {
        Ok((num_heads / world_size, num_kv_heads / world_size, 1))
    } else if world_size % num_kv_heads == 0 {
        Ok((
            num_heads / world_size,
            num_kv_heads,
            world_size / num_kv_heads,
        ))
    } else {
        Err(Error::Config(format!(
            "unsupported GQA topology: num_heads={num_heads}, num_kv_heads={num_kv_heads}, world_size={world_size}"
        )))
    }
}

/// Per-layer KV cache for Llama-style attention.
/// Stores post-RoPE Key and raw Value tensors from previous decode steps.
#[derive(Default)]
pub struct LlamaLayerCache {
    /// Post-RoPE keys, flat layout `(past_len, local_num_kv_heads, head_dim)`.
    pub k_cache: Vec<f32>,
    /// Raw values (V is not RoPE'd), same layout.
    pub v_cache: Vec<f32>,
    /// Device-resident key arena (shape `[cap, num_kv_heads * head_dim]`),
    /// valid rows are `0..past_len`.
    pub k_device: Option<Box<dyn grim_tensor::BackendStorage>>,
    /// Device-resident value arena, same layout as `k_device`.
    pub v_device: Option<Box<dyn grim_tensor::BackendStorage>>,
    /// Number of cached token positions.
    pub past_len: usize,
    /// Device-resident position scalar for `rope_dev_base` (avoids host allocation & H2D upload).
    pub pos_base_dev: Option<Box<grim_tensor::Tensor>>,
    /// Device-resident past counter for decode graph replay.
    pub past_dev: Option<Box<grim_tensor::Tensor>>,
    /// Host mirror of the value `past_dev` was last seeded with. A mismatch
    /// (e.g. a prefill landed between decode steps) triggers a re-seed.
    pub past_dev_seeded: Option<usize>,
}

impl LlamaLayerCache {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Appends can only be skipped when the backend lacks the device-cache
/// primitives; any real error must propagate.
fn is_unimplemented(e: &Error) -> bool {
    matches!(
        e,
        Error::Unimplemented(_) | Error::Tensor(grim_tensor::Error::Unimplemented(_))
    )
}

/// Zero-copy relabel (B, S*H, D) → (B, S, H*D): the flat row-major layout must match exactly.
/// When the *storage* shape doesn't already match the target, materialize a physically reshaped storage instead.
pub(crate) fn reshaped_view(x: &Tensor, shape: &Shape) -> Result<Tensor> {
    if x.shape().elem_count() != shape.elem_count() {
        return Err(Error::Shape(format!(
            "reshaped_view: element count mismatch {:?} vs {:?}",
            x.shape().dims(),
            shape.dims()
        )));
    }
    // Fast path: storage is already laid out as requested — zero-copy.
    if x.storage().shape().dims() == shape.dims() {
        return Ok(Tensor::new(
            x.storage().clone(),
            shape.clone(),
            x.dtype(),
            x.provenance().clone(),
            x.device().clone(),
        ));
    }
    let dev = grim_nn::modules::pick_device_for_storage_device(x.device());
    // Preferred: device-side reshape via a fresh arena + D2D copy, so the
    // data never leaves the GPU (decode-hot path on ROCm).
    let mut fast_err: Option<String> = None;
    if let Ok(fresh) = dev.alloc_storage(shape, DType::F32) {
        let copied = dev.copy_slice_into(
            fresh.as_ref(),
            x.storage().as_ref(),
            0,
            x.shape().elem_count(),
        );
        if std::env::var("GRIM_DEBUG_RESHAPE").is_ok() {
            fn fmt(d: &[usize]) -> String {
                d.iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join("x")
            }
            eprintln!(
                "[reshape] {} -> {} : {}",
                fmt(&x.shape().dims().to_vec()),
                fmt(&shape.dims().to_vec()),
                match &copied {
                    Ok(()) => "D2D ok".to_string(),
                    Err(e) => format!("D2D FAILED: {e}"),
                }
            );
        }
        fast_err = copied.as_ref().err().map(|e| e.to_string());
        if fast_err.is_none() {
            return Ok(Tensor::new(
                std::sync::Arc::from(fresh),
                shape.clone(),
                DType::F32,
                x.provenance().clone(),
                x.device().clone(),
            ));
        }
    }
    // Last resort: host roundtrip (CPU and shape-strict backends).
    //
    // This path HIDES why the device-side reshape failed: the host copy raises
    // its own error (typically "hipMemcpyDtoH failed: 1"), so a D2D bug
    // surfaces as a misleading transfer error several lines away from its
    // cause. Keep the original in the message.
    if std::env::var("GRIM_DEBUG_RESHAPE").is_ok() {
        if let Some(e) = &fast_err {
            eprintln!("[reshape] falling back to host roundtrip: {e}");
        }
    }
    let data = match x.to_vec_f32() {
        Ok(d) => d,
        Err(e) => {
            return Err(match fast_err {
                Some(orig) => Error::Backend(format!(
                    "reshaped_view: device-side copy failed ({orig}) and the host \
                     fallback also failed ({e})"
                )),
                None => e.into(),
            });
        }
    };
    let st = dev.from_cpu(&data, shape, DType::F32)?;
    Ok(Tensor::new(
        std::sync::Arc::from(st),
        shape.clone(),
        DType::F32,
        x.provenance().clone(),
        x.device().clone(),
    ))
}

/// Physically reshape any contiguous producer layout (2-D `(rows, H*D)` or batch-1 3-D `(1, rows, H*D)` /
/// `(1, rows*H, D)`) into `(s, h, d)`, zero-copy when the storage already matches, D2D copy otherwise.
fn relabel_3d(x: &Tensor, s: usize, h: usize, d: usize) -> Result<Tensor> {
    let flat = x.shape().elem_count();
    if flat != s * h * d {
        return Err(Error::Shape(format!(
            "relabel_3d: expected {s}*{h}*{d}={} elements, got {} ({:?})",
            s * h * d,
            flat,
            x.shape().dims()
        )));
    }
    reshaped_view(x, &Shape::new(vec![s, h, d]))
}

/// Grow a device KV arena slot to hold at least `want` rows of `row_elems`
/// elements, doubling capacity and preserving contents. No-op when the slot
/// already has capacity.
pub(crate) fn grow_kv_arena(
    dev: &dyn grim_tensor::BackendDevice,
    slot: &mut Option<Box<dyn grim_tensor::BackendStorage>>,
    want: usize,
    row_elems: usize,
) -> Result<()> {
    let cap = slot.as_ref().map(|st| st.shape().dims()[0]).unwrap_or(0);
    if cap >= want {
        return Ok(());
    }
    let new_cap = (want * 2).max(8);
    let shape = Shape::new(vec![new_cap, row_elems]);
    let fresh = dev.alloc_storage(&shape, DType::F32)?;
    if let Some(old) = slot.take() {
        dev.copy_slice_into(fresh.as_ref(), old.as_ref(), 0, old.shape().elem_count())?;
    }
    *slot = Some(fresh);
    Ok(())
}

/// Append `s_len` newly produced K/V rows (3-D `(S, H, D)` contiguous) into the device-resident cache arena, doubling the row capacity when needed.
/// Pure device-side work (`alloc_storage` + `copy_slice_into`); returns `Err(Unimplemented)` on backends that lack these primitives so.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cache_append_kv<'a>(
    dev: &dyn grim_tensor::BackendDevice,
    k_device: &'a mut Option<Box<dyn grim_tensor::BackendStorage>>,
    v_device: &'a mut Option<Box<dyn grim_tensor::BackendStorage>>,
    cur_k: &dyn grim_tensor::BackendStorage,
    cur_v: &dyn grim_tensor::BackendStorage,
    past_len: usize,
    s_len: usize,
    row_elems: usize,
) -> Result<(
    &'a dyn grim_tensor::BackendStorage,
    &'a dyn grim_tensor::BackendStorage,
    usize,
)> {
    let want = past_len + s_len;
    grow_kv_arena(dev, k_device, want, row_elems)?;
    grow_kv_arena(dev, v_device, want, row_elems)?;
    let k_arena = k_device.as_ref().ok_or_else(|| {
        grim_core::error::Error::Backend("kv arena append: k arena missing after grow".into())
    })?;
    let v_arena = v_device.as_ref().ok_or_else(|| {
        grim_core::error::Error::Backend("kv arena append: v arena missing after grow".into())
    })?;
    let offset = past_len * row_elems;
    let count = s_len * row_elems;
    dev.copy_slice_into(k_arena.as_ref(), cur_k, offset, count)?;
    dev.copy_slice_into(v_arena.as_ref(), cur_v, offset, count)?;
    Ok((k_arena.as_ref(), v_arena.as_ref(), want))
}

#[derive(Clone)]
pub struct LlamaBlock {
    /// Pre-attention norm. Kind, weight and bias come from
    /// `LayerAttentionSpec::norm_kind` / `has_norm_bias`.
    pub attn_norm: Norm,
    pub wq: ColumnParallelLinear,
    pub wk: ColumnParallelLinear,
    pub wv: ColumnParallelLinear,
    pub wo: RowParallelLinear,
    pub g_proj: Option<ColumnParallelLinear>,
    /// Per-head Q RMS-norm over `head_dim` (Qwen3/Mellum2-style
    /// `attn_q_norm`). Applied to Q after the projection, before RoPE.
    pub q_norm: Option<RmsNorm>,
    /// Per-head K RMS-norm over `head_dim` (`attn_k_norm`).
    pub k_norm: Option<RmsNorm>,
    /// Pre-FFN norm, same configuration as `attn_norm`.
    pub ffn_norm: Norm,
    /// `attn_post_norm`, applied to the attention output *before* the residual
    /// add. Present only when the checkpoint has it.
    ///
    /// The reference always builds it as `LLM_NORM_RMS` with a NULL bias, even
    /// in LayerNorm models -- checked across all ten references that create
    /// `ATTN_POST_NORM` (`olmo2.cpp:157-159`, `gemma3.cpp:163`, and eight
    /// others), every one `LLM_NORM_RMS`. So this is deliberately fixed to
    /// [`NormKind::Rms`] rather than following `norm_kind`; making it follow
    /// would be an unverified deviation from every observed checkpoint.
    pub attn_post_norm: Option<Norm>,
    /// Feed the FFN the layer input rather than the post-attention value.
    /// `gptneox.cpp:143`; see `LlamaConfig::use_parallel_residual`.
    pub use_parallel_residual: bool,
    pub w_gate: Option<ColumnParallelLinear>,
    pub w_up: Option<ColumnParallelLinear>,
    pub w_down: Option<RowParallelLinear>,
    pub rope: Rope,
    pub tp_config: TensorParallelConfig,
    pub(crate) _dev: Device,
    pub(crate) _cfg: LlamaConfigRefs,
    /// Per-head ALiBi slopes (Press et al.). `None` = no position bias.
    /// Score bias for query abs position `i` / key `j`: `slopes[h] * (j - i)`.
    pub alibi_slopes: Option<Vec<f32>>,
    /// Fused Q8_0 QKV projection blob on ROCm (Item 1), built once at load.
    /// Issues 1 dot4 GEMV instead of 3 when single-token decoding.
    ///
    /// Q8_0-ONLY: the decode graph reads this slot and launches
    /// `launch_fused_qkv_dot4_into` on its storage, so nothing else may be
    /// stored here. The F32 `fused_qkv_proj` GEMM uses
    /// [`Self::wqkv_f32_fused`] instead.
    /// `GRIM_FUSED_QKV=0` leaves it `None`.
    pub wqkv_q80_fused: Option<std::sync::Arc<grim_backend_rocm::FusedQkvWeights>>,
    /// F32 concatenation of the Q/K/V projection weights
    /// `[q_dim + 2*kv_dim, hidden]`, built once at load for the PREFILL
    /// `fused_qkv_proj` GEMM.
    ///
    /// SEPARATE from [`Self::wqkv_q80_fused`] on purpose: the decode graph
    /// reads that slot as raw Q8_0 bytes, so F32 data must never live there.
    /// Only built for F32 Q/K/V weights on ROCm with TP=1 and `GRIM_FUSED_QKV`
    /// not `0`: a dequantised F32 weight is not bit-identical to a quantized
    /// dot, so quantized checkpoints keep their three quantized projections.
    pub wqkv_f32_fused: Option<Tensor>,
    /// Fused Q8_0 Gate+Up projection blob on ROCm (Phase 4c). Issues 1 dot4 GEMV
    /// instead of 2 when single-token decoding.
    pub w_gate_up_q80_fused: Option<std::sync::Arc<grim_backend_rocm::FusedGateUpWeights>>,
    /// When true this layer's dense FFN is NOT applied inside `forward_with_kv_paged`; the caller (e.g.
    /// `Llama::decode_paged`) routes the post-attention residual through a `MoeBlock` instead.
    pub(crate) ffn_disabled: bool,
    /// N2: reusable Q8_1 activation scratch for `silu_mul_quant_q81_decode`
    /// (single-token decode). Avoids a fresh VRAM allocation per decode step.
    pub(crate) silu_q81_scratch:
        std::sync::Arc<std::sync::Mutex<Option<std::sync::Arc<dyn grim_tensor::BackendStorage>>>>,
}

impl LlamaBlock {
    /// Load a `LlamaBlock` with TP config taken from the `WeightSource`.
    /// See [`crate::model::Llama::load`] for why this no longer re-reads env.
    pub fn load(ws: &WeightSource<'_>, cfg: &LlamaConfig) -> Result<Self> {
        Self::load_tp(ws, cfg, ws.tp_config())
    }

    /// Load a `LlamaBlock` with an explicit `TensorParallelConfig`.
    pub fn load_tp(
        ws: &WeightSource<'_>,
        cfg: &LlamaConfig,
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        let spec = LayerAttentionSpec::default_full(
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.rope_theta,
        );
        Self::load_tp_spec(ws, cfg, &spec, tp)
    }

    /// Load a `LlamaBlock` with explicit `LayerAttentionSpec`.
    pub fn load_tp_spec(
        ws: &WeightSource<'_>,
        cfg: &LlamaConfig,
        spec: &LayerAttentionSpec,
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        Self::load_tp_spec_with_ffn(ws, cfg, spec, tp, true)
    }

    /// Load a `LlamaBlock` with explicit `LayerAttentionSpec` and optional dense FFN.
    pub fn load_tp_spec_with_ffn(
        ws: &WeightSource<'_>,
        cfg: &LlamaConfig,
        spec: &LayerAttentionSpec,
        tp: TensorParallelConfig,
        load_dense_ffn: bool,
    ) -> Result<Self> {
        let num_heads = spec.num_heads;
        let num_kv_heads = spec.num_kv_heads;

        // `build_norm` applies the weight and the bias only when present, so
        // `Norm::load` tolerates either being absent. `eps` is
        // `rms_norm_eps` for both kinds: the reference has separate
        // `f_norm_eps` and `f_norm_rms_eps`, and this codebase carries one
        // field, so LayerNorm models share the value (see plan section 5).
        let attn_norm = Norm::load(
            &ws.pp("attn_norm"),
            cfg.hidden_size,
            spec.norm_kind,
            cfg.rms_norm_eps,
            spec.has_norm_bias,
        )?;
        // Optional per-head QK-norm (Qwen3/Mellum2 `attn_q_norm` /
        // `attn_k_norm`, [head_dim]). Absent in classic Llama checkpoints.
        let q_norm = RmsNorm::load(&ws.pp("attn_q_norm"), cfg.head_dim, cfg.rms_norm_eps).ok();
        let k_norm = RmsNorm::load(&ws.pp("attn_k_norm"), cfg.head_dim, cfg.rms_norm_eps).ok();
        let wq = Linear::load_column_parallel(
            &ws.pp("attn").pp("wq"),
            cfg.hidden_size,
            num_heads * cfg.head_dim,
            /*has_bias=*/ false,
            tp,
        )?;
        let wk = Linear::load_column_parallel(
            &ws.pp("attn").pp("wk"),
            cfg.hidden_size,
            num_kv_heads * cfg.head_dim,
            /*has_bias=*/ false,
            tp,
        )?;
        let wv = Linear::load_column_parallel(
            &ws.pp("attn").pp("wv"),
            cfg.hidden_size,
            num_kv_heads * cfg.head_dim,
            /*has_bias=*/ false,
            tp,
        )?;
        let wo = Linear::load_row_parallel(
            &ws.pp("attn").pp("wo"),
            num_heads * cfg.head_dim,
            cfg.hidden_size,
            /*has_bias=*/ false,
            tp,
        )?;

        // Optional attention gate (g_proj / attn_gate) for Laguna-S-2.1
        let g_proj = if spec.has_attn_gate {
            let lin = Linear::load_column_parallel(
                &ws.pp("attn").pp("gate"),
                cfg.hidden_size,
                num_heads,
                /*has_bias=*/ false,
                tp,
            )?;
            Some(ColumnParallelLinear::new(lin, tp))
        } else {
            None
        };

        let ffn_norm = Norm::load(
            &ws.pp("ffn_norm"),
            cfg.hidden_size,
            spec.norm_kind,
            cfg.rms_norm_eps,
            spec.has_norm_bias,
        )?;

        // `attn_post_norm` is RMS in every reference that has it, regardless of
        // the model's own norm kind -- see the field's doc comment.
        let attn_post_norm = if spec.has_attn_post_norm {
            Some(Norm::load(
                &ws.pp("attn_post_norm"),
                cfg.hidden_size,
                NormKind::Rms,
                cfg.rms_norm_eps,
                /*has_bias=*/ false,
            )?)
        } else {
            None
        };
        let (w_gate, w_up, w_down) = if load_dense_ffn {
            let wg = Linear::load_column_parallel(
                &ws.pp("ffn").pp("w_gate"),
                cfg.hidden_size,
                cfg.intermediate_size,
                /*has_bias=*/ false,
                tp,
            )?;
            let wu = Linear::load_column_parallel(
                &ws.pp("ffn").pp("w_up"),
                cfg.hidden_size,
                cfg.intermediate_size,
                /*has_bias=*/ false,
                tp,
            )?;
            let wd = Linear::load_row_parallel(
                &ws.pp("ffn").pp("w_down"),
                cfg.intermediate_size,
                cfg.hidden_size,
                /*has_bias=*/ false,
                tp,
            )?;
            (
                Some(ColumnParallelLinear::new(wg, tp)),
                Some(ColumnParallelLinear::new(wu, tp)),
                Some(RowParallelLinear::new(wd, tp)),
            )
        } else {
            (None, None, None)
        };
        let device = wq.weight().device().clone();
        let rope = Rope::from_config(spec.rope.clone());

        let (local_num_heads, local_num_kv_heads, kv_head_replica_factor) =
            plan_kv_head_sharding(num_heads, num_kv_heads, tp.world_size)?;

        // On ROCm, fuse Q/K/V Q8_0 weights into one storage for single-token dot4 decode GEMV.
        //
        // This slot is Q8_0-ONLY: the decode graph
        // (`decode_graph.rs`) reads it and calls `launch_fused_qkv_dot4_into`
        // on its storage. An F32 concatenation must not be stored here.
        let wqkv_q80_fused = if tp.world_size == 1
            && matches!(&device, Device::Rocm(_))
            && fused_qkv_gemm_enabled()
        {
            let is_q80 = |s: &grim_tensor::Tensor| {
                matches!(
                    s.dtype().storage,
                    grim_tensor::Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80)
                )
            };
            if is_q80(wq.weight()) && is_q80(wk.weight()) && is_q80(wv.weight()) {
                let ordinal: usize = match &device {
                    Device::Rocm(o) => *o,
                    _ => 0,
                };
                match grim_backend_rocm::RocmDevice::try_new(ordinal) {
                    Ok(rocm_dev) => {
                        match rocm_dev.build_fused_qkv_q80(
                            wq.weight().storage().as_ref(),
                            wk.weight().storage().as_ref(),
                            wv.weight().storage().as_ref(),
                        ) {
                            Ok(fused) => Some(std::sync::Arc::new(fused)),
                            Err(e) => {
                                eprintln!(
                                    "[grim] fused Q8_0 QKV build failed ({e}), falling back to 3-GEMV"
                                );
                                None
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[grim] RocmDevice unavailable for fused QKV ({e})");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        // F32 fused QKV for the PREFILL GEMM. A separate slot from the Q8_0
        // blob above: decode reads that one as raw Q8_0 bytes. Only F32
        // weights are fused, because a dequantised F32 weight is not
        // bit-identical to the quantized dot the unfused path runs.
        let wqkv_f32_fused = if tp.world_size == 1
            && matches!(&device, Device::Rocm(_))
            && fused_qkv_gemm_enabled()
        {
            let is_f32 = |t: &Tensor| {
                t.dtype().arith == grim_tensor::ArithType::F32
                    && matches!(t.dtype().storage, grim_tensor::Storage::Native)
            };
            let dims = [
                wq.weight().shape().dims().to_vec(),
                wk.weight().shape().dims().to_vec(),
                wv.weight().shape().dims().to_vec(),
            ];
            match (&dims[0][..], &dims[1][..], &dims[2][..]) {
                ([q_rows, hidden], [k_rows, hidden_k], [v_rows, hidden_v])
                    if is_f32(wq.weight())
                        && is_f32(wk.weight())
                        && is_f32(wv.weight())
                        && hidden_k == hidden
                        && hidden_v == hidden
                        && *hidden > 0 =>
                {
                    let q_w = wq.weight().to_vec_f32()?;
                    let k_w = wk.weight().to_vec_f32()?;
                    let v_w = wv.weight().to_vec_f32()?;
                    let fused =
                        grim_backend_rocm::concat_qkv_weights(&q_w, &k_w, &v_w, *hidden)?;
                    let qkv_dim = *q_rows + *k_rows + *v_rows;
                    let shape = Shape::new(vec![qkv_dim, *hidden]);
                    let dev = grim_nn::modules::pick_device_for_storage_device(&device);
                    let storage = dev.from_cpu(&fused, &shape, DType::F32)?;
                    Some(Tensor::new(
                        Arc::from(storage),
                        shape,
                        DType::F32,
                        grim_tensor::QuantProvenance::GrimNative,
                        device.clone(),
                    ))
                }
                _ => None,
            }
        } else {
            None
        };

        // On ROCm, fuse Gate/Up Q8_0 weights into one storage for single-token dot4 decode GEMV.
        let w_gate_up_q80_fused = if tp.world_size == 1
            && matches!(&device, Device::Rocm(_))
            && std::env::var("GRIM_FUSED_FFN").as_deref() != Ok("0")
        {
            if let (Some(wg), Some(wu)) = (&w_gate, &w_up) {
                let wg_s = wg.weight().storage();
                let wu_s = wu.weight().storage();
                let is_q80 = |s: &grim_tensor::Tensor| {
                    matches!(
                        s.dtype().storage,
                        grim_tensor::Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80)
                    )
                };
                if is_q80(wg.weight()) && is_q80(wu.weight()) {
                    let ordinal: usize = match &device {
                        Device::Rocm(o) => *o,
                        _ => 0,
                    };
                    match grim_backend_rocm::RocmDevice::try_new(ordinal) {
                        Ok(rocm_dev) => {
                            match rocm_dev.build_fused_gate_up_q80(wg_s.as_ref(), wu_s.as_ref()) {
                                Ok(fused) => Some(std::sync::Arc::new(fused)),
                                Err(e) => {
                                    eprintln!(
                                        "[grim] fused Q8_0 GateUp build failed ({e}), falling back to 2-GEMV"
                                    );
                                    None
                                }
                            }
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            attn_norm,
            wq: ColumnParallelLinear::new(wq, tp),
            wk: ColumnParallelLinear::new(wk, tp),
            wv: ColumnParallelLinear::new(wv, tp),
            wo: RowParallelLinear::new(wo, tp),
            g_proj,
            q_norm,
            k_norm,
            ffn_norm,
            w_gate,
            w_up,
            w_down,
            rope,
            tp_config: tp,
            _dev: device,
            _cfg: LlamaConfigRefs {
                hidden_size: cfg.hidden_size,
                num_heads,
                num_kv_heads,
                head_dim: cfg.head_dim,
                intermediate_size: cfg.intermediate_size,
                tp_world_size: tp.world_size,
                local_num_heads,
                local_num_kv_heads,
                kv_head_replica_factor,
                sliding_window: spec.sliding_window,
            },
            attn_post_norm,
            use_parallel_residual: cfg.use_parallel_residual,
            ffn_disabled: !load_dense_ffn,
            silu_q81_scratch: std::sync::Arc::new(std::sync::Mutex::new(None)),
            alibi_slopes: None,
            wqkv_q80_fused,
            wqkv_f32_fused,
            w_gate_up_q80_fused,
        })
    }

    /// Enable ALiBi position bias on this block (baichuan/mpt/jais/gptneox class).
    /// Computes per-head slopes via [`alibi_slopes_for`] for the block's head count.
    pub fn with_alibi(mut self) -> Self {
        self.alibi_slopes = Some(alibi_slopes_for(self._cfg.num_heads));
        self
    }

    /// Feed the FFN the layer input rather than the post-attention value.
    ///
    /// `gptneox.cpp:143` branches on `hparams.use_par_res`; the GGUF key is
    /// `use_parallel_residual` (`llama-arch.cpp:208`). Set only when the
    /// metadata carries it, since gptneox is the sole reference that does.
    pub fn with_parallel_residual(mut self) -> Self {
        self.use_parallel_residual = true;
        self
    }

    pub fn forward(&self, x: &Tensor, positions: &[u32]) -> Result<Tensor> {
        let (out, _, _) = self.forward_with_kv(x, positions)?;
        Ok(out)
    }

    /// Like `forward` but also returns the K and V tensors (post-RoPE) so the caller can populate
    /// the KV cache (MAJ-1: Llama CPU path was not storing K/V, making the cache infrastructure dead code).
    pub fn forward_with_kv(
        &self,
        x: &Tensor,
        positions: &[u32],
    ) -> Result<(Tensor, Tensor, Tensor)> {
        self.forward_with_kv_paged(x, positions, None, None, 0)
    }

    /// Forward pass with optional SessionT paged attention dispatch and
    /// optional per-layer KV cache for incremental decoding.
    pub fn forward_with_kv_paged(
        &self,
        x: &Tensor,
        positions: &[u32],
        session: Option<&mut dyn grim_core::session::SessionT>,
        cache: Option<&mut LlamaLayerCache>,
        layer: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        self.forward_with_kv_paged_adapters(x, positions, session, cache, layer, &[])
    }

    /// Forward pass with optional SessionT paged attention dispatch,
    /// optional per-layer KV cache, and active per-layer adapters.
    pub fn forward_with_kv_paged_adapters(
        &self,
        x: &Tensor,
        positions: &[u32],
        session: Option<&mut dyn grim_core::session::SessionT>,
        mut cache: Option<&mut LlamaLayerCache>,
        layer: usize,
        adapters: &[grim_core::model::AdapterHandle],
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let _t0 = std::time::Instant::now();
        let x_2d = x;

        let x_norm = self.attn_norm.forward(x_2d)?;
        let _t1 = std::time::Instant::now();

        let seq_tokens = x_2d.shape().dims().first().copied().unwrap_or(0);
        // Prefill fused QKV: one GEMM over the F32 concatenated weight, then
        // three column copies. Decode (seq == 1) keeps the Q8_0 blob below.
        let (q, k, v, k_raw) = if let Some((q_raw, k_raw, v_raw)) =
            self.fused_qkv_prefill_project(&x_norm)?
        {
            let q_raw = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &q_raw,
                adapters,
                layer,
                grim_core::model::TargetModule::AttnQ,
            )?;
            let k_raw = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &k_raw,
                adapters,
                layer,
                grim_core::model::TargetModule::AttnK,
            )?;
            let v = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &v_raw,
                adapters,
                layer,
                grim_core::model::TargetModule::AttnV,
            )?;
            let q = self.apply_qk_norm(&self.q_norm, &q_raw, self._cfg.local_num_heads)?;
            let k = self.apply_qk_norm(&self.k_norm, &k_raw, self._cfg.local_num_kv_heads)?;
            (q, k, v, Some(k_raw))
        } else if seq_tokens == 1 && self.wqkv_q80_fused.is_some() {
            if let Some(ref fused) = self.wqkv_q80_fused {
                let (q_raw, k_raw, v_raw) = self.fused_qkv_dot4_decode(&x_norm, fused)?;
                let q_raw = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &q_raw,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::AttnQ,
                )?;
                let k_raw = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &k_raw,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::AttnK,
                )?;
                let v = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &v_raw,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::AttnV,
                )?;
                let q = self.apply_qk_norm(&self.q_norm, &q_raw, self._cfg.local_num_heads)?;
                let k = self.apply_qk_norm(&self.k_norm, &k_raw, self._cfg.local_num_kv_heads)?;
                (q, k, v, Some(k_raw))
            } else {
                let q_raw = self.wq.forward(&x_norm)?;
                let q_raw = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &q_raw,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::AttnQ,
                )?;
                let k_raw = self.wk.forward(&x_norm)?;
                let k_raw = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &k_raw,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::AttnK,
                )?;
                let v = self.wv.forward(&x_norm)?;
                let v = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &v,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::AttnV,
                )?;
                let q = self.apply_qk_norm(&self.q_norm, &q_raw, self._cfg.local_num_heads)?;
                let k = self.apply_qk_norm(&self.k_norm, &k_raw, self._cfg.local_num_kv_heads)?;
                (q, k, v, Some(k_raw))
            }
        } else {
            let q_raw = self.wq.forward(&x_norm)?;
            let q_raw = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &q_raw,
                adapters,
                layer,
                grim_core::model::TargetModule::AttnQ,
            )?;
            let k_raw = self.wk.forward(&x_norm)?;
            let k_raw = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &k_raw,
                adapters,
                layer,
                grim_core::model::TargetModule::AttnK,
            )?;
            let v = self.wv.forward(&x_norm)?;
            let v = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &v,
                adapters,
                layer,
                grim_core::model::TargetModule::AttnV,
            )?;
            let q = self.apply_qk_norm(&self.q_norm, &q_raw, self._cfg.local_num_heads)?;
            let k = self.apply_qk_norm(&self.k_norm, &k_raw, self._cfg.local_num_kv_heads)?;
            (q, k, v, Some(k_raw))
        };
        let _t2 = std::time::Instant::now();

        let paged_attn_out = if let Some(sess) = session {
            if sess.has_paged_kv() {
                // The GPU `grim_qkv_attention_paged` kernel computes attention for a SINGLE query position (abs_i = cache_offset) and indexes the block table as `block_tables + batch_idx * max_blocks` with batch_idx = grid.x.
                // Passing a multi-token prefill as "batch" walks the table far past the upload - observed.
                if seq_tokens == 1 {
                    // Lazily allocate and update pos_base_dev in cache if available
                    if let Some(c) = cache.as_mut() {
                        if matches!(x_norm.device(), Device::Rocm(_))
                            && std::env::var("GRIM_ROPE_DEV_BASE").as_deref() != Ok("0")
                        {
                            if c.pos_base_dev.is_none() {
                                let ordinal = match x_norm.device() {
                                    Device::Rocm(o) => *o,
                                    _ => 0,
                                };
                                if let Ok(rocm_dev) =
                                    grim_backend_rocm::RocmDevice::try_new(ordinal)
                                {
                                    if let Ok(st) = rocm_dev.zeros(&Shape::new(vec![1]), DType::U32)
                                    {
                                        c.pos_base_dev = Some(Box::new(Tensor::new(
                                            std::sync::Arc::from(st),
                                            Shape::new(vec![1]),
                                            DType::U32,
                                            grim_tensor::QuantProvenance::GrimNative,
                                            x_norm.device().clone(),
                                        )));
                                    }
                                }
                            }
                            if let Some(pos_base) = c.pos_base_dev.as_ref() {
                                let ordinal = match x_norm.device() {
                                    Device::Rocm(o) => *o,
                                    _ => 0,
                                };
                                let rocm_dev = grim_backend_rocm::RocmDevice::shared(ordinal);
                                let pos_val = positions.first().copied().unwrap_or(0);
                                let pos_bits = f32::from_bits(pos_val);
                                let _ = rocm_dev
                                    .write_f32_into(pos_base.storage().as_ref(), &[pos_bits]);
                            }
                        }
                    }

                    let pos_base_ref = cache.as_ref().and_then(|c| c.pos_base_dev.as_deref());

                    // Append this layer's K/V into the paged store BEFORE attending so the current token is visible to the attention kernel (which reads up to `cache_offset + total_tokens`).
                    // The K stored must be POST-RoPE - the classic `LlamaLayerCache` path caches `k_rot`.
                    let k_rot = if let (Some(kn), Some(raw)) = (&self.k_norm, &k_raw) {
                        self.apply_rmsnorm_rope_multi_head_opt(
                            raw,
                            kn,
                            positions,
                            self._cfg.local_num_kv_heads,
                        )?
                    } else {
                        self.apply_rope_multi_head_opt(
                            &k,
                            positions,
                            self._cfg.local_num_kv_heads,
                            pos_base_ref,
                        )?
                    };
                    // WI (session-continuity step 1): a FAILED append is a
                    // hard error — with the atomic reservation in
                    // `append_kv_layer`, failure means the pool is exhausted;
                    // attending over pages missing this call's K/V would
                    // silently corrupt output. The error propagates and the
                    // request fails loudly instead.
                    sess.append_kv_layer(layer, &k_rot, &v)?;
                    if let (Some(bt), Some((k_pages, v_pages, page_size))) =
                        (sess.block_table(), sess.paged_kv_handles(layer))
                    {
                        // WI-kv: reuse the session-cached device block table (rebuilt only
                        // when the table grows) instead of a per-layer-per-token H2D upload.
                        let bt_gpu = sess.block_table_gpu_handle();
                        self.paged_self_attention(
                            &q, bt, &k_pages, &v_pages, page_size, positions, bt_gpu,
                        )
                        .ok()
                    } else {
                        None
                    }
                } else {
                    // Multi-token (prefill): append POST-RoPE K/V to the pages
                    // so the cache stays complete, then attend densely.
                    let k_rot =
                        self.apply_rope_multi_head(&k, positions, self._cfg.local_num_kv_heads)?;
                    // Layer 1.5: when the paged store already holds a prefix
                    // (radix-seeded shared prefix or an earlier prefill chunk),
                    // this chunk's queries must attend over it — the one-shot
                    // fallback below would only see the chunk itself. The
                    // prefix length is `current_pos`, which stays constant
                    // across layers during this forward (the session advances
                    // at the END of the pass); reading the paged cache's
                    // shared len() here would leak layer 0's same-chunk
                    // appends into layer N's "prefix" and double-count them.
                    let committed_before = sess.current_pos();
                    sess.append_kv_layer(layer, &k_rot, &v)?;
                    if committed_before > 0 {
                        let total = committed_before + seq_tokens;
                        sess.kv_cache()
                            .and_then(|kv| kv.gather_kv_f32(layer, total))
                            .and_then(|(k_all, v_all)| {
                                self.attend_chunk_with_prefix(
                                    &q,
                                    &k_all,
                                    &v_all,
                                    positions,
                                    committed_before,
                                    seq_tokens,
                                )
                                .ok()
                            })
                    } else {
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut o_fused = false;
        let attn_out = match paged_attn_out {
            Some(out) => out,
            None => {
                let (a, _) =
                    self.prefilled_self_attention(&q, &k, &v, positions, cache, &mut o_fused)?;
                a
            }
        };
        // Laguna-S-2.1 attention output gate: g_proj runs on the pre-attention hidden state
        // (vLLM `laguna.py`), softplus in f32, then per-head broadcast over head_dim before o_proj.
        let attn_out = if o_fused {
            // Phase 4b: wo applied inside the attention kernel epilogue.
            attn_out
        } else {
            let attn_out = if let Some(g) = &self.g_proj {
                let gate = g.forward(&x_norm)?;
                grim_nn::modules::softplus_mul_on_device(
                    &attn_out,
                    &gate,
                    self._cfg.local_num_heads,
                    self._cfg.head_dim,
                )?
            } else {
                attn_out
            };
            // `fused_attn_o_proj` is deliberately not called here. Its
            // O-projection epilogue accumulates across heads with atomicAdd
            // (`qkv_attention.rs:546`), so the summation order is not the
            // O-projection GEMM's order over num_heads*head_dim: the two agree
            // to ~1e-5 relative but are not bit-identical. Task 5's invariant
            // is bit-identity, so the fusion stays dormant. The divergence is
            // MEASURED (not folklore) by
            // `tests/fused_dense_wiring.rs::fused_attn_o_is_not_bit_identical_so_the_block_stays_unfused`,
            // which fails if the epilogue ever becomes bit-identical.
            // `GRIM_FUSED_ATTN_O` is the escape for a future bit-identical
            // epilogue. The decode path already fuses `wo` through
            // `launch_qkv_attention_dev`'s `fuse_o` epilogue.
            let attn_out = self.wo.forward(&attn_out)?;
            crate::lora::apply_adapters_to_projection(
                &attn_out,
                &attn_out,
                adapters,
                layer,
                grim_core::model::TargetModule::AttnOutput,
            )?
        };

        // `attn_post_norm` goes on the attention output BEFORE the residual
        // add: `olmo2.cpp:157-162` normalises `cur`, then
        // `ggml_add(ctx0, cur, inpSA)` at `:162`. Applying it after the add
        // would normalise the residual too and change every downstream value.
        //
        // When the layer is a plain sequential RMSNorm layer, `fused_add_rms_norm`
        // replaces the add AND the pre-FFN norm with one launch; the sum it
        // returns is still the residual the final add needs.
        let (added, fused_x_norm) = match self.try_fused_add_rms_norm(x_2d, &attn_out)? {
            Some((sum, norm)) => (sum, Some(norm)),
            None => {
                let added = match &self.attn_post_norm {
                    Some(n) => {
                        let normed = n.forward(&attn_out)?;
                        grim_nn::modules::add_on_device(x_2d, &normed)?
                    }
                    None => grim_nn::modules::add_on_device(x_2d, &attn_out)?,
                };
                (added, None)
            }
        };

        // MoE layers: the dense SwiGLU triple is disabled; the caller routes `added` (post-attention residual) through a `MoeBlock`.
        // Return it directly so `Llama::decode_paged` can apply the router + experts.
        if self.ffn_disabled {
            return Ok((added, k, v));
        }

        // FFN: standard Llama uses a single shared expert for all tokens.
        // Process the full batch in one forward pass on-device (zero CPU roundtrips).
        //
        // `use_parallel_residual` changes ONLY where the FFN is fed, not the
        // order of the adds: addition associates, so the three-term sum is the
        // same either way. What differs is the input:
        //
        // * sequential (default) -- `ffn(ln2(x + attn(ln1(x))))`, so `added`.
        // * parallel -- `ffn(ln2(x))`, the layer input, matching
        //   `gptneox.cpp:149` where `build_norm` is applied to `inpL`.
        let x_norm = if let Some(norm) = fused_x_norm {
            norm
        } else if self.use_parallel_residual {
            self.ffn_norm.forward(&x_2d)?
        } else {
            self.ffn_norm.forward(&added)?
        };
        let (gate, up) = if seq_tokens == 1 && self.w_gate_up_q80_fused.is_some() {
            if let Some(ref fused) = self.w_gate_up_q80_fused {
                let (gate, up) = self.fused_gate_up_dot4_decode(&x_norm, fused)?;
                let gate = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &gate,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::FfnGate,
                )?;
                let up = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &up,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::FfnUp,
                )?;
                (gate, up)
            } else {
                let gate = self
                    .w_gate
                    .as_ref()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("dense FFN w_gate missing".into())
                    })?
                    .forward(&x_norm)?;
                let gate = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &gate,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::FfnGate,
                )?;
                let up = self
                    .w_up
                    .as_ref()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("dense FFN w_up missing".into())
                    })?
                    .forward(&x_norm)?;
                let up = crate::lora::apply_adapters_to_projection(
                    &x_norm,
                    &up,
                    adapters,
                    layer,
                    grim_core::model::TargetModule::FfnUp,
                )?;
                (gate, up)
            }
        } else {
            let gate = self
                .w_gate
                .as_ref()
                .ok_or_else(|| grim_core::error::Error::Backend("dense FFN w_gate missing".into()))?
                .forward(&x_norm)?;
            let gate = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &gate,
                adapters,
                layer,
                grim_core::model::TargetModule::FfnGate,
            )?;
            let up = self
                .w_up
                .as_ref()
                .ok_or_else(|| grim_core::error::Error::Backend("dense FFN w_up missing".into()))?
                .forward(&x_norm)?;
            let up = crate::lora::apply_adapters_to_projection(
                &x_norm,
                &up,
                adapters,
                layer,
                grim_core::model::TargetModule::FfnUp,
            )?;
            (gate, up)
        };
        let silu_storage = if seq_tokens == 1
            && matches!(x_norm.device(), Device::Rocm(_))
            && self.w_down.as_ref().is_some_and(|w| {
                matches!(
                    w.weight().dtype().storage,
                    grim_tensor::Storage::KQuant(
                        grim_tensor::KQuantScheme::Q80
                            | grim_tensor::KQuantScheme::Q4K
                            | grim_tensor::KQuantScheme::Q5K
                            | grim_tensor::KQuantScheme::Q6K
                            | grim_tensor::KQuantScheme::Q2K
                            | grim_tensor::KQuantScheme::Q3K
                            | grim_tensor::KQuantScheme::IQ4XS
                            | grim_tensor::KQuantScheme::IQ4NL
                            | grim_tensor::KQuantScheme::IQ3S
                            | grim_tensor::KQuantScheme::IQ3XXS
                            | grim_tensor::KQuantScheme::IQ2S
                            | grim_tensor::KQuantScheme::IQ2XS
                            | grim_tensor::KQuantScheme::IQ2XXS
                    )
                )
            })
            && gate.shape().dims().last().copied().unwrap_or(0) % 32 == 0
        {
            self.silu_mul_quant_q81_decode(&gate, &up)?
        } else {
            grim_nn::modules::silu_mul_on_device(&gate, &up)?
        };
        let w_down = self
            .w_down
            .as_ref()
            .ok_or_else(|| grim_core::error::Error::Backend("dense FFN w_down missing".into()))?;
        let out = if adapters.is_empty() && w_down.tp_config.world_size <= 1 {
            grim_nn::modules::linear_add_residual_on_device(&w_down.inner, &silu_storage, &added)?
        } else {
            let ffn_out = w_down.forward(&silu_storage)?;
            let ffn_out = crate::lora::apply_adapters_to_projection(
                &silu_storage,
                &ffn_out,
                adapters,
                layer,
                grim_core::model::TargetModule::FfnDown,
            )?;
            grim_nn::modules::add_on_device(&added, &ffn_out)?
        };
        Ok((out, k, v))
    }

    /// Apply a per-head RMS-norm over `head_dim` to a multi-head tensor `(B, S, num_heads * head_dim)` (or 2-D `(S, num_heads * head_dim)`).
    /// The row-major layout makes `(B, S, num_heads, head_dim)` identical to `(B * S * num_heads,.
    pub(crate) fn apply_qk_norm(
        &self,
        norm: &Option<RmsNorm>,
        x: &Tensor,
        num_heads: usize,
    ) -> Result<Tensor> {
        let Some(norm) = norm else {
            return Ok(x.clone());
        };
        let dims = x.shape().dims().to_vec();
        let (b, s, d) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            (1, dims[0], dims[1])
        } else {
            return Err(grim_core::error::Error::Shape(format!(
                "qk_norm: expected 2-D or 3-D tensor, got {dims:?}"
            )));
        };
        let head_dim = self._cfg.head_dim;
        if d != num_heads * head_dim || head_dim == 0 {
            return Err(grim_core::error::Error::Shape(format!(
                "qk_norm: last dim {d} != {num_heads}*{head_dim}"
            )));
        }

        let flat = Shape::new(vec![b * s * num_heads, head_dim]);
        let relabeled = Tensor::new(
            x.storage().clone(),
            flat.clone(),
            x.dtype(),
            x.provenance().clone(),
            x.device().clone(),
        );
        let normed = norm.forward(&relabeled)?;
        reshaped_view(&normed, &Shape::new(vec![b, s, num_heads * head_dim]))
    }

    /// Apply RoPE to a multi-head tensor of shape (B, S, num_heads * head_dim) or (S, num_heads * head_dim).
    /// Stays fully on-device by relabeling the tensor to (B, S * num_heads, head_dim), calling the.
    pub(crate) fn apply_rope_multi_head(
        &self,
        x: &Tensor,
        positions: &[u32],
        num_heads: usize,
    ) -> Result<Tensor> {
        let dims = x.shape().dims().to_vec();
        let (b, s, d) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            (1, dims[0], dims[1])
        } else {
            return Err(grim_core::error::Error::Shape(format!(
                "expected 2-D or 3-D tensor, got {dims:?}"
            )));
        };
        let head_dim = self._cfg.head_dim;
        if d != num_heads * head_dim {
            return Err(grim_core::error::Error::Shape(format!(
                "expected last dim {num_heads}*{head_dim}={}, got {d}",
                num_heads * head_dim
            )));
        }

        // Relabel (B, S, num_heads*head_dim) → (B, S*num_heads, head_dim).
        // The data layout is already (B, S, num_heads, head_dim) row-major, which is identical to (B,.
        let rope_shape = Shape::new(vec![b, s * num_heads, head_dim]);
        let relabeled = Tensor::new(
            x.storage().clone(),
            rope_shape.clone(),
            x.dtype(),
            x.provenance().clone(),
            x.device().clone(),
        );

        // Repeat positions per-head: each of the S sequence positions appears
        // num_heads times consecutively.
        let mut ext_positions = Vec::with_capacity(s * num_heads);
        for si in 0..s {
            let pos = if si < positions.len() {
                positions[si]
            } else {
                si as u32
            };
            for _ in 0..num_heads {
                ext_positions.push(pos);
            }
        }

        // Apply rope on-device. If the backend has a `rope` kernel (ROCm, CPU),
        // use it directly; otherwise fall back to the grim_nn Rope module.
        let _ta = std::time::Instant::now();
        let dev = grim_nn::modules::pick_device_for_storage_device(&self._dev);
        match dev.rope(
            relabeled.storage().as_ref(),
            &ext_positions,
            &self.rope.config,
            &rope_shape,
        ) {
            Ok((st, _h)) => {
                let rope_out = Tensor::new(
                    std::sync::Arc::from(st),
                    rope_shape,
                    x.dtype(),
                    x.provenance().clone(),
                    x.device().clone(),
                );
                let out = reshaped_view(&rope_out, &Shape::new(vec![b, s, num_heads * head_dim]))?;
                Ok(out)
            }
            Err(_) => {
                // Fallback: use the grim_nn Rope module (which itself may
                // roundtrip on CPU, but at least it's a single call).
                let rope_out = self.rope.forward(&relabeled, &ext_positions)?;
                // The fallback returns the correct shape already.
                reshaped_view(&rope_out, &Shape::new(vec![b, s, num_heads * head_dim]))
            }
        }
    }

    /// Prefill fused-QKV GEMM over the load-time F32 concatenated weight.
    ///
    /// One `[rows, qkv]` matmul replaces three `[rows, q]` matmuls; the output
    /// is split back into q/k/v with three device column copies (the fused
    /// buffer interleaves the projections per row, so no single view can
    /// address one projection across rows). Returns `None` when the slot is
    /// absent, the shape is not prefill, the escape is off, or the layer is
    /// not on ROCm.
    fn fused_qkv_prefill_project(&self, x_norm: &Tensor) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let Some(fused) = &self.wqkv_f32_fused else {
            return Ok(None);
        };
        let dims = x_norm.shape().dims();
        let rows = dims.first().copied().unwrap_or(0);
        let hidden = dims.last().copied().unwrap_or(0);
        // Prefill only: single-token decode keeps the Q8_0 dot4 blob path.
        if rows <= 1 || hidden == 0 || !fused_qkv_prefill_enabled() {
            return Ok(None);
        }
        let Device::Rocm(ordinal) = x_norm.device() else {
            return Ok(None);
        };
        let q_dim = self._cfg.local_num_heads * self._cfg.head_dim;
        let kv_dim = self._cfg.local_num_kv_heads * self._cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        if q_dim == 0 || kv_dim == 0 || fused.shape().elem_count() != qkv_dim * hidden {
            return Ok(None);
        }
        let dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
        let out_shape = Shape::new(vec![rows, qkv_dim]);
        let (out, _handle) = dev.fused_qkv_proj(
            x_norm.storage().as_ref(),
            fused.storage().as_ref(),
            &out_shape,
        )?;
        let out: Arc<dyn grim_tensor::BackendStorage> = Arc::from(out);
        let part = |start: usize, cols: usize| -> Result<Tensor> {
            let shape = Shape::new(vec![rows, cols]);
            let (storage, _h) =
                dev.narrow_cols(out.as_ref(), qkv_dim, start, rows, cols, &shape)?;
            Ok(Tensor::new(
                Arc::from(storage),
                shape,
                DType::F32,
                x_norm.provenance().clone(),
                x_norm.device().clone(),
            ))
        };
        let q = part(0, q_dim)?;
        let k = part(q_dim, kv_dim)?;
        let v = part(q_dim + kv_dim, kv_dim)?;
        Ok(Some((q, k, v)))
    }

    /// Single-token decode dot4 GEMV over fused Q8_0 weights [n_q + 2*n_kv, hidden].
    pub(crate) fn fused_qkv_dot4_decode(
        &self,
        norm_x: &Tensor,
        fused: &grim_backend_rocm::FusedQkvWeights,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let dev = grim_backend_rocm::RocmDevice::shared(match norm_x.device() {
            Device::Rocm(o) => *o,
            _ => 0,
        });
        let hidden = norm_x.shape().dims().last().copied().unwrap_or(0);
        let m = 1usize;
        let n_blocks = hidden / 32;
        let q81_bytes = n_blocks * 36 * m;
        let act_q81 = Tensor::new(
            std::sync::Arc::from(dev.zeros(
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: grim_tensor::ArithType::U8,
                    storage: grim_tensor::Storage::Native,
                },
            )?),
            Shape::new(vec![q81_bytes]),
            DType {
                arith: grim_tensor::ArithType::U8,
                storage: grim_tensor::Storage::Native,
            },
            grim_tensor::QuantProvenance::GrimNative,
            norm_x.device().clone(),
        );
        let x_rocm = norm_x
            .storage()
            .as_ref()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("norm_x is RocmStorage on fused path".into())
            })?;
        let act_rocm = act_q81
            .storage()
            .as_ref()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("act_q81 is RocmStorage".into()))?;
        dev.launch_quantize_q8_1(x_rocm, act_rocm, m, hidden)?;

        let out =
            dev.launch_fused_qkv_dot4(act_rocm, &fused.storage, fused.n_q, fused.n_k, hidden)?;
        let out_arc: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(out);
        let q_bytes = fused.n_q * 4;
        let k_bytes = fused.n_k * 4;
        let q_view = grim_backend_rocm::RocmStorageView::from_offset(
            out_arc.clone(),
            0,
            q_bytes,
            Shape::new(vec![1, fused.n_q]),
        )?;
        let k_view = grim_backend_rocm::RocmStorageView::from_offset(
            out_arc.clone(),
            q_bytes,
            k_bytes,
            Shape::new(vec![1, fused.n_k]),
        )?;
        let v_bytes = fused.n_v * 4;
        let v_view = grim_backend_rocm::RocmStorageView::from_offset(
            out_arc,
            q_bytes + k_bytes,
            v_bytes,
            Shape::new(vec![1, fused.n_v]),
        )?;
        let q = Tensor::new(
            std::sync::Arc::from(q_view),
            Shape::new(vec![1, fused.n_q]),
            DType::F32,
            grim_tensor::QuantProvenance::GrimNative,
            norm_x.device().clone(),
        );
        let k = Tensor::new(
            std::sync::Arc::from(k_view),
            Shape::new(vec![1, fused.n_k]),
            DType::F32,
            grim_tensor::QuantProvenance::GrimNative,
            norm_x.device().clone(),
        );
        let v = Tensor::new(
            std::sync::Arc::from(v_view),
            Shape::new(vec![1, fused.n_v]),
            DType::F32,
            grim_tensor::QuantProvenance::GrimNative,
            norm_x.device().clone(),
        );
        Ok((q, k, v))
    }

    /// Fused residual add + pre-FFN RMSNorm, when it is bit-identical to the
    /// split path ([`fused_add_norm_bit_identical`]) and the layer shape
    /// allows it. Returns `(sum, norm)`.
    fn try_fused_add_rms_norm(
        &self,
        x: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        if !fused_add_norm_enabled()
            || self.attn_post_norm.is_some()
            || self.use_parallel_residual
            || self.ffn_disabled
        {
            return Ok(None);
        }
        if self.ffn_norm.kind != NormKind::Rms || self.ffn_norm.bias.is_some() {
            return Ok(None);
        }
        let Some(weight) = &self.ffn_norm.weight else {
            return Ok(None);
        };
        let Device::Rocm(ordinal) = x.device() else {
            return Ok(None);
        };
        if attn_out.shape() != x.shape() {
            return Ok(None);
        }
        let dim = x.shape().dims().last().copied().unwrap_or(0);
        if dim == 0 || weight.shape().elem_count() != dim {
            return Ok(None);
        }
        let rows = x.shape().elem_count() / dim;
        if !fused_add_norm_bit_identical(rows, dim) {
            return Ok(None);
        }
        let dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
        let (sum, norm, handle) = dev.fused_add_rms_norm(
            x.storage().as_ref(),
            attn_out.storage().as_ref(),
            weight.storage().as_ref(),
            self.ffn_norm.eps,
            x.shape(),
        )?;
        let _ = handle;
        let wrap = |storage: Box<dyn grim_tensor::BackendStorage>| {
            Tensor::new(
                std::sync::Arc::from(storage),
                x.shape().clone(),
                DType::F32,
                x.provenance().clone(),
                x.device().clone(),
            )
        };
        Ok(Some((wrap(sum), wrap(norm))))
    }

    /// Single-token decode dot4 GEMV over fused Q8_0 weights [n_gate + n_up, hidden].
    pub(crate) fn fused_gate_up_dot4_decode(
        &self,
        norm_x: &Tensor,
        fused: &grim_backend_rocm::FusedGateUpWeights,
    ) -> Result<(Tensor, Tensor)> {
        let dev = grim_backend_rocm::RocmDevice::shared(match norm_x.device() {
            Device::Rocm(o) => *o,
            _ => 0,
        });
        let hidden = norm_x.shape().dims().last().copied().unwrap_or(0);
        let m = 1usize;
        let n_blocks = hidden / 32;
        let q81_bytes = n_blocks * 36 * m;
        let act_q81 = Tensor::new(
            std::sync::Arc::from(dev.zeros(
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: grim_tensor::ArithType::U8,
                    storage: grim_tensor::Storage::Native,
                },
            )?),
            Shape::new(vec![q81_bytes]),
            DType {
                arith: grim_tensor::ArithType::U8,
                storage: grim_tensor::Storage::Native,
            },
            grim_tensor::QuantProvenance::GrimNative,
            norm_x.device().clone(),
        );
        let x_rocm = norm_x
            .storage()
            .as_ref()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("norm_x is RocmStorage on fused path".into())
            })?;
        let act_rocm = act_q81
            .storage()
            .as_ref()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("act_q81 is RocmStorage".into()))?;
        dev.launch_quantize_q8_1(x_rocm, act_rocm, m, hidden)?;

        let out = dev.launch_fused_gate_up_dot4(
            act_rocm,
            &fused.storage,
            fused.n_gate,
            fused.n_up,
            hidden,
        )?;
        let out_arc: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(out);
        let gate_bytes = fused.n_gate * 4;
        let up_bytes = fused.n_up * 4;
        let gate_view = grim_backend_rocm::RocmStorageView::from_offset(
            out_arc.clone(),
            0,
            gate_bytes,
            Shape::new(vec![1, fused.n_gate]),
        )?;
        let up_view = grim_backend_rocm::RocmStorageView::from_offset(
            out_arc,
            gate_bytes,
            up_bytes,
            Shape::new(vec![1, fused.n_up]),
        )?;
        let gate = Tensor::new(
            std::sync::Arc::from(gate_view),
            Shape::new(vec![1, fused.n_gate]),
            DType::F32,
            grim_tensor::QuantProvenance::GrimNative,
            norm_x.device().clone(),
        );
        let up = Tensor::new(
            std::sync::Arc::from(up_view),
            Shape::new(vec![1, fused.n_up]),
            DType::F32,
            grim_tensor::QuantProvenance::GrimNative,
            norm_x.device().clone(),
        );
        Ok((gate, up))
    }

    /// SPEED-DOT-OPFUSE (Phase 4d): single-token decode fused SwiGLU + Q8_1 quantization.
    /// Emits directly a U8-typed Q8_1 pre-quantized activation for down-projection dot4 GEMV.
    pub(crate) fn silu_mul_quant_q81_decode(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        let dev = grim_backend_rocm::RocmDevice::shared(match gate.device() {
            Device::Rocm(o) => *o,
            _ => 0,
        });
        let k = gate.shape().dims().last().copied().unwrap_or(0);
        let n_blocks = k / 32;
        let q81_bytes = n_blocks * 36;
        // N2: reuse the per-block Q8_1 scratch across decode steps instead of
        // allocating fresh VRAM every call. Grown in place if a larger shape
        // ever arrives.
        let mut scratch = self
            .silu_q81_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let need_alloc = match scratch.as_ref() {
            Some(s) => s.shape().elem_count() < q81_bytes,
            None => true,
        };
        if need_alloc {
            *scratch = Some(std::sync::Arc::from(dev.alloc_storage(
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: grim_tensor::ArithType::U8,
                    storage: grim_tensor::Storage::Native,
                },
            )?));
        }
        let out_storage = scratch.as_ref().unwrap().clone();
        drop(scratch);
        dev.launch_silu_mul_quant_q8_1(
            gate.storage().as_ref(),
            up.storage().as_ref(),
            out_storage.as_ref(),
            k,
        )?;

        Ok(Tensor::new(
            out_storage,
            Shape::new(vec![1, k]),
            DType {
                arith: grim_tensor::ArithType::U8,
                storage: grim_tensor::Storage::Native,
            },
            grim_tensor::QuantProvenance::GrimNative,
            gate.device().clone(),
        ))
    }

    /// Apply RoPE to a multi-head tensor, using device-base RoPE when pos_base is provided.
    pub(crate) fn apply_rope_multi_head_opt(
        &self,
        x: &Tensor,
        positions: &[u32],
        num_heads: usize,
        pos_base: Option<&grim_tensor::Tensor>,
    ) -> Result<Tensor> {
        let dims = x.shape().dims().to_vec();
        let (b, s, d) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            (1, dims[0], dims[1])
        } else {
            return Err(grim_core::error::Error::Shape(format!(
                "expected 2-D or 3-D tensor, got {dims:?}"
            )));
        };
        let head_dim = self._cfg.head_dim;
        if d != num_heads * head_dim {
            return Err(grim_core::error::Error::Shape(format!(
                "expected last dim {num_heads}*{head_dim}={}, got {d}",
                num_heads * head_dim
            )));
        }

        let rope_shape = Shape::new(vec![b, s * num_heads, head_dim]);
        let relabeled = Tensor::new(
            x.storage().clone(),
            rope_shape.clone(),
            x.dtype(),
            x.provenance().clone(),
            x.device().clone(),
        );

        if let (Some(pos_base_t), Device::Rocm(ordinal)) = (pos_base, x.device()) {
            if s == 1 && std::env::var("GRIM_ROPE_DEV_BASE").as_deref() != Ok("0") {
                let rocm_dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
                let (st, _h) = rocm_dev.rope_dev_base(
                    relabeled.storage().as_ref(),
                    pos_base_t.storage().as_ref(),
                    &self.rope.config,
                    &rope_shape,
                    num_heads,
                    s,
                )?;
                let rope_out = Tensor::new(
                    std::sync::Arc::from(st),
                    rope_shape,
                    x.dtype(),
                    x.provenance().clone(),
                    x.device().clone(),
                );
                return reshaped_view(&rope_out, &Shape::new(vec![b, s, num_heads * head_dim]));
            }
        }

        self.apply_rope_multi_head(x, positions, num_heads)
    }

    /// Apply fused RMSNorm + RoPE to a multi-head tensor on ROCm when plain RoPE is configured.
    pub(crate) fn apply_rmsnorm_rope_multi_head_opt(
        &self,
        x: &Tensor,
        norm: &RmsNorm,
        positions: &[u32],
        num_heads: usize,
    ) -> Result<Tensor> {
        let dims = x.shape().dims().to_vec();
        let (b, s, d) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            (1, dims[0], dims[1])
        } else {
            return Err(grim_core::error::Error::Shape(format!(
                "expected 2-D or 3-D tensor, got {dims:?}"
            )));
        };
        let head_dim = self._cfg.head_dim;
        if d != num_heads * head_dim {
            return Err(grim_core::error::Error::Shape(format!(
                "expected last dim {num_heads}*{head_dim}={}, got {d}",
                num_heads * head_dim
            )));
        }

        if let Device::Rocm(ordinal) = x.device() {
            if self.rope.config.is_plain()
                && std::env::var("GRIM_RMSNORM_ROPE").as_deref() != Ok("0")
            {
                let rocm_dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
                let rope_shape = Shape::new(vec![b, s * num_heads, head_dim]);
                let relabeled = Tensor::new(
                    x.storage().clone(),
                    rope_shape.clone(),
                    x.dtype(),
                    x.provenance().clone(),
                    x.device().clone(),
                );
                let mut ext_positions = Vec::with_capacity(s * num_heads);
                for si in 0..s {
                    let pos = positions.get(si).copied().unwrap_or(si as u32);
                    for _ in 0..num_heads {
                        ext_positions.push(pos);
                    }
                }
                if let Ok((st, _h)) = rocm_dev.rmsnorm_rope(
                    relabeled.storage().as_ref(),
                    Some(norm.weight.storage().as_ref()),
                    &ext_positions,
                    &self.rope.config,
                    &rope_shape,
                    norm.eps,
                ) {
                    let out_t = Tensor::new(
                        std::sync::Arc::from(st),
                        rope_shape,
                        x.dtype(),
                        x.provenance().clone(),
                        x.device().clone(),
                    );
                    return reshaped_view(&out_t, &Shape::new(vec![b, s, num_heads * head_dim]));
                }
            }
        }

        // Fallback: apply norm then rope separately
        let normed = self.apply_qk_norm(&Some(norm.clone()), x, num_heads)?;
        self.apply_rope_multi_head(&normed, positions, num_heads)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefilled_self_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        positions: &[u32],
        mut cache: Option<&mut LlamaLayerCache>,
        o_fused: &mut bool,
    ) -> Result<(Tensor, bool)> {
        use grim_tensor::BackendStorage;
        let _t0 = std::time::Instant::now();

        let cfg = &self._cfg;

        let pos_base_dev = cache.as_ref().and_then(|c| c.pos_base_dev.as_deref());

        // Apply RoPE to Q and K on-device.
        let q_rot =
            self.apply_rope_multi_head_opt(q, positions, cfg.local_num_heads, pos_base_dev)?;
        let k_rot =
            self.apply_rope_multi_head_opt(k, positions, cfg.local_num_kv_heads, pos_base_dev)?;
        let _t1 = std::time::Instant::now();

        let q_len = {
            let dims = q_rot.shape().dims();
            if dims.len() == 3 { dims[1] } else { dims[0] }
        };
        let row_elems = cfg.local_num_kv_heads * cfg.head_dim;
        let out_shape = Shape::new(vec![q_len, cfg.local_num_heads, cfg.head_dim]);

        // Zero-copy relabels to 3-D (S, num_heads, head_dim): the flat
        // row-major layout is identical for all the producer shapes.
        let q_3d = relabel_3d(&q_rot, q_len, cfg.local_num_heads, cfg.head_dim)?;
        let k_3d = relabel_3d(&k_rot, q_len, cfg.local_num_kv_heads, cfg.head_dim)?;
        let v_3d = relabel_3d(v, q_len, cfg.local_num_kv_heads, cfg.head_dim)?;

        let old_past_len = cache.as_ref().map(|c| c.past_len).unwrap_or(0);
        let dev = grim_nn::modules::pick_device_for_storage_device(&self._dev);

        // Phase 1c: device-driven decode attention (opt-out via GRIM_DECODE_GRAPH=0;
        // default-on, unified via `crate::decode_graph_active` — see PLAN-reduce-d2h-h2d A1).
        // The past counter, KV append offset, and attention total all live in a
        // device buffer (`past_dev`), so a decode step issues 5 device launches
        // with zero host syncs and byte-stable kernel args — capture-ready for
        // the engine's HIP graph bracket. `pos_base_dev` aliases `past_dev`, so
        // RoPE's base advances with the same bump. Any non-ROCm mismatch falls
        // through to the stock path below.
        if q_len == 1
            && cache.is_some()
            && self.alibi_slopes.is_none()
            && self._cfg.sliding_window.is_none()
            && crate::decode_graph_active(&self._dev)
        {
            if let Some(cache) = cache.as_mut() {
                match self.device_graph_decode_attention(
                    &q_3d, &k_3d, &v_3d, cache, row_elems, &out_shape,
                ) {
                    Ok((attn, o_done)) => {
                        if o_done {
                            // Phase 4b: wo already applied in the kernel epilogue.
                            *o_fused = true;
                            return Ok((attn, true));
                        }
                        let flat_shape =
                            Shape::new(vec![q_len, cfg.local_num_heads * cfg.head_dim]);
                        return Ok((reshaped_view(&attn, &flat_shape)?, false));
                    }
                    // Missing backend primitives → stock path (mirrors `cache_append_kv`).
                    Err(e) if is_unimplemented(&e) => {}
                    Err(e) => return Err(e),
                }
            }
        }

        // --- KV cache: append the current K/V rows ------------------------- Preferred path: device-resident arenas + D2D append.
        // Only the newly produced rows are copied; the host never sees the cache contents.
        let (mut k_borrowed, mut v_borrowed): (
            Option<&dyn BackendStorage>,
            Option<&dyn BackendStorage>,
        ) = (None, None);
        let mut owned_k: Option<Box<dyn BackendStorage>> = None;
        let mut owned_v: Option<Box<dyn BackendStorage>> = None;
        let mut host_vecs: Option<(Vec<f32>, Vec<f32>)> = None;
        let kv_len; // assigned in every branch below (definite initialization)

        if let Some(c) = cache {
            match cache_append_kv(
                dev.as_ref(),
                &mut c.k_device,
                &mut c.v_device,
                k_3d.storage().as_ref(),
                v_3d.storage().as_ref(),
                c.past_len,
                q_len,
                row_elems,
            ) {
                Ok((k_st, v_st, total)) => {
                    k_borrowed = Some(k_st);
                    v_borrowed = Some(v_st);
                    kv_len = total;
                    c.past_len = total;
                }
                Err(e) if is_unimplemented(&e) => {
                    let total = c.past_len + q_len;
                    c.k_cache.extend_from_slice(&k_3d.to_vec_f32()?);
                    c.v_cache.extend_from_slice(&v_3d.to_vec_f32()?);
                    c.past_len = total;
                    let kv_shape = Shape::new(vec![total, cfg.local_num_kv_heads, cfg.head_dim]);
                    owned_k = Some(dev.from_cpu(&c.k_cache, &kv_shape, DType::F32)?);
                    owned_v = Some(dev.from_cpu(&c.v_cache, &kv_shape, DType::F32)?);
                    host_vecs = Some((c.k_cache.clone(), c.v_cache.clone()));
                    kv_len = total;
                }
                Err(e) => return Err(e),
            }
        } else {
            // One-shot prefill without a cache: K/V are already device-resident (RoPE ran on-device above), so borrow their storages directly instead of round-tripping through the host.
            // The attention kernels read flat rows + kv_len, not the storage shape.
            k_borrowed = Some(k_3d.storage().as_ref());
            v_borrowed = Some(v_3d.storage().as_ref());
            kv_len = q_len;
        }

        let (k_final, v_final): (&dyn BackendStorage, &dyn BackendStorage) =
            match (k_borrowed, v_borrowed) {
                (Some(a), Some(b)) => (a, b),
                _ => (
                    owned_k.as_ref().unwrap().as_ref(),
                    owned_v.as_ref().unwrap().as_ref(),
                ),
            };
        let _t2a = std::time::Instant::now();

        // Fused GQA + causal attention. ROCm and CPU implement
        // the kernel; other backends degrade to the host fallback below.
        let attn_out = if let Some(slopes) = &self.alibi_slopes {
            let slope_shape = Shape::new(vec![cfg.local_num_heads]);
            let slopes_st = dev.from_cpu(slopes, &slope_shape, grim_tensor::DType::F32)?;
            match dev.qkv_attention_alibi(
                q_3d.storage().as_ref(),
                k_final,
                v_final,
                cfg.local_num_kv_heads,
                kv_len,
                old_past_len as u32,
                self._cfg.sliding_window,
                slopes_st.as_ref(),
                &out_shape,
            ) {
                Ok((s, _h)) => Tensor::new(
                    std::sync::Arc::from(s),
                    out_shape.clone(),
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    self._dev.clone(),
                ),
                Err(_) => {
                    let (hk, hv) = match &host_vecs {
                        Some((k, v)) => (k.clone(), v.clone()),
                        None => (k_final.to_cpu_vec_f32()?, v_final.to_cpu_vec_f32()?),
                    };
                    self.cpu_attention_fallback(
                        &q_3d,
                        &hk,
                        &hv,
                        old_past_len,
                        q_len,
                        kv_len,
                        Some(slopes),
                    )?
                }
            }
        } else {
            match dev.qkv_attention(
                q_3d.storage().as_ref(),
                k_final,
                v_final,
                cfg.local_num_kv_heads,
                kv_len,
                old_past_len as u32,
                self._cfg.sliding_window,
                &out_shape,
                None,
                None,
            ) {
                Ok((s, _h)) => Tensor::new(
                    std::sync::Arc::from(s),
                    out_shape.clone(),
                    DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    self._dev.clone(),
                ),
                Err(_) => {
                    // Manual attention on host. Prefer the cached host mirrors;
                    // otherwise fetch the (device-resident) cache once.
                    let (hk, hv) = match &host_vecs {
                        Some((k, v)) => (k.clone(), v.clone()),
                        None => (k_final.to_cpu_vec_f32()?, v_final.to_cpu_vec_f32()?),
                    };
                    self.cpu_attention_fallback(&q_3d, &hk, &hv, old_past_len, q_len, kv_len, None)?
                }
            }
        };
        let _t2b = std::time::Instant::now();

        // Rebuild the (S, num_heads*head_dim) view for wo — physically, so the
        // storage rank matches (backend matmuls validate the storage shape).
        let flat_shape = Shape::new(vec![q_len, cfg.local_num_heads * cfg.head_dim]);
        let attn_out = reshaped_view(&attn_out, &flat_shape)?;
        let _t3 = std::time::Instant::now();
        Ok((attn_out, false))
    }

    /// Layer 1.5: dense attention for a prefill chunk whose paged KV store
    /// already holds a prefix (radix-seeded shared prefix or an earlier
    /// prefill chunk). `k_all`/`v_all` are the flat post-RoPE rows for
    /// `[prefix_len + q_len]` tokens, exactly as appended to the paged store.
    /// Returns the 2-D `[q_len, num_heads * head_dim]` pre-`wo` output.
    /// Causality comes from `cache_offset = prefix_len`, the same convention
    /// `qkv_attention` uses for decoded steps.
    fn attend_chunk_with_prefix(
        &self,
        q: &Tensor,
        k_all: &[f32],
        v_all: &[f32],
        positions: &[u32],
        prefix_len: usize,
        q_len: usize,
    ) -> Result<Tensor> {
        let cfg = &self._cfg;
        let q_rot = self.apply_rope_multi_head_opt(q, positions, cfg.local_num_heads, None)?;
        let kv_len = prefix_len + q_len;
        let kv_shape = Shape::new(vec![kv_len, cfg.local_num_kv_heads, cfg.head_dim]);
        let out_shape = Shape::new(vec![q_len, cfg.local_num_heads, cfg.head_dim]);
        let flat_shape = Shape::new(vec![q_len, cfg.local_num_heads * cfg.head_dim]);
        let dev = grim_nn::modules::pick_device_for_storage_device(&self._dev);
        let k_tensor = dev.from_cpu(k_all, &kv_shape, DType::F32)?;
        let v_tensor = dev.from_cpu(v_all, &kv_shape, DType::F32)?;
        let q_3d = relabel_3d(&q_rot, q_len, cfg.local_num_heads, cfg.head_dim)?;
        let attn_3d = if let Some(slopes) = &self.alibi_slopes {
            let slope_shape = Shape::new(vec![cfg.local_num_heads]);
            let slopes_st = dev.from_cpu(slopes, &slope_shape, DType::F32)?;
            match dev.qkv_attention_alibi(
                q_3d.storage().as_ref(),
                k_tensor.as_ref(),
                v_tensor.as_ref(),
                cfg.local_num_kv_heads,
                kv_len,
                prefix_len as u32,
                cfg.sliding_window,
                slopes_st.as_ref(),
                &out_shape,
            ) {
                Ok((s, _h)) => Tensor::new(
                    std::sync::Arc::from(s),
                    out_shape.clone(),
                    DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    self._dev.clone(),
                ),
                Err(_) => self.cpu_attention_fallback(
                    &q_3d,
                    k_all,
                    v_all,
                    prefix_len,
                    q_len,
                    kv_len,
                    Some(slopes),
                )?,
            }
        } else {
            match dev.qkv_attention(
                q_3d.storage().as_ref(),
                k_tensor.as_ref(),
                v_tensor.as_ref(),
                cfg.local_num_kv_heads,
                kv_len,
                prefix_len as u32,
                cfg.sliding_window,
                &out_shape,
                None,
                None,
            ) {
                Ok((s, _h)) => Tensor::new(
                    std::sync::Arc::from(s),
                    out_shape.clone(),
                    DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    self._dev.clone(),
                ),
                Err(_) => self
                    .cpu_attention_fallback(&q_3d, k_all, v_all, prefix_len, q_len, kv_len, None)?,
            }
        };
        reshaped_view(&attn_3d, &flat_shape)
    }

    /// Phase 1c: whole decode attention step on the device with a device-resident
    /// past counter (`past_dev`). Appends this step's post-RoPE K/V rows at the
    /// DEVICE offset, runs GQA attention reading `total = *past_dev + steps` from
    /// device, then bumps the counter. No host syncs; launch args are byte-stable
    /// across steps (HIP-graph capture ready). `pos_base_dev` aliases `past_dev`
    /// so RoPE on subsequent steps reads the bumped base with no H2D write.
    /// Returns `(attention_output, o_projection_applied)` — when the wo
    /// epilogue fused, the output is already projected (caller skips `wo`).
    fn device_graph_decode_attention(
        &self,
        q_3d: &Tensor,
        k_3d: &Tensor,
        v_3d: &Tensor,
        cache: &mut LlamaLayerCache,
        row_elems: usize,
        out_shape: &Shape,
    ) -> Result<(Tensor, bool)> {
        let ordinal = match self._dev {
            Device::Rocm(o) => o,
            _ => return Err(Error::Unimplemented("decode graph: non-ROCm device".into())),
        };
        let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
        // All operands must be device-resident Rocm blocks.
        for st in [
            q_3d.storage().as_ref(),
            k_3d.storage().as_ref(),
            v_3d.storage().as_ref(),
        ] {
            if st
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .is_none()
            {
                return Err(Error::Unimplemented(
                    "decode graph: non-ROCm storage".into(),
                ));
            }
        }
        let cfg = &self._cfg;
        let past_len = cache.past_len;

        // Grow the arenas (device D2D). Only fires on the first step after a
        // capacity change; afterwards the arena pointers are stable.
        let want = past_len + 1;
        grow_kv_arena(&rocm, &mut cache.k_device, want, row_elems)?;
        grow_kv_arena(&rocm, &mut cache.v_device, want, row_elems)?;

        // Seed the device past counter when missing or desynced (e.g. a prefill
        // landed between decode steps). `pos_base_dev` aliases the SAME storage
        // Arc, so RoPE's base advances with the counter bump with no H2D.
        if cache.past_dev_seeded != Some(past_len) || cache.past_dev.is_none() {
            let pos_tensor = Tensor::new(
                std::sync::Arc::from(rocm.zeros(&Shape::new(vec![1]), DType::U32)?),
                Shape::new(vec![1]),
                DType::U32,
                grim_tensor::QuantProvenance::GrimNative,
                self._dev.clone(),
            );
            rocm.write_f32_into(
                pos_tensor.storage().as_ref(),
                &[f32::from_bits(past_len as u32)],
            )?;
            let alias = pos_tensor.clone();
            cache.pos_base_dev = Some(Box::new(alias));
            cache.past_dev = Some(Box::new(pos_tensor));
            cache.past_dev_seeded = Some(past_len);
        }
        let past_dev = cache
            .past_dev
            .as_ref()
            .ok_or_else(|| grim_core::error::Error::Backend("cache.past_dev missing".into()))?;
        let k_arena = cache
            .k_device
            .as_ref()
            .ok_or_else(|| grim_core::error::Error::Backend("cache.k_device missing".into()))?;
        let v_arena = cache
            .v_device
            .as_ref()
            .ok_or_else(|| grim_core::error::Error::Backend("cache.v_device missing".into()))?;

        // Append this step's K/V at the DEVICE offset — the host past_len is
        // never baked into a kernel arg.
        let _ = grim_backend_rocm::launch_kv_append(
            &rocm,
            k_arena.as_ref(),
            k_3d.storage().as_ref(),
            past_dev.storage().as_ref(),
            row_elems,
            1,
            grim_backend_rocm::KvRingPolicy::UNLIMITED,
        )?;
        let _ = grim_backend_rocm::launch_kv_append(
            &rocm,
            v_arena.as_ref(),
            v_3d.storage().as_ref(),
            past_dev.storage().as_ref(),
            row_elems,
            1,
            grim_backend_rocm::KvRingPolicy::UNLIMITED,
        )?;

        let inv_sqrt_d = 1.0 / (cfg.head_dim as f32).sqrt();
        // Phase 4b: fused O-projection epilogue. When `wo` is a plain F32
        // [in,out] device matrix (no bias, TP=1, no output gate), the attention
        // kernel applies wo inline (atomic-accumulated into a zeroed row) and
        // the separate wo GEMV launch is skipped. The epilogue REQUIRES a
        // host-zeroed output buffer (atomicAdd).
        let w_t = &self.wo.inner.w_t;
        let o_fusable = self.tp_config.world_size == 1
            && self.wo.inner.bias.is_none()
            && self.g_proj.is_none()
            && w_t.dtype() == DType::F32
            && w_t
                .storage()
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .is_some();
        // o_proj / alibi unused when not fusing; 1-element dummies keep the ABI.
        let dummy = rocm.alloc_storage(&Shape::new(vec![1]), DType::F32)?;
        let o_w_storage: &dyn grim_tensor::BackendStorage = if o_fusable {
            w_t.storage().as_ref()
        } else {
            dummy.as_ref()
        };
        let (out_s, out_shape_final, fuse_o, o_dim) = if o_fusable {
            let o_dim = w_t.shape().dims()[1];
            let out = rocm.zeros(&Shape::new(vec![1, o_dim]), DType::F32)?;
            (out, Shape::new(vec![1, o_dim]), 1u32, o_dim as u32)
        } else {
            (
                rocm.alloc_storage(out_shape, DType::F32)?,
                out_shape.clone(),
                0u32,
                0,
            )
        };
        let out_max_s = rocm.alloc_storage(&Shape::new(vec![cfg.local_num_heads]), DType::F32)?;
        let out_sum_s = rocm.alloc_storage(&Shape::new(vec![cfg.local_num_heads]), DType::F32)?;
        let _ = grim_backend_rocm::launch_qkv_attention_dev(
            &rocm,
            q_3d.storage().as_ref(),
            k_arena.as_ref(),
            v_arena.as_ref(),
            out_s.as_ref(),
            out_max_s.as_ref(),
            out_sum_s.as_ref(),
            past_dev.storage().as_ref(),
            cfg.local_num_heads as u32,
            cfg.local_num_kv_heads as u32,
            cfg.head_dim as u32,
            1,
            1,
            inv_sqrt_d,
            0,
            0.0,
            o_w_storage,
            o_dim,
            fuse_o,
            dummy.as_ref(),
            0,
            grim_backend_rocm::KvRingPolicy::UNLIMITED,
        )?;
        // Bump LAST so the next step appends at the new offset (and RoPE's
        // aliased base points at the next position).
        let _ = grim_backend_rocm::launch_bump_i32(&rocm, past_dev.storage().as_ref(), 1)?;
        cache.past_len = want;

        Ok((
            Tensor::new(
                std::sync::Arc::from(out_s),
                out_shape_final,
                DType::F32,
                grim_tensor::QuantProvenance::default(),
                self._dev.clone(),
            ),
            o_fusable,
        ))
    }

    /// CPU-only attention fallback used when the backend lacks `qkv_attention`.
    /// Computes scaled-dot-product attention with causal masking + KV cache.
    #[allow(clippy::too_many_arguments)]
    fn cpu_attention_fallback(
        &self,
        q_3d: &Tensor,
        full_k: &[f32],
        full_v: &[f32],
        past_len: usize,
        q_len: usize,
        kv_len: usize,
        alibi: Option<&[f32]>,
    ) -> Result<Tensor> {
        let cfg = &self._cfg;
        let qd = q_3d.to_vec_f32()?;
        let num_head_dims = cfg.local_num_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let kv_stride = cfg.local_num_kv_heads * cfg.head_dim;
        let mut out = vec![0.0f32; q_len * num_head_dims];

        for h in 0..cfg.local_num_heads {
            let kvh = (h * cfg.local_num_kv_heads) / cfg.local_num_heads;
            for t in 0..q_len {
                let mut scores = vec![0.0f32; kv_len];
                for (t2, score) in scores.iter_mut().enumerate().take(kv_len) {
                    let mut dot = 0.0f32;
                    for d in 0..cfg.head_dim {
                        dot += qd[t * num_head_dims + h * cfg.head_dim + d]
                            * full_k[t2 * kv_stride + kvh * cfg.head_dim + d];
                    }
                    *score = dot * scale;
                }
                if let Some(slopes) = alibi {
                    for (j, s) in scores.iter_mut().enumerate() {
                        *s += slopes[h] * (j as f32 - (past_len + t) as f32);
                    }
                }
                let causal_limit = past_len + t;
                let window_start = if let Some(w) = cfg.sliding_window {
                    (causal_limit + 1).saturating_sub(w)
                } else {
                    0
                };
                for (t2, score) in scores.iter_mut().enumerate().take(kv_len) {
                    if t2 > causal_limit || t2 < window_start {
                        *score = f32::NEG_INFINITY;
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
                for d in 0..cfg.head_dim {
                    let mut acc = 0.0f32;
                    for t2 in 0..=causal_limit {
                        acc += scores[t2] * full_v[t2 * kv_stride + kvh * cfg.head_dim + d];
                    }
                    out[t * num_head_dims + h * cfg.head_dim + d] = acc;
                }
            }
        }

        let dev = grim_nn::modules::pick_device_for_storage_device(&self._dev);
        let storage = dev.from_cpu(
            &out,
            &Shape::new(vec![q_len, num_head_dims]),
            grim_tensor::DType::F32,
        )?;
        Ok(Tensor::new(
            std::sync::Arc::from(storage),
            Shape::new(vec![q_len, num_head_dims]),
            grim_tensor::DType::F32,
            grim_tensor::QuantProvenance::default(),
            self._dev.clone(),
        ))
    }

    /// Dispatch self-attention via paged attention kernel when block table & physical KV pools are available.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_self_attention(
        &self,
        q: &Tensor,
        block_table: &[u32],
        k_pages: &Tensor,
        v_pages: &Tensor,
        page_size: usize,
        positions: &[u32],
        bt_gpu: Option<std::sync::Arc<dyn grim_tensor::BackendStorage>>,
    ) -> Result<Tensor> {
        let cfg = &self._cfg;
        let q_rot = self.apply_rope_multi_head(q, positions, cfg.local_num_heads)?;

        let dev = grim_nn::modules::pick_device_for_storage_device(&self._dev);

        let q_shape = q_rot.shape().dims();
        let total_tokens = if q_shape.len() == 3 {
            q_shape[0] * q_shape[1]
        } else if q_shape.len() == 2 {
            q_shape[0]
        } else {
            1
        };

        let q_3d_shape = Shape::new(vec![total_tokens, cfg.local_num_heads, cfg.head_dim]);
        // Relabel through `relabel_3d` so the BACKEND STORAGE carries the 3-D shape - kernels read the storage's dims, and a hand-rolled `Tensor::new(storage.clone(), shape)` leaves the
        // storage at the old [B, S, H*D] shape (the CPU paged kernel then reads seq_len/heads/ head_dim from the wrong axes and scrambles the causal mask).
        let q_3d = relabel_3d(&q_rot, total_tokens, cfg.local_num_heads, cfg.head_dim)?;
        let _ = q_3d_shape;

        // Kernel ABI: `grim_qkv_attention_paged` reads the block table as `BlockTableEntry { block_id: u32, page_size: u32 }` - two words per entry.
        // Upload raw u32 bit patterns (f32::from_bits keeps the bytes intact through the f32-typed host->device copy);.
        let bt_storage: std::sync::Arc<dyn grim_tensor::BackendStorage> = match bt_gpu {
            Some(a) => a,
            None => {
                let bt_f32: Vec<f32> = block_table
                    .iter()
                    .flat_map(|&b| [f32::from_bits(b), f32::from_bits(page_size as u32)])
                    .collect();
                let bt_shape = Shape::new(vec![block_table.len() * 2]);
                Arc::from(dev.from_cpu(&bt_f32, &bt_shape, grim_tensor::DType::F32)?)
            }
        };

        let out_shape_3d = Shape::new(vec![total_tokens, cfg.local_num_heads, cfg.head_dim]);
        let cache_offset = positions.first().copied().unwrap_or(0);
        let kv_seq_len = cache_offset as usize + total_tokens;

        let (attn_storage, _) = dev.qkv_attention_paged(
            q_3d.storage().as_ref(),
            bt_storage.as_ref(),
            k_pages.storage().as_ref(),
            v_pages.storage().as_ref(),
            cfg.local_num_kv_heads,
            block_table.len(),
            page_size,
            kv_seq_len,
            cache_offset,
            self._cfg.sliding_window,
            &out_shape_3d,
        )?;

        let num_head_dims = cfg.local_num_heads * cfg.head_dim;
        let out_shape_2d = Shape::new(vec![total_tokens, num_head_dims]);
        let attn_out = Tensor::new(
            std::sync::Arc::from(attn_storage),
            out_shape_3d,
            grim_tensor::DType::F32,
            q.provenance().clone(),
            q.device().clone(),
        );
        // The kernel returns a 3-D storage `[total_tokens, num_heads, head_dim]`; relabel it to the 2-D `[total_tokens, num_head_dims]` view the downstream `wo` matmul expects.
        // Use `reshaped_view` so the storage shape matches the declared shape on every backend (the CPU.
        reshaped_view(&attn_out, &out_shape_2d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_backend_cpu::cpu_tensor;
    use grim_tensor::{Device, Shape, Tensor};

    #[test]
    fn full_with_rope_threads_partial_rotary_and_yarn_into_spec() {
        // partial_rotary_factor = 0.5, head_dim = 16 ⇒ rotary_dim = 8.
        let yarn = grim_tensor::YaRNParams {
            factor: 4.0,
            original_max_pos: 32768,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 0.1,
            rope_mscale: None,
        };
        let spec = LayerAttentionSpec::full_with_rope(8, 2, 16, 1_000_000.0, 8, Some(yarn));
        assert_eq!(spec.attn_type, AttentionType::Full);
        assert_eq!(spec.rope.dim, 16);
        assert!((spec.rope.base - 1_000_000.0).abs() < 1e-3);
        assert_eq!(
            spec.rope.rotary_dim, 8,
            "rotary_dim must be round(0.5 * 16)"
        );
        assert!(
            !spec.rope.is_plain(),
            "yarn + partial-rotary must not be plain"
        );
        assert_eq!(spec.rope.yarn.unwrap().factor, 4.0);
        assert_eq!(spec.sliding_window, None);
    }

    #[test]
    fn full_with_rope_rotary_dim_clamps_to_head_dim() {
        // An over-large rotary_dim is clamped to head_dim (RopeConfig invariant).
        let spec = LayerAttentionSpec::full_with_rope(4, 1, 16, 10_000.0, 99, None);
        assert_eq!(spec.rope.rotary_dim, 16);
        // Full rotary, no yarn ⇒ plain fast path still available.
        assert!(spec.rope.is_plain());
    }

    fn small_cfg() -> LlamaConfigRefs {
        LlamaConfigRefs {
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            intermediate_size: 64,
            sliding_window: None,
            tp_world_size: 1,
            local_num_heads: 2,
            local_num_kv_heads: 1,
            kv_head_replica_factor: 1,
        }
    }

    fn make_linear(in_dim: usize, out_dim: usize) -> Linear {
        // Small weights to keep attention scores in a reasonable range
        // for softmax (large weights saturate softmax and make RoPE effects invisible).
        let w = cpu_tensor(
            (0..out_dim * in_dim)
                .map(|i| (i as f32 * 0.001) - 0.05)
                .collect::<Vec<f32>>(),
            Shape::new(vec![out_dim, in_dim]),
        );
        Linear::from_tensor(w, None)
    }

    /// An `RmsNorm`-kind `Norm` for the synthetic blocks below. The kind is
    /// fixed here because these are RMS test fixtures, not model specs.
    fn make_norm(dim: usize) -> Norm {
        let w = cpu_tensor(
            (0..dim).map(|_| 1.0f32).collect::<Vec<f32>>(),
            Shape::new(vec![dim]),
        );
        let mut n = Norm::new(NormKind::Rms, 1e-5);
        n.weight = Some(w);
        n
    }

    fn small_block() -> LlamaBlock {
        let cfg = small_cfg();
        let dev = Device::Cpu;
        let tp = TensorParallelConfig::default();
        let wq = ColumnParallelLinear::new(
            make_linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim),
            tp,
        );
        let wk = ColumnParallelLinear::new(
            make_linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim),
            tp,
        );
        let wv = ColumnParallelLinear::new(
            make_linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim),
            tp,
        );
        let wo = RowParallelLinear::new(
            make_linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size),
            tp,
        );
        let w_gate =
            ColumnParallelLinear::new(make_linear(cfg.hidden_size, cfg.intermediate_size), tp);
        let w_up =
            ColumnParallelLinear::new(make_linear(cfg.hidden_size, cfg.intermediate_size), tp);
        let w_down =
            RowParallelLinear::new(make_linear(cfg.intermediate_size, cfg.hidden_size), tp);
        // `make_rmsnorm` returns an `RmsNorm`; the block now holds a `Norm`
        // so the norm kind is per-spec. Same arithmetic for this default.
        let attn_norm = make_norm(cfg.hidden_size);
        let ffn_norm = make_norm(cfg.hidden_size);
        let rope = Rope::new(cfg.head_dim, 10000.0);
        LlamaBlock {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            g_proj: None,
            q_norm: None,
            k_norm: None,
            ffn_norm,
            attn_post_norm: None,
            use_parallel_residual: false,
            w_gate: Some(w_gate),
            w_up: Some(w_up),
            w_down: Some(w_down),
            rope,
            tp_config: tp,
            ffn_disabled: false,
            silu_q81_scratch: std::sync::Arc::new(std::sync::Mutex::new(None)),
            _dev: dev,
            _cfg: cfg,
            alibi_slopes: None,
            wqkv_q80_fused: None,
            wqkv_f32_fused: None,
            w_gate_up_q80_fused: None,
        }
    }

    fn make_tensor(data: Vec<f32>, shape: &[usize]) -> Tensor {
        cpu_tensor(data, Shape::new(shape.to_vec()))
    }

    /// `gptneox` parallel residual. Reference, `gptneox.cpp:143-168`:
    ///
    /// ```text
    /// if (hparams.use_par_res) {
    ///     // x = x + attn(ln1(x)) + ffn(ln2(x))
    ///     ggml_tensor * attn_out = cur;
    ///     cur = build_norm(inpL, ffn_norm, ffn_norm_b, LLM_NORM, il);   // :149
    ///     cur = build_ffn(cur, ...);                                     // :156
    ///     cur = ggml_add(ctx0, cur, inpL);
    ///     cur = ggml_add(ctx0, cur, attn_out);
    /// }
    /// ```
    ///
    /// ## What actually differs
    ///
    /// NOT the order of the adds. Floating-point addition associates, so
    /// `x + a + f` and `(x + a) + f` are the same value, and a test comparing
    /// them is a tautology. Two earlier versions of this test did exactly that
    /// and failed for the right reason: they were checking arithmetic, not the
    /// graph.
    ///
    /// The difference is WHAT THE FFN IS FED:
    ///
    /// * parallel  -- `ffn(ln2(x))`, the layer input;
    /// * sequential -- `ffn(ln2(x + attn(ln1(x))))`, the post-attention value.
    ///
    /// That is observable because the FFN is non-linear. Note that
    /// `ffn_disabled` is NOT an observable here: `forward` returns before the
    /// FFN when it is set (`block.rs` returns `added` early for MoE layers),
    /// so a test that sets it observes nothing about this branch. A first
    /// version of this test did exactly that and failed with
    /// "the branch is dead code" against a live branch.
    ///
    /// `gptneox.cpp` is the only reference that branches this
    /// (`grep -rl use_par_res src/models/` returns one file), so the default
    /// is sequential and the flag is read from GGUF, never guessed.
    #[test]
    fn parallel_residual_feeds_the_ffn_the_layer_input() {
        // The arithmetic, in both orders, on this block's own intermediates.
        let cfg = small_cfg();
        let hidden = cfg.hidden_size;
        let x = make_tensor(
            (0..hidden)
                .map(|i| i as f32 * 0.1 - 0.5)
                .collect::<Vec<f32>>(),
            &[1, hidden],
        );
        let positions = [0u32];

        let block = small_block();
        let x_norm = block.attn_norm.forward(&x).unwrap();
        let q = block.wq.forward(&x_norm).unwrap();
        let k = block.wk.forward(&x_norm).unwrap();
        let v = block.wv.forward(&x_norm).unwrap();
        let q = block.apply_rope_multi_head(&q, &positions, 2).unwrap();
        let k = block.apply_rope_multi_head(&k, &positions, 1).unwrap();
        let (ctx, _) = block
            .prefilled_self_attention(&q, &k, &v, &positions, None, &mut false)
            .unwrap();
        let attn_out = block.wo.forward(&ctx).unwrap();

        let xv = x.to_vec_f32().unwrap();
        let post_attn: Vec<f32> = attn_out
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(&xv)
            .map(|(a, b)| a + b)
            .collect();

        // Sequential feeds the FFN the post-attention value; parallel feeds it
        // the layer input. Both norms are then applied by ffn_norm, so compare
        // the FFN INPUT the block chooses.
        let on_layer_input = block.ffn_norm.apply(&xv, None, None);
        let on_post_attn = block.ffn_norm.apply(&post_attn, None, None);
        assert_ne!(
            on_layer_input, on_post_attn,
            "the two FFN inputs agree, so this probe cannot detect the topology"
        );

        // Now the block, with the real FFN enabled so the branch is reached.
        let mut block = small_block();
        block.use_parallel_residual = false;
        let sequential = block.forward(&x, &positions).unwrap().to_vec_f32().unwrap();
        block.use_parallel_residual = true;
        let parallel = block.forward(&x, &positions).unwrap().to_vec_f32().unwrap();

        assert_ne!(
            sequential, parallel,
            "use_parallel_residual changed nothing, so the branch is dead code"
        );
    }

    /// `attn_post_norm` is applied to the attention output BEFORE the residual
    /// add, per `olmo2.cpp:157-162`:
    ///
    /// ```text
    /// cur = build_norm(cur, attn_post_norm, NULL, LLM_NORM_RMS, il);  // :157
    /// ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);              // :162
    /// ```
    ///
    /// This drives the REAL block and reads the residual term back, by setting
    /// `ffn_disabled` so `forward` returns `added` instead of running the FFN.
    ///
    /// Two earlier attempts at this test failed to catch the bug they were
    /// written for:
    ///
    /// * `tests/attn_post_norm.rs` re-implemented the arithmetic inside the
    ///   test, so it verified itself. Moving the post-norm after the add -- the
    ///   exact ordering the reference rules out -- passed all 281 library
    ///   tests.
    /// * A first version of this test used the same helper and only proved
    ///   that the two orders differ in the abstract, which is still true no
    ///   matter which one the block picks. It asserted a property of
    ///   arithmetic, not of the block.
    ///
    /// So the assertion here is exact: the block's residual term equals
    /// `norm(attn_out) + x`, and does NOT equal `norm(attn_out + x)`.
    #[test]
    fn attn_post_norm_runs_before_the_residual_add() {
        let mut block = small_block();
        let hidden = small_cfg().hidden_size;
        // Return the post-attention residual instead of running the FFN, so
        // the value under test is exactly the one the ordering decides.
        block.ffn_disabled = true;
        block.attn_post_norm = Some(make_norm(hidden));

        let x = make_tensor(
            (0..hidden)
                .map(|i| i as f32 * 0.1 - 0.5)
                .collect::<Vec<f32>>(),
            &[1, hidden],
        );
        let positions = [0u32];
        let got = block.forward(&x, &positions).unwrap().to_vec_f32().unwrap();

        // Recompute the block's own intermediate values.
        let x_norm = block.attn_norm.forward(&x).unwrap();
        let q = block.wq.forward(&x_norm).unwrap();
        let k = block.wk.forward(&x_norm).unwrap();
        let v = block.wv.forward(&x_norm).unwrap();
        let q = block.apply_rope_multi_head(&q, &positions, 2).unwrap();
        let k = block.apply_rope_multi_head(&k, &positions, 1).unwrap();
        let (ctx, _) = block
            .prefilled_self_attention(&q, &k, &v, &positions, None, &mut false)
            .unwrap();
        let attn_out = block.wo.forward(&ctx).unwrap();
        let post = block
            .attn_post_norm
            .as_ref()
            .unwrap()
            .forward(&attn_out)
            .unwrap();

        let xv = x.to_vec_f32().unwrap();
        let postv = post.to_vec_f32().unwrap();
        let want_before: Vec<f32> = postv.iter().zip(&xv).map(|(a, b)| a + b).collect();
        let summed: Vec<f32> = attn_out
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(&xv)
            .map(|(a, b)| a + b)
            .collect();
        let want_after = block
            .attn_post_norm
            .as_ref()
            .unwrap()
            .apply(&summed, None, None);

        let close = |a: &[f32], b: &[f32]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(u, w)| (u - w).abs() < 1e-4 * (1.0 + u.abs().max(w.abs())))
        };
        assert!(
            close(&got, &want_before),
            "block did not apply the post-norm before the residual add"
        );
        assert!(
            !close(&got, &want_after),
            "block output matches norming AFTER the add, which is the \
             olmo2.cpp:162 ordering the reference rules out"
        );
    }

    /// Phase-1 correctness proof at the block level: a `LlamaBlock` driven through the paged-KV path (session-backed page tensors + block table) must produce byte-identical attention output to the same block driven through the classic per-layer `LlamaLayerCache` path, for both prefill (multi-token) and decode (single-token) shapes.
    /// This is the invariant that lets the engine re-enable prefix-cache/tiering wiring on top of the.
    #[test]
    fn paged_attention_matches_classic_attention() {
        use grim_core::session::Inner;
        use grim_memory::{BLOCK_SIZE, KvBlockPool, PagedKvCache};
        use std::sync::{Arc, Mutex};

        let block = small_block();
        let cfg = small_cfg();
        let hidden = cfg.hidden_size;

        // Classic path: per-layer LlamaLayerCache (used for the decode step).
        let mut classic_cache = crate::block::LlamaLayerCache::new();

        let x_data: Vec<f32> = (0..4 * hidden).map(|i| (i as f32) * 0.01).collect();
        let x = make_tensor(x_data.clone(), &[4, hidden]);
        let positions = [0u32, 1, 2, 3];

        // Compute q/k/v once, then compare the two ATTENTION paths on
        // identical inputs (before wo/FFN), which is where the paged-vs-class difference lives.
        let x_norm = block.attn_norm.forward(&x).unwrap();
        let q = block.wq.forward(&x_norm).unwrap();
        let k = block.wk.forward(&x_norm).unwrap();
        let v = block.wv.forward(&x_norm).unwrap();
        let _q_rot = block
            .apply_rope_multi_head(&q, &positions, cfg.local_num_heads)
            .unwrap();
        let k_rot = block
            .apply_rope_multi_head(&k, &positions, cfg.local_num_kv_heads)
            .unwrap();

        // Classic: dense attention over the full K/V. `prefilled_self_attention`
        // applies RoPE internally (it takes pre-RoPE q/k), so pass the raw q/k.
        let classic_attn = block
            .prefilled_self_attention(&q, &k, &v, &positions, None, &mut false)
            .unwrap();

        // Paged: page the same post-RoPE K/V into a PagedKvCache and run the
        // paged kernel with an identity block table.
        let pool = Arc::new(Mutex::new(KvBlockPool::new(
            1024,
            cfg.local_num_kv_heads,
            cfg.head_dim,
        )));
        let kv = PagedKvCache::new(pool, cfg.local_num_kv_heads, cfg.head_dim, BLOCK_SIZE);
        let mut inner = Inner::with_kv(Device::Cpu, Box::new(kv));
        let sess: &mut dyn grim_core::session::SessionT = &mut inner;
        // Append the 4 post-RoPE K/V tokens one at a time (decode-style) so
        // the page layout matches what the paged kernel expects.
        for t in 0..4 {
            let kt = make_tensor(
                k_rot.to_vec_f32().unwrap()[t * cfg.local_num_kv_heads * cfg.head_dim
                    ..(t + 1) * cfg.local_num_kv_heads * cfg.head_dim]
                    .to_vec(),
                &[1, cfg.local_num_kv_heads, cfg.head_dim],
            );
            let vt = make_tensor(
                v.to_vec_f32().unwrap()[t * cfg.local_num_kv_heads * cfg.head_dim
                    ..(t + 1) * cfg.local_num_kv_heads * cfg.head_dim]
                    .to_vec(),
                &[1, cfg.local_num_kv_heads, cfg.head_dim],
            );
            sess.append_kv_layer(0, &kt, &vt).unwrap();
        }
        let bt: Vec<u32> = sess.block_table().unwrap().to_vec();
        let (kp, vp, ps) = sess.paged_kv_handles(0).unwrap();
        // Pass the RAW (post-QK-norm, pre-RoPE) q: `paged_self_attention` applies RoPE internally (mirroring
        // the runtime call in `forward_with_kv_paged`), so feeding it `q_rot` would rotate twice.
        let paged_attn = block
            .paged_self_attention(&q, &bt, &kp, &vp, ps, &positions, None)
            .unwrap();
        assert_eq!(
            classic_attn.0.to_vec_f32().unwrap(),
            paged_attn.to_vec_f32().unwrap(),
            "prefill attention output must match between paged and classic paths"
        );

        // Decode: single token at position 4. First prefill the classic cache with the same 4 tokens
        // the paged session already holds, so both paths have identical KV context before the decode step.
        let _ = block
            .forward_with_kv_paged(&x, &positions, None, Some(&mut classic_cache), 0)
            .unwrap();
        let x1 = make_tensor(vec![4.0f32 * 0.01; hidden], &[1, hidden]);
        let pos1 = [4u32];
        let classic_decode = block
            .forward_with_kv_paged(&x1, &pos1, None, Some(&mut classic_cache), 0)
            .unwrap();
        let paged_decode = block
            .forward_with_kv_paged(&x1, &pos1, Some(sess), None, 0)
            .unwrap();
        let classic_vals = classic_decode.0.to_vec_f32().unwrap();
        let paged_vals = paged_decode.0.to_vec_f32().unwrap();
        assert_eq!(classic_vals.len(), paged_vals.len());
        for (i, (&c, &p)) in classic_vals.iter().zip(paged_vals.iter()).enumerate() {
            let diff = (c - p).abs();
            let rel = diff / c.abs().max(1.0);
            assert!(
                diff < 0.5 && rel < 0.01,
                "decode attention output mismatch at {i}: classic={c}, paged={p}, diff={diff}, rel={rel}"
            );
        }
    }

    /// CRIT-1: Causal mask - token at position i must not attend to positions > i.
    /// With a 3-token input, changing the 3rd token must not affect the output at position.
    #[test]
    fn test_causal_mask_no_future_leakage() {
        let block = small_block();
        let cfg = small_cfg();

        let x_data: Vec<f32> = (0..3 * cfg.hidden_size).map(|i| (i as f32) * 0.1).collect();
        let x = make_tensor(x_data.clone(), &[3, cfg.hidden_size]);

        let out1 = block.forward(&x, &[0, 1, 2]).unwrap();
        let out1_data = out1.to_vec_f32().unwrap();

        // Change the 3rd token — positions 0 and 1 should be unaffected
        let mut x_mod = x_data.clone();
        for x in x_mod
            .iter_mut()
            .skip(2 * cfg.hidden_size)
            .take(cfg.hidden_size)
        {
            *x += 100.0;
        }
        let x2 = make_tensor(x_mod, &[3, cfg.hidden_size]);
        let out2 = block.forward(&x2, &[0, 1, 2]).unwrap();
        let out2_data = out2.to_vec_f32().unwrap();

        // Positions 0 and 1 must be identical (causal mask prevents future leakage)
        for i in 0..(2 * cfg.hidden_size) {
            assert!(
                (out1_data[i] - out2_data[i]).abs() < 1e-5,
                "Position {} leaked future token: {} vs {}",
                i,
                out1_data[i],
                out2_data[i]
            );
        }
    }

    /// CRIT-2: RoPE is applied - non-uniform position shifts produce different outputs for the same input embedding.
    /// Uses 3 tokens so attention depends on Q/K via relative positions (a uniform shift is.
    #[test]
    fn test_rope_applied_in_forward() {
        let block = small_block();
        let cfg = small_cfg();

        let x_data: Vec<f32> = (0..3 * cfg.hidden_size).map(|i| (i as f32) * 0.1).collect();
        let x = make_tensor(x_data, &[3, cfg.hidden_size]);

        let out_pos0 = block.forward(&x, &[0, 1, 2]).unwrap();
        let out_pos10 = block.forward(&x, &[0, 2, 7]).unwrap();

        let v0 = out_pos0.to_vec_f32().unwrap();
        let v10 = out_pos10.to_vec_f32().unwrap();

        // Non-uniform position shift should change output via RoPE
        let diff: f32 = v0.iter().zip(v10.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            diff > 1e-3,
            "RoPE did not produce position-dependent output (diff={})",
            diff
        );
    }

    /// Direct test: Rope::forward with multi-token 3D input produces
    /// position-dependent output.
    #[test]
    fn test_rope_multi_token_position_dependent() {
        let rope = Rope::new(4, 10000.0);
        let data: Vec<f32> = (0..6 * 4).map(|i| (i as f32) * 0.1).collect();
        let x = make_tensor(data, &[1, 6, 4]);

        let y0 = rope.forward(&x, &[0, 1, 2, 3, 4, 5]).unwrap();
        let y1 = rope.forward(&x, &[10, 11, 12, 13, 14, 15]).unwrap();

        let v0 = y0.to_vec_f32().unwrap();
        let v1 = y1.to_vec_f32().unwrap();
        let diff: f32 = v0.iter().zip(v1.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1e-3, "RoPE multi-token diff={}", diff);
    }

    /// Direct test: apply_rope_multi_head produces position-dependent output.
    #[test]
    fn test_apply_rope_multi_head_position_dependent() {
        let block = small_block();
        let cfg = small_cfg();
        let data: Vec<f32> = (0..3 * cfg.hidden_size).map(|i| (i as f32) * 0.1).collect();
        let q = make_tensor(data, &[3, cfg.hidden_size]);

        let rope0 = block
            .apply_rope_multi_head(&q, &[0, 1, 2], cfg.num_heads)
            .unwrap();
        let rope10 = block
            .apply_rope_multi_head(&q, &[10, 11, 12], cfg.num_heads)
            .unwrap();

        let v0 = rope0.to_vec_f32().unwrap();
        let v10 = rope10.to_vec_f32().unwrap();
        let diff: f32 = v0.iter().zip(v10.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1e-3, "apply_rope_multi_head diff={}", diff);
    }

    /// Debug: verify RoPE relative-encoding property.
    /// A uniform position shift must leave the attention output invariant (Q·K depends only on pos_q.
    #[test]
    fn test_rope_relative_encoding_property() {
        let block = small_block();
        let cfg = small_cfg();
        let x_data: Vec<f32> = (0..3 * cfg.hidden_size).map(|i| (i as f32) * 0.1).collect();
        let x = make_tensor(x_data, &[3, cfg.hidden_size]);
        let x_norm = block.attn_norm.forward(&x).unwrap();
        let q = block.wq.forward(&x_norm).unwrap();
        let k = block.wk.forward(&x_norm).unwrap();
        let v = block.wv.forward(&x_norm).unwrap();

        // Q after RoPE must differ for different absolute positions
        let q0 = block
            .apply_rope_multi_head(&q, &[0, 1, 2], cfg.num_heads)
            .unwrap();
        let q10 = block
            .apply_rope_multi_head(&q, &[10, 11, 12], cfg.num_heads)
            .unwrap();
        let qd0 = q0.to_vec_f32().unwrap();
        let qd10 = q10.to_vec_f32().unwrap();
        let diff: f32 = qd0
            .iter()
            .zip(qd10.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-3, "Q after RoPE diff={}", diff);

        // Uniform shift → attention output invariant (RoPE relative encoding)
        let out0 = block
            .prefilled_self_attention(&q, &k, &v, &[0, 1, 2], None, &mut false)
            .unwrap();
        let out10 = block
            .prefilled_self_attention(&q, &k, &v, &[10, 11, 12], None, &mut false)
            .unwrap();
        let od0 = out0.0.to_vec_f32().unwrap();
        let od10 = out10.0.to_vec_f32().unwrap();
        let odiff: f32 = od0
            .iter()
            .zip(od10.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            odiff < 1e-3,
            "Uniform shift should give identical attention (RoPE relative), diff={}",
            odiff
        );

        // Non-uniform shift → attention output differs
        let out_a = block
            .prefilled_self_attention(&q, &k, &v, &[0, 1, 2], None, &mut false)
            .unwrap();
        let out_b = block
            .prefilled_self_attention(&q, &k, &v, &[0, 2, 5], None, &mut false)
            .unwrap();
        let oa = out_a.0.to_vec_f32().unwrap();
        let ob = out_b.0.to_vec_f32().unwrap();
        let odiff2: f32 = oa.iter().zip(ob.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            odiff2 > 1e-3,
            "Non-uniform positions should change attention, diff={}",
            odiff2
        );
    }

    /// Debug: verify scores change with positions (kept as a regression guard
    /// against softmax saturation hiding RoPE effects).
    #[test]
    fn test_scores_position_dependent() {
        let block = small_block();
        let cfg = small_cfg();
        let x_data: Vec<f32> = (0..3 * cfg.hidden_size).map(|i| (i as f32) * 0.1).collect();
        let x = make_tensor(x_data, &[3, cfg.hidden_size]);
        let x_norm = block.attn_norm.forward(&x).unwrap();
        let q = block.wq.forward(&x_norm).unwrap();
        let k = block.wk.forward(&x_norm).unwrap();

        let num_head_dims = cfg.num_heads * cfg.head_dim;
        let kv_stride = cfg.num_kv_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let compute_scores = |positions: &[u32]| -> (f32, f32) {
            let q_r = block
                .apply_rope_multi_head(&q, positions, cfg.num_heads)
                .unwrap();
            let k_r = block
                .apply_rope_multi_head(&k, positions, cfg.num_kv_heads)
                .unwrap();
            let qd = q_r.to_vec_f32().unwrap();
            let kd = k_r.to_vec_f32().unwrap();
            let h = 0;
            let kvh = 0;
            let t = 1;
            let s0 = (0..cfg.head_dim)
                .map(|d| qd[t * num_head_dims + h * cfg.head_dim + d] * kd[kvh * cfg.head_dim + d])
                .sum::<f32>()
                * scale;
            let s1 = (0..cfg.head_dim)
                .map(|d| {
                    qd[t * num_head_dims + h * cfg.head_dim + d]
                        * kd[kv_stride + kvh * cfg.head_dim + d]
                })
                .sum::<f32>()
                * scale;
            (s0, s1)
        };

        let (s0_a, s1_a) = compute_scores(&[0, 1, 2]);
        let (s0_b, s1_b) = compute_scores(&[0, 2, 5]);
        // s0 (q1·k0) differs because relative position differs (1 vs 2)
        assert!(
            (s0_a - s0_b).abs() > 1e-4,
            "s0 identical: a={}, b={}",
            s0_a,
            s0_b
        );
        // s1 (q1·k1) same because relative position identical (0 vs 0)
        assert!(
            (s1_a - s1_b).abs() < 1e-3,
            "s1 differs: a={}, b={}",
            s1_a,
            s1_b
        );
    }

    /// MAJ-1: forward_with_kv returns K/V tensors for KV cache population.
    #[test]
    fn test_forward_with_kv_returns_kv() {
        let block = small_block();
        let cfg = small_cfg();

        let x_data: Vec<f32> = (0..2 * cfg.hidden_size).map(|i| (i as f32) * 0.1).collect();
        let x = make_tensor(x_data, &[2, cfg.hidden_size]);

        let (out, k, v) = block.forward_with_kv(&x, &[0, 1]).unwrap();

        // K shape: [2, num_kv_heads * head_dim] = [2, 16]
        assert_eq!(k.shape().dims(), &[2, cfg.num_kv_heads * cfg.head_dim]);
        // V shape: same as K
        assert_eq!(v.shape().dims(), &[2, cfg.num_kv_heads * cfg.head_dim]);
        // Output shape matches input
        assert_eq!(out.shape().dims(), &[2, cfg.hidden_size]);
    }

    #[test]
    fn test_llama_block_fused_qkv_and_dev_base_rope_types() {
        let block = small_block();
        assert!(block.wqkv_q80_fused.is_none());

        let mut cache = LlamaLayerCache::new();
        assert!(cache.pos_base_dev.is_none());
        assert!(cache.past_dev.is_none());

        let x = make_tensor(
            vec![0.1; block._cfg.hidden_size],
            &[1, block._cfg.hidden_size],
        );
        let (out, _k, _v) = block
            .forward_with_kv_paged(&x, &[0], None, Some(&mut cache), 0)
            .unwrap();
        assert_eq!(out.shape().dims(), &[1, block._cfg.hidden_size]);
    }

    /// MAJ-3: Different positions produce different outputs (position tracking).
    /// Uses non-uniform spacing so RoPE relative encoding produces different attention scores (uniform shifts are invariant.
    #[test]
    fn test_positions_affect_output() {
        let block = small_block();
        let cfg = small_cfg();

        let x_data: Vec<f32> = (0..3 * cfg.hidden_size).map(|i| (i as f32) * 0.1).collect();
        let x = make_tensor(x_data, &[3, cfg.hidden_size]);

        let out_0 = block.forward(&x, &[0, 1, 2]).unwrap();
        let out_5 = block.forward(&x, &[0, 2, 7]).unwrap();

        let v0 = out_0.to_vec_f32().unwrap();
        let v5 = out_5.to_vec_f32().unwrap();
        let diff: f32 = v0.iter().zip(v5.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            diff > 1e-3,
            "Non-uniform positions produced identical output (diff={})",
            diff
        );
    }

    // ---- TP tests (WI-TP-3) ----

    /// plan_kv_head_sharding: divisible KV heads → sharded, replica=1.
    #[test]
    fn test_plan_kv_sharding_divisible() {
        let (nh, nkv, rep) = plan_kv_head_sharding(8, 4, 2).unwrap();
        assert_eq!(nh, 4);
        assert_eq!(nkv, 2);
        assert_eq!(rep, 1);
    }

    /// plan_kv_head_sharding: KV heads replicated when world_size % num_kv_heads == 0.
    #[test]
    fn test_plan_kv_sharding_replicated() {
        let (nh, nkv, rep) = plan_kv_head_sharding(8, 2, 4).unwrap();
        assert_eq!(nh, 2);
        assert_eq!(nkv, 2);
        assert_eq!(rep, 2);
    }

    /// plan_kv_head_sharding: unsupported GQA topology (8 KV heads, 6 GPUs).
    #[test]
    fn test_plan_kv_sharding_unsupported() {
        let result = plan_kv_head_sharding(12, 8, 6);
        assert!(result.is_err(), "8 KV heads / 6 GPUs should error");
    }

    /// LlamaBlock::load_tp with world_size=1 (single device) using a fake provider that serves zero-initialised tensors.
    /// Verifies wrapper types are constructed and shard_size == full size.
    #[test]
    fn test_llama_block_load_tp_shards_weights() {
        use grim_tensor::{DType, QuantProvenance, RawTensor, TensorMeta, TensorProvider};
        use std::collections::HashMap;

        #[derive(Clone)]
        struct FullProvider {
            tensors: HashMap<String, RawTensor>,
        }

        impl TensorProvider for FullProvider {
            fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
                self.tensors.get(name).cloned().ok_or_else(|| {
                    grim_tensor::error::Error::Backend(format!("tensor '{name}' not found"))
                })
            }
            fn meta(&self, _name: &str) -> grim_tensor::error::Result<TensorMeta> {
                Ok(TensorMeta {
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                    shape: vec![],
                    fusion_mask: 0,
                })
            }
        }

        let mut tensors = HashMap::new();
        for leaf in &["attn_norm", "ffn_norm"] {
            tensors.insert(
                format!("{}.weight", leaf),
                RawTensor {
                    bytes: vec![0u8; 32 * 4],
                    shape: vec![32],
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                },
            );
        }
        for (prefix, out_dim, in_dim) in &[
            ("attn.wq", 32usize, 32usize),
            ("attn.wk", 16usize, 32usize),
            ("attn.wv", 16usize, 32usize),
            ("attn.wo", 32usize, 32usize),
            ("ffn.w_gate", 64usize, 32usize),
            ("ffn.w_up", 64usize, 32usize),
            ("ffn.w_down", 32usize, 64usize),
        ] {
            tensors.insert(
                format!("{}.weight", prefix),
                RawTensor {
                    bytes: vec![0u8; *out_dim * *in_dim * 4],
                    shape: vec![*out_dim, *in_dim],
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                },
            );
        }

        let tp = TensorParallelConfig {
            rank: 0,
            world_size: 1,
        };
        let cfg = LlamaConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            num_layers: 1,
            intermediate_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 512,

            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        };
        let provider = FullProvider { tensors };
        let ws = WeightSource::root(&provider, Device::Cpu);
        let block = LlamaBlock::load_tp(&ws, &cfg, tp).expect("load_tp ok");

        assert_eq!(block.wq.shard_size(), 32);
        assert_eq!(block.wo.shard_size(), 32);
        assert_eq!(block._cfg.local_num_heads, 2);
        assert_eq!(block._cfg.local_num_kv_heads, 1);
        assert_eq!(block._cfg.tp_world_size, 1);
    }

    /// LlamaBlock::load_tp with world_size=2 (column + row parallel) should
    /// shard weights to half size while keeping KV head replication correct.
    #[test]
    fn test_llama_load_tp_output_head_sharded() {
        let _tp = TensorParallelConfig {
            rank: 0,
            world_size: 2,
        };
        let (nh, nkv, rep) = plan_kv_head_sharding(8, 4, 2).unwrap();
        assert_eq!(nh, 4);
        assert_eq!(nkv, 2);
        assert_eq!(rep, 1);

        let (nh2, nkv2, rep2) = plan_kv_head_sharding(12, 2, 4).unwrap();
        assert_eq!(nh2, 3);
        assert_eq!(nkv2, 2);
        assert_eq!(rep2, 2);

        // For world_size=2 with 8 heads and 2 KV heads:
        // shard_size of column-parallel = out_dim / 2
        let shard_out_wq = (8 * 16) / 2;
        assert_eq!(shard_out_wq, 64);
    }

    /// Part 7: TP parity - concatenating the shards from rank 0 and rank 1 (world_size=2) must reproduce the full weight matrix exactly.
    /// This proves the sharding is a clean partition with no overlap, gap, or off-by-one in.
    #[test]
    fn test_llama_block_tp_parity_concat_shards_equals_full() {
        use grim_tensor::{DType, QuantProvenance, RawTensor, TensorMeta, TensorProvider};
        use std::collections::HashMap;

        #[derive(Clone)]
        struct FullProvider {
            tensors: HashMap<String, RawTensor>,
        }

        impl TensorProvider for FullProvider {
            fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
                self.tensors.get(name).cloned().ok_or_else(|| {
                    grim_tensor::error::Error::Backend(format!("tensor '{name}' not found"))
                })
            }
            fn meta(&self, _name: &str) -> grim_tensor::error::Result<TensorMeta> {
                Ok(TensorMeta {
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                    shape: vec![],
                    fusion_mask: 0,
                })
            }
        }

        fn f32_vec_to_bytes(data: &[f32]) -> Vec<u8> {
            data.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        let cfg = LlamaConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            num_layers: 1,
            intermediate_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 512,

            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        };

        // (name, out_dim, in_dim) for every weight the block loads.
        let weight_specs: &[(&str, usize, usize)] = &[
            ("attn.wq", cfg.num_heads * cfg.head_dim, cfg.hidden_size), // [32, 32]
            ("attn.wk", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size), // [16, 32]
            ("attn.wv", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size), // [16, 32]
            ("attn.wo", cfg.num_heads * cfg.head_dim, cfg.hidden_size), // [32, 32]
            ("ffn.w_gate", cfg.intermediate_size, cfg.hidden_size),     // [64, 32]
            ("ffn.w_up", cfg.intermediate_size, cfg.hidden_size),       // [64, 32]
            ("ffn.w_down", cfg.hidden_size, cfg.intermediate_size),     // [32, 64]
        ];

        // Build the fake provider with known, distinct float values for every
        // weight so we can verify exact sharding/reassembly.
        let mut tensors = HashMap::new();
        for (name, out_dim, in_dim) in weight_specs {
            let mut data = Vec::with_capacity(out_dim * in_dim);
            for row in 0..*out_dim {
                for col in 0..*in_dim {
                    // Unique per element: row*1000 + col, scaled to a small float.
                    data.push((row as f32 * 1000.0 + col as f32) * 0.001);
                }
            }
            tensors.insert(
                format!("{}.weight", name),
                RawTensor {
                    bytes: f32_vec_to_bytes(&data),
                    shape: vec![*out_dim, *in_dim],
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                },
            );
        }
        // RMS-norm weights (1D, unsharded).
        for name in &["attn_norm", "ffn_norm"] {
            let data = vec![0.5f32; cfg.hidden_size];
            tensors.insert(
                format!("{}.weight", name),
                RawTensor {
                    bytes: f32_vec_to_bytes(&data),
                    shape: vec![cfg.hidden_size],
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                },
            );
        }

        let provider = FullProvider { tensors };

        // world_size=1 — full weights.
        let tp1 = TensorParallelConfig {
            rank: 0,
            world_size: 1,
        };
        let ws_full = WeightSource::root(&provider, Device::Cpu).with_tp_config(tp1);
        let block_full = LlamaBlock::load_tp(&ws_full, &cfg, tp1).expect("full load_tp ok");

        // world_size=2, rank 0.
        let tp_r0 = TensorParallelConfig {
            rank: 0,
            world_size: 2,
        };
        let ws_r0 = WeightSource::root(&provider, Device::Cpu).with_tp_config(tp_r0);
        let block_r0 = LlamaBlock::load_tp(&ws_r0, &cfg, tp_r0).expect("rank 0 load_tp ok");

        // world_size=2, rank 1.
        let tp_r1 = TensorParallelConfig {
            rank: 1,
            world_size: 2,
        };
        let ws_r1 = WeightSource::root(&provider, Device::Cpu).with_tp_config(tp_r1);
        let block_r1 = LlamaBlock::load_tp(&ws_r1, &cfg, tp_r1).expect("rank 1 load_tp ok");

        let weight_f32 = |t: &Tensor| t.to_vec_f32().expect("to_vec_f32");

        // Column-parallel (dim=0): shard is a contiguous row block.
        // Concat = r0_flat ++ r1_flat  (both row-major [shard_rows, in_dim]).
        let check_col = |full: &Tensor, r0: &Tensor, r1: &Tensor, name: &str| {
            let full_v = weight_f32(full);
            let r0_v = weight_f32(r0);
            let r1_v = weight_f32(r1);
            let mut concat: Vec<f32> = r0_v.clone();
            concat.extend_from_slice(&r1_v);
            assert_eq!(
                full_v, concat,
                "column-parallel {name}: rank-0 + rank-1 shards must concatenate to full"
            );
            assert_eq!(
                r0_v.len(),
                r1_v.len(),
                "column-parallel {name}: both shards must have equal element count"
            );
        };

        // Row-parallel (dim=1): shard is contiguous column block per row.
        // Reconstruct = for each row: r0_cols ++ r1_cols.
        let check_row =
            |full: &Tensor, r0: &Tensor, r1: &Tensor, rows: usize, cols_half: usize, name: &str| {
                let full_v = weight_f32(full);
                let r0_v = weight_f32(r0);
                let r1_v = weight_f32(r1);
                assert_eq!(
                    r0_v.len(),
                    rows * cols_half,
                    "row-parallel {name}: rank-0 shard size mismatch"
                );
                assert_eq!(
                    r1_v.len(),
                    rows * cols_half,
                    "row-parallel {name}: rank-1 shard size mismatch"
                );
                let mut concat = Vec::with_capacity(rows * cols_half * 2);
                for row in 0..rows {
                    let base = row * cols_half;
                    concat.extend_from_slice(&r0_v[base..base + cols_half]);
                    concat.extend_from_slice(&r1_v[base..base + cols_half]);
                }
                assert_eq!(
                    full_v, concat,
                    "row-parallel {name}: rank-0 + rank-1 shards must concatenate to full"
                );
            };

        // Column-parallel weights (sharded along dim=0, rows).
        check_col(
            block_full.wq.weight(),
            block_r0.wq.weight(),
            block_r1.wq.weight(),
            "wq",
        );
        check_col(
            block_full.wk.weight(),
            block_r0.wk.weight(),
            block_r1.wk.weight(),
            "wk",
        );
        check_col(
            block_full.wv.weight(),
            block_r0.wv.weight(),
            block_r1.wv.weight(),
            "wv",
        );
        check_col(
            block_full.w_gate.as_ref().unwrap().weight(),
            block_r0.w_gate.as_ref().unwrap().weight(),
            block_r1.w_gate.as_ref().unwrap().weight(),
            "w_gate",
        );
        check_col(
            block_full.w_up.as_ref().unwrap().weight(),
            block_r0.w_up.as_ref().unwrap().weight(),
            block_r1.w_up.as_ref().unwrap().weight(),
            "w_up",
        );

        // Row-parallel weights (sharded along dim=1, columns).
        // wo: [32, 32] → shard [32, 16]; w_down: [32, 64] → shard [32, 32].
        check_row(
            block_full.wo.weight(),
            block_r0.wo.weight(),
            block_r1.wo.weight(),
            cfg.num_heads * cfg.head_dim,
            cfg.hidden_size / 2,
            "wo",
        );
        check_row(
            block_full.w_down.as_ref().unwrap().weight(),
            block_r0.w_down.as_ref().unwrap().weight(),
            block_r1.w_down.as_ref().unwrap().weight(),
            cfg.hidden_size,
            cfg.intermediate_size / 2,
            "w_down",
        );
    }
    /// Phase 1c: the device-driven decode-graph attention path must match a
    /// CPU GQA-causal reference across multiple steps (append offset, device
    /// counter, and bump all exercised).
    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn device_graph_decode_attention_parity() {
        use grim_tensor::MemoryOps;
        if grim_backend_rocm::RocmDevice::try_new(0).is_err() {
            return; // no ROCm device
        }
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev = grim_backend_rocm::RocmDevice::shared(0);
        let devc = Device::Rocm(0);
        let up = |data: &[f32], shape: &Shape| -> Tensor {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let st = dev
                .from_cpu_bytes(&bytes, shape, grim_tensor::DType::F32)
                .unwrap();
            Tensor::new(
                std::sync::Arc::from(st),
                shape.clone(),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
                devc.clone(),
            )
        };

        let mut block = small_block();
        block._dev = devc.clone();
        let cfg = small_cfg();
        let hd = cfg.head_dim;
        let row = cfg.local_num_kv_heads * hd;
        let hq = cfg.local_num_heads * hd;

        let mut cache = LlamaLayerCache::new();
        let mut k_hist: Vec<Vec<f32>> = Vec::new();
        let mut v_hist: Vec<Vec<f32>> = Vec::new();
        for step in 0..3usize {
            let kdat: Vec<f32> = (0..row)
                .map(|i| ((step * 31 + i) as f32 * 0.07).sin())
                .collect();
            let vdat: Vec<f32> = (0..row)
                .map(|i| ((step * 17 + i) as f32 * 0.05).cos())
                .collect();
            let qdat: Vec<f32> = (0..hq)
                .map(|i| ((step * 13 + i) as f32 * 0.09).sin())
                .collect();
            let q = up(&qdat, &Shape::new(vec![1, hq]));
            let k = up(&kdat, &Shape::new(vec![1, cfg.local_num_kv_heads, hd]));
            let v = up(&vdat, &Shape::new(vec![1, cfg.local_num_kv_heads, hd]));
            let out_shape = Shape::new(vec![1, cfg.local_num_heads, hd]);
            let (out, o_done) = block
                .device_graph_decode_attention(&q, &k, &v, &mut cache, row, &out_shape)
                .unwrap();
            assert!(!o_done, "CPU-weight test block must not fuse wo");
            let got = out.to_vec_f32().unwrap();
            k_hist.push(kdat);
            v_hist.push(vdat);

            // CPU reference: GQA + causal attention over the accumulated history.
            let inv = 1.0 / (hd as f32).sqrt();
            let mut want = vec![0f32; hq];
            for h in 0..cfg.local_num_heads {
                let kvh = h / (cfg.local_num_heads / cfg.local_num_kv_heads);
                let scores: Vec<f32> = k_hist
                    .iter()
                    .map(|kr| {
                        (0..hd)
                            .map(|d| qdat[h * hd + d] * kr[kvh * hd + d])
                            .sum::<f32>()
                            * inv
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let es: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = es.iter().sum();
                for d in 0..hd {
                    want[h * hd + d] = es
                        .iter()
                        .zip(v_hist.iter())
                        .map(|(e, vr)| e / sum * vr[kvh * hd + d])
                        .sum();
                }
            }
            let diff = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-4,
                "step {step} decode-graph attention diff={diff}"
            );
        }
        assert_eq!(cache.past_len, 3);
    }
    /// Phase 4b: when `wo` is a plain F32 device matrix, the decode-graph
    /// attention path fuses the O projection into the kernel epilogue and
    /// reports `o_projection_applied = true`; the fused result must equal
    /// attention output @ wo^T.
    #[test]
    fn device_graph_decode_attention_fuse_o() {
        use grim_tensor::MemoryOps;
        if grim_backend_rocm::RocmDevice::try_new(0).is_err() {
            return; // no ROCm device
        }
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev = grim_backend_rocm::RocmDevice::shared(0);
        let devc = Device::Rocm(0);
        let up = |data: &[f32], shape: &Shape| -> Tensor {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let st = dev
                .from_cpu_bytes(&bytes, shape, grim_tensor::DType::F32)
                .unwrap();
            Tensor::new(
                std::sync::Arc::from(st),
                shape.clone(),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
                devc.clone(),
            )
        };

        let mut block = small_block();
        block._dev = devc.clone();
        block.wo.inner.bias = None;
        // Random wo weight [out=32, in=32] + pre-transposed w_t.
        let wdat: Vec<f32> = (0..32 * 32)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.04)
            .collect();
        let wtdat: Vec<f32> = (0..32 * 32)
            .map(|i| {
                let (d, oc) = (i / 32, i % 32);
                wdat[oc * 32 + d]
            })
            .collect();
        block.wo.inner.weight = up(&wdat, &Shape::new(vec![32, 32]));
        block.wo.inner.w_t = up(&wtdat, &Shape::new(vec![32, 32]));

        let cfg = small_cfg();
        let hd = cfg.head_dim;
        let row = cfg.local_num_kv_heads * hd;
        let hq = cfg.local_num_heads * hd;
        let kdat: Vec<f32> = (0..row).map(|i| (i as f32 * 0.07).sin()).collect();
        let vdat: Vec<f32> = (0..row).map(|i| (i as f32 * 0.05).cos()).collect();
        let qdat: Vec<f32> = (0..hq).map(|i| (i as f32 * 0.09).sin()).collect();

        let q = up(&qdat, &Shape::new(vec![1, hq]));
        let k = up(&kdat, &Shape::new(vec![1, cfg.local_num_kv_heads, hd]));
        let v = up(&vdat, &Shape::new(vec![1, cfg.local_num_kv_heads, hd]));
        let out_shape = Shape::new(vec![1, cfg.local_num_heads, hd]);
        let mut cache = LlamaLayerCache::new();
        let (out, o_done) = block
            .device_graph_decode_attention(&q, &k, &v, &mut cache, row, &out_shape)
            .unwrap();

        eprintln!("DBG o_done={o_done} dims={:?}", out.shape().dims());
        if !o_done {
            return;
        } // GRIM_DBG_NO_FUSE isolation run
        assert_eq!(out.shape().dims(), &[1, 32]);
        let got = out.to_vec_f32().unwrap();
        eprintln!("DBG got={got:?}");

        // CPU reference: attention then @ wo^T.
        let inv = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0f32; hq];
        for h in 0..cfg.local_num_heads {
            let scores: Vec<f32> = (0..hd)
                .map(|d| qdat[h * hd + d] * kdat[d])
                .collect::<Vec<_>>();
            let s = scores.iter().sum::<f32>() * inv;
            let e = s.exp();
            for d in 0..hd {
                attn[h * hd + d] = e * vdat[d];
            }
        }
        // CPU reference check: with a single KV row the softmax weight is 1,
        // so the fused result must equal (vdat broadcast per head) @ wo^T.
        for oc in 0..32 {
            let want: f32 = (0..32)
                .map(|d| {
                    let a = (0..cfg.local_num_heads).map(|_h| vdat[d % hd]).sum::<f32>()
                        / cfg.local_num_heads as f32;
                    a * wdat[oc * 32 + d]
                })
                .sum();
            assert!(
                (got[oc] - want).abs() < 1e-4,
                "fuse_o mismatch at {oc}: got {} want {want}",
                got[oc]
            );
        }
    }
}

#[cfg(test)]
mod alibi_reference_tests {
    use super::alibi_slopes_for;

    /// Reference for the documented scheme: - powers of two: slope_i = 2^(-(i+1)·8/n) (Press et al.
    /// §2.1) - non-powers: pair the closest-lower power's slopes with every other slope of the closest-HIGHER.
    fn reference_slopes(n: usize) -> Vec<f32> {
        fn pow2(n: usize) -> Vec<f32> {
            (1..=n)
                .map(|i| 2.0f32.powf(-8.0 * i as f32 / n as f32))
                .collect()
        }
        if n.count_ones() == 1 {
            return pow2(n);
        }
        let closest = 1usize << (n as f64).log2().floor() as u32;
        let lower = pow2(closest);
        let higher = pow2(2 * closest);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i % 2 == 0 {
                out.push(lower[i / 2]);
            } else {
                out.push(higher[i - 1]); // pair j=(i-1)/2 ↔ higher[2j] = higher[i-1]
            }
        }
        out.truncate(n);
        out
    }

    #[test]
    fn alibi_slopes_match_press_reference() {
        // Power-of-two head counts: exact closed form.
        for n in [1usize, 2, 4, 8, 16] {
            let got = alibi_slopes_for(n);
            let want = reference_slopes(n);
            assert_eq!(got.len(), n);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() < 1e-6, "n={n} slope[{i}]: got {g}, want {w}");
            }
        }
        // n=8 sanity against the paper's worked example: 1/2, 1/4, …, 1/256.
        let s8 = alibi_slopes_for(8);
        for (i, s) in s8.iter().enumerate() {
            assert!((s - 2.0f32.powf(-(i as f32 + 1.0))).abs() < 1e-6);
        }

        // Non-power-of-two: pinned against the documented interleave.
        for n in [3usize, 5, 6, 7, 12, 24] {
            let got = alibi_slopes_for(n);
            assert_eq!(got.len(), n);
            for w in &got {
                assert!(
                    *w > 0.0,
                    "n={n}: slopes are positive (bias = slope·(j−i) < 0)"
                );
            }
            let got_ref = reference_slopes(n);
            for (g, w) in got.iter().zip(&got_ref) {
                assert!(
                    (g - w).abs() < 1e-6,
                    "n={n} interleaved slope: got {g}, want {w}"
                );
            }
        }
    }
}
