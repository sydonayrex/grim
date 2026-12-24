//! ROCm HIP decode graph capture & replay for Qwen3.8-Flash-Next (Q8).
//!
//! Uses string graph keys and `RocmDevice::{begin,end,replay}_graph_capture_force`
//! (mirroring `decode_graph.rs:6237-6267`) without touching `DecodeGraphKey`.
//! PLE lookup, QSA host indexer, and host-staged MoE stay outside captured regions.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_tensor::{Device, Shape, Tensor};

use crate::qwen4exp_gdn_device::{gdn_decode_step_on_device, gdn_sequence_on_device, Qwen38GdnDeviceCache};

static GRAPH_TAG_GEN: AtomicU64 = AtomicU64::new(1);

/// Returns `true` when the inner GDN fast-decode graph arm is on
/// (`GRIM_FLASH_DECODE_GRAPH=1|true`, default off). The switch is parsed by
/// `GraphEnv`, the one place the legacy graph switches are read (see
/// `grim_core::graph_policy`).
#[inline]
pub fn flash_decode_graph_enabled() -> bool {
    grim_core::graph_policy::GraphEnv::from_env().flash
}

/// Tuple key for one Flash-Next GDN decode graph.
///
/// Audit R7: the old key was a `format!` string built per layer per step. The
/// identity is this tuple - `(tag, ordinal, layer, seq_len, MoE arm suffix)` -
/// and only the `RocmDevice` capture boundary (still string-keyed) needs the
/// string form, [`FlashGdnGraphKey::legacy_string`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlashGdnGraphKey {
    /// Per-process graph-state tag: distinct arenas never share a graph.
    pub tag: u64,
    /// Device ordinal the graph runs on.
    pub ordinal: usize,
    /// Transformer layer index.
    pub layer: usize,
    /// Window width: 1 for decode, 2..=8 for a verify window.
    pub seq_len: usize,
    /// Active MoE arm suffix (`_dec` / `_ver` / `_prf`): replay runs no host
    /// code, so a graph captured under one arm must never replay under another.
    pub moe_arm: &'static str,
}

impl FlashGdnGraphKey {
    pub fn new(
        tag: u64,
        ordinal: usize,
        layer: usize,
        seq_len: usize,
        moe_arm: &'static str,
    ) -> Self {
        Self {
            tag,
            ordinal,
            layer,
            seq_len,
            moe_arm,
        }
    }

    /// Key for the current step, carrying the thread's active MoE arm suffix
    /// (`moe_arm::graph_key_suffix`).
    pub fn current(tag: u64, ordinal: usize, layer: usize, seq_len: usize) -> Self {
        Self::new(
            tag,
            ordinal,
            layer,
            seq_len,
            grim_backend_rocm::device::routing::moe_arm::graph_key_suffix(),
        )
    }

    /// The old string key, reproduced exactly. Only the string-keyed
    /// `RocmDevice` capture registry needs it.
    pub fn legacy_string(&self) -> String {
        format!(
            "flash_gdn_{:x}_d{}_l{}_m{}{}",
            self.tag, self.ordinal, self.layer, self.seq_len, self.moe_arm
        )
    }
}

/// Fixed-address device I/O buffers for one window width `seq_len` (Basalt pattern).
#[derive(Debug, Clone)]
pub struct WidthBuffers {
    pub qkv_in: Tensor,
    pub alpha_in: Tensor,
    pub beta_in: Tensor,
    pub gate_in: Tensor,
    pub out_buf: Tensor,
    pub acc_seq_buf: Tensor,
    pub row_qkv: Tensor,
    pub row_alpha: Tensor,
    pub row_beta: Tensor,
}

impl WidthBuffers {
    fn new(
        device: &Device,
        seq_len: usize,
        conv_dim: usize,
        n_v_heads: usize,
        val_dim: usize,
    ) -> Result<Self> {
        let alloc = |shape: Vec<usize>| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            Ok(grim_nn::modules::move_to_device(
                &cpu_tensor(vec![0.0f32; n], Shape::new(shape)),
                device,
            )?)
        };
        Ok(Self {
            qkv_in: alloc(vec![seq_len, conv_dim])?,
            alpha_in: alloc(vec![seq_len, n_v_heads])?,
            beta_in: alloc(vec![seq_len, n_v_heads])?,
            gate_in: alloc(vec![seq_len, val_dim])?,
            out_buf: alloc(vec![seq_len, val_dim])?,
            acc_seq_buf: alloc(vec![seq_len, val_dim])?,
            row_qkv: alloc(vec![1, conv_dim])?,
            row_alpha: alloc(vec![1, n_v_heads])?,
            row_beta: alloc(vec![1, n_v_heads])?,
        })
    }
}

/// Fixed-address device I/O buffers and capture registry for Flash-Next GDN decode graphs,
/// keyed by `(ordinal, layer_idx, seq_len)` following the Basalt `GraphRegistry` pattern.
#[derive(Debug, Clone)]
pub struct FlashDecodeGraphState {
    tag: u64,
    conv_dim: usize,
    n_v_heads: usize,
    val_dim: usize,
    width_bufs: HashMap<(usize, usize), WidthBuffers>,
    captured_layers: HashSet<FlashGdnGraphKey>,
    /// Memoized legacy string keys: the capture registry is string-keyed, but
    /// the string is built once per tuple, never per decode step.
    legacy_keys: HashMap<FlashGdnGraphKey, String>,
}

impl FlashDecodeGraphState {
    pub fn new(
        device: &Device,
        conv_dim: usize,
        n_v_heads: usize,
        val_dim: usize,
    ) -> Result<Self> {
        let mut width_bufs = HashMap::new();
        if let Some(ord) = device.ordinal() {
            width_bufs.insert((ord, 1), WidthBuffers::new(device, 1, conv_dim, n_v_heads, val_dim)?);
        }
        Ok(Self {
            tag: GRAPH_TAG_GEN.fetch_add(1, Ordering::Relaxed),
            conv_dim,
            n_v_heads,
            val_dim,
            width_bufs,
            captured_layers: HashSet::new(),
            legacy_keys: HashMap::new(),
        })
    }

    fn ensure_width(&mut self, device: &Device, ordinal: usize, seq_len: usize) -> Result<&WidthBuffers> {
        let key = (ordinal, seq_len);
        if !self.width_bufs.contains_key(&key) {
            let wb = WidthBuffers::new(
                device,
                seq_len,
                self.conv_dim,
                self.n_v_heads,
                self.val_dim,
            )?;
            self.width_bufs.insert(key, wb);
        }
        Ok(self.width_bufs.get(&key).expect("inserted above"))
    }

    pub fn is_layer_captured(&self, layer_idx: usize) -> bool {
        self.captured_layers
            .iter()
            .any(|k| k.layer == layer_idx && k.seq_len == 1)
    }

    pub fn is_layer_width_captured(&self, ordinal: usize, layer_idx: usize, seq_len: usize) -> bool {
        self.captured_layers
            .iter()
            .any(|k| k.ordinal == ordinal && k.layer == layer_idx && k.seq_len == seq_len)
    }

    /// Memoized legacy string key for `key` (the `RocmDevice` capture registry
    /// is string-keyed). Built once per tuple, never per decode step.
    fn legacy_key(&mut self, key: FlashGdnGraphKey) -> &str {
        self.legacy_keys
            .entry(key)
            .or_insert_with(|| key.legacy_string())
            .as_str()
    }
}

fn as_rocm<'a>(t: &'a Tensor, name: &str) -> Result<&'a grim_backend_rocm::RocmStorage> {
    t.storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| Error::Backend(format!("flash_decode_graph: {name} is not RocmStorage")))
}

/// Captures (on first call) or replays (on subsequent calls) a HIP graph for one
/// Flash-Next GDN decode/verify step (`seq_len >= 1`) using fixed per-width device I/O buffers.
/// Falls back loudly via `[flash-decode-graph] fallback: <reason>` to eager
/// `gdn_decode_step_on_device` / `gdn_sequence_on_device` on any error.
#[allow(clippy::too_many_arguments)]
pub fn capture_or_replay_gdn_step(
    layer_idx: usize,
    qkv: &Tensor,
    conv_w: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    dt_bias: &Tensor,
    ssm_a: &Tensor,
    ssm_norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
    n_v_heads: usize,
    n_k_heads: usize,
    head_dim: usize,
    seq_len: usize,
    cache: &mut Qwen38GdnDeviceCache,
    state: &mut FlashDecodeGraphState,
) -> Result<Tensor> {
    let eager_fallback = |cache: &mut Qwen38GdnDeviceCache| {
        if seq_len <= 1 {
            gdn_decode_step_on_device(
                qkv, conv_w, alpha, beta, dt_bias, ssm_a, ssm_norm_w, gate, eps, n_v_heads,
                n_k_heads, head_dim, cache,
            )
        } else {
            gdn_sequence_on_device(
                qkv, conv_w, alpha, beta, dt_bias, ssm_a, ssm_norm_w, gate, eps, n_v_heads,
                n_k_heads, head_dim, seq_len, cache,
            )
        }
    };
    let ordinal = match qkv.device().ordinal() {
        Some(o) => o,
        None => return eager_fallback(cache),
    };
    let rocm = match grim_backend_rocm::RocmDevice::shared_if_alive(ordinal) {
        Some(d) => d,
        None => {
            eprintln!("[flash-decode-graph] fallback: no live ROCm device {ordinal}");
            return eager_fallback(cache);
        }
    };

    // Never nest a graph capture or H2D-allocate WidthBuffers while an outer
    // layer-group capture is already recording on this device.
    if rocm.is_capturing() {
        return eager_fallback(cache);
    }

    let conv_dim = state.conv_dim;
    let val_dim = state.val_dim;
    let tag = state.tag;
    let wb = state.ensure_width(qkv.device(), ordinal, seq_len)?.clone();

    // D2D stage inputs into fixed-address per-width graph buffers.
    let dev = grim_nn::modules::pick_device_for_tensor(qkv);
    dev.copy_slice_range(
        wb.qkv_in.storage().as_ref(),
        0,
        qkv.storage().as_ref(),
        0,
        qkv.shape().elem_count(),
    )?;
    dev.copy_slice_range(
        wb.alpha_in.storage().as_ref(),
        0,
        alpha.storage().as_ref(),
        0,
        alpha.shape().elem_count(),
    )?;
    dev.copy_slice_range(
        wb.beta_in.storage().as_ref(),
        0,
        beta.storage().as_ref(),
        0,
        beta.shape().elem_count(),
    )?;
    dev.copy_slice_range(
        wb.gate_in.storage().as_ref(),
        0,
        gate.storage().as_ref(),
        0,
        gate.shape().elem_count(),
    )?;

    // Mode- and width-aware tuple key (Basalt `(layer_type, n_tokens)` pattern,
    // audit R7): the old `format!` string is now built once per tuple by
    // `legacy_key` and only at the string-keyed capture boundary.
    let key = FlashGdnGraphKey::current(tag, ordinal, layer_idx, seq_len);
    let captured = state.captured_layers.contains(&key);
    let legacy_key = state.legacy_key(key);
    if captured && rocm.has_captured_graph(legacy_key) {
        match rocm.replay_graph_force(legacy_key) {
            Ok(true) => return Ok(wb.out_buf.clone()),
            Ok(false) => {}
            Err(err) => {
                eprintln!("[flash-decode-graph] fallback: replay failed ({err})");
                return eager_fallback(cache);
            }
        }
    }

    // Capture the GDN decode/verify step into `key`.
    let cap_res: Result<()> = (|| {
        rocm.begin_graph_capture_force(legacy_key)?;
        let qkv_r = as_rocm(&wb.qkv_in, "qkv_in")?;
        let alpha_r = as_rocm(&wb.alpha_in, "alpha_in")?;
        let beta_r = as_rocm(&wb.beta_in, "beta_in")?;
        let conv_w_r = as_rocm(conv_w, "conv_w")?;
        let conv_state_r = as_rocm(&cache.conv_state, "conv_state")?;
        let conv_out_r = as_rocm(&cache.conv_out_buf, "conv_out_buf")?;
        let dt_r = as_rocm(dt_bias, "dt_bias")?;
        let a_r = as_rocm(ssm_a, "ssm_a")?;
        let ssm_state_r = as_rocm(&cache.ssm_state, "ssm_state")?;
        let acc_r = as_rocm(&cache.acc_buf, "acc_buf")?;
        let out_r = as_rocm(&wb.out_buf, "out_buf")?;

        if seq_len == 1 {
            rocm.short_conv1d_causal_step_into(qkv_r, conv_w_r, None, conv_state_r, conv_out_r)?;
            rocm.launch_kda_delta_rule_raw_into(
                conv_out_r,
                alpha_r,
                beta_r,
                dt_r,
                a_r,
                ssm_state_r,
                acc_r,
                n_v_heads,
                n_k_heads,
                head_dim,
                eps * head_dim as f32,
            )?;
            rocm.rms_norm_into(
                cache.acc_buf.storage().as_ref(),
                ssm_norm_w.storage().as_ref(),
                eps,
                out_r,
                &Shape::new(vec![n_v_heads, head_dim]),
            )?;
        } else {
            let row_qkv_r = as_rocm(&wb.row_qkv, "row_qkv")?;
            let row_alpha_r = as_rocm(&wb.row_alpha, "row_alpha")?;
            let row_beta_r = as_rocm(&wb.row_beta, "row_beta")?;
            let acc_seq_r = as_rocm(&wb.acc_seq_buf, "acc_seq_buf")?;
            let qkv_row_bytes = conv_dim * std::mem::size_of::<f32>();
            let ab_row_bytes = n_v_heads * std::mem::size_of::<f32>();
            let acc_row_bytes = val_dim * std::mem::size_of::<f32>();
            for t in 0..seq_len {
                rocm.launch_memcpy_d2d_offset(row_qkv_r, 0, qkv_r, t * qkv_row_bytes, qkv_row_bytes)?;
                rocm.launch_memcpy_d2d_offset(row_alpha_r, 0, alpha_r, t * ab_row_bytes, ab_row_bytes)?;
                rocm.launch_memcpy_d2d_offset(row_beta_r, 0, beta_r, t * ab_row_bytes, ab_row_bytes)?;
                rocm.short_conv1d_causal_step_into(row_qkv_r, conv_w_r, None, conv_state_r, conv_out_r)?;
                rocm.launch_kda_delta_rule_raw_into(
                    conv_out_r,
                    row_alpha_r,
                    row_beta_r,
                    dt_r,
                    a_r,
                    ssm_state_r,
                    acc_r,
                    n_v_heads,
                    n_k_heads,
                    head_dim,
                    eps * head_dim as f32,
                )?;
                rocm.launch_memcpy_d2d(acc_seq_r, acc_r, t * acc_row_bytes, acc_row_bytes)?;
            }
            rocm.rms_norm_into(
                wb.acc_seq_buf.storage().as_ref(),
                ssm_norm_w.storage().as_ref(),
                eps,
                out_r,
                &Shape::new(vec![seq_len * n_v_heads, head_dim]),
            )?;
        }
        rocm.sigmoid_mul_into(wb.gate_in.storage().as_ref(), out_r)?;
        rocm.end_graph_capture_force(legacy_key)?;
        Ok(())
    })();

    match cap_res {
        Ok(()) => {
            let replay = rocm.replay_graph_force(legacy_key);
            state.captured_layers.insert(key);
            replay?;
            Ok(wb.out_buf.clone())
        }
        Err(err) => {
            let _ = rocm.end_graph_capture_force(legacy_key);
            eprintln!("[flash-decode-graph] fallback: capture failed ({err})");
            eager_fallback(cache)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_backend_rocm::device::routing::moe_arm::MoeArmMode;

    /// Independent decoder for the OLD key format
    /// `flash_gdn_{tag:x}_d{ordinal}_l{layer}_m{seq_len}{arm}`.
    fn parse_legacy_key(s: &str) -> Option<FlashGdnGraphKey> {
        let rest = s.strip_prefix("flash_gdn_")?;
        let (tag, rest) = rest.split_once("_d")?;
        let (ordinal, rest) = rest.split_once("_l")?;
        let (layer, rest) = rest.split_once("_m")?;
        let (seq_len, arm) = rest.split_at(rest.find('_')?);
        Some(FlashGdnGraphKey::new(
            u64::from_str_radix(tag, 16).ok()?,
            ordinal.parse().ok()?,
            layer.parse().ok()?,
            seq_len.parse().ok()?,
            match arm {
                "_dec" => MoeArmMode::Decode.key_tag(),
                "_ver" => MoeArmMode::Verify.key_tag(),
                "_prf" => MoeArmMode::Prefill.key_tag(),
                _ => return None,
            },
        ))
    }

    /// T5a.2b: the tuple key and the old `format!` string key are one-to-one
    /// for every (tag, ordinal, layer, seq_len, MoE arm suffix).
    #[test]
    fn tuple_key_and_legacy_string_are_one_to_one() {
        let tags = [0u64, 1, 0xdead_beef];
        let ordinals = [0usize, 1, 2];
        let layers = [0usize, 5, 39];
        let seq_lens = [1usize, 2, 8];
        let arms = [
            MoeArmMode::Decode.key_tag(),
            MoeArmMode::Verify.key_tag(),
            MoeArmMode::Prefill.key_tag(),
        ];
        let mut seen = std::collections::HashMap::new();
        for &tag in &tags {
            for &ordinal in &ordinals {
                for &layer in &layers {
                    for &seq_len in &seq_lens {
                        for &moe_arm in &arms {
                            let key = FlashGdnGraphKey::new(tag, ordinal, layer, seq_len, moe_arm);
                            let legacy = key.legacy_string();
                            // The string is exactly the old key, component for component.
                            assert_eq!(
                                legacy,
                                format!("flash_gdn_{tag:x}_d{ordinal}_l{layer}_m{seq_len}{moe_arm}")
                            );
                            // One-to-one: no two tuples share a string...
                            if let Some(prev) = seen.insert(legacy.clone(), key) {
                                panic!("{prev:?} and {key:?} both map to {legacy}");
                            }
                            // ...and the old string decodes back to the same tuple.
                            assert_eq!(parse_legacy_key(&legacy), Some(key));
                        }
                    }
                }
            }
        }
        let expected = tags.len() * ordinals.len() * layers.len() * seq_lens.len() * arms.len();
        assert_eq!(seen.len(), expected, "every tuple got its own string");
    }
}
