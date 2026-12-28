//! ROCm HIP decode graph capture & replay for Qwen3.8-Flash-Next (Q8).
//!
//! Uses string graph keys and `RocmDevice::{begin,end,replay}_graph_capture_force`
//! (mirroring `decode_graph.rs:6237-6267`) without touching `DecodeGraphKey`.
//! PLE lookup, QSA host indexer, and host-staged MoE stay outside captured regions.
//!
//! Fixed-shape MTP verify graphs (M=2, M=3) are handled by [`VerifyGraphState`]:
//! one capture per `(ordinal, layer, captured_m)` key with preallocated scratch
//! and tap/rollback buffers (Inkling `2837b3dcc` tap-buffer rule) and per-row
//! device checkpoints recorded inside the capture.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_tensor::{CoreTensorOps, DType, Device, QuantProvenance, Shape, Tensor};

use crate::qwen4_mtp::{DraftSlotMark, Qwen38GdnRollbackBuf};
use crate::qwen4exp_gdn_device::{gdn_decode_step_on_device, gdn_sequence_on_device, Qwen38GdnDeviceCache};

static GRAPH_TAG_GEN: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Scoped fixed-shape verify graph shared by all layers of one verify window.
    /// `Arc<Mutex<..>>` keeps the scope guard Send-free and the state shareable
    /// with `MtpProviderAdapter`'s type-erased graph slot without raw pointers.
    static ACTIVE_VERIFY_GRAPH: RefCell<Option<Arc<Mutex<VerifyGraphState>>>> =
        const { RefCell::new(None) };
}

/// Runs `f` with `state` installed as the active fixed-shape verify graph.
/// All per-layer GDN captures inside `f` route through [`VerifyGraphState`].
pub fn with_active_verify_graph<T>(
    state: Arc<Mutex<VerifyGraphState>>,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    struct Reset(Option<Arc<Mutex<VerifyGraphState>>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_VERIFY_GRAPH.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let prev = ACTIVE_VERIFY_GRAPH.with(|slot| slot.replace(Some(state)));
    let _reset = Reset(prev);
    f()
}

/// The active fixed-shape verify graph for this thread, if any.
pub fn active_verify_graph() -> Option<Arc<Mutex<VerifyGraphState>>> {
    ACTIVE_VERIFY_GRAPH.with(|slot| slot.borrow().clone())
}

/// Returns `true` when the inner GDN fast-decode graph arm is on
/// (`GRIM_FLASH_DECODE_GRAPH=1|true`, default off), or when a fixed-shape
/// verify window has installed its active [`VerifyGraphState`]. The switch is
/// parsed by `GraphEnv`, the one place the legacy graph switches are read (see
/// `grim_core::graph_policy`).
#[inline]
pub fn flash_decode_graph_enabled() -> bool {
    grim_core::graph_policy::GraphEnv::from_env().flash || active_verify_graph().is_some()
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
    /// Window width: 1 for decode, 2..=3 for a fixed-shape MTP verify window.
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

    /// Key for one fixed-shape MTP verify capture (`M=2` or `M=3`).
    /// Any other width is a hard error - shorter real windows pad to `captured_m`.
    pub fn verify(
        tag: u64,
        ordinal: usize,
        layer: usize,
        captured_m: usize,
    ) -> Result<Self> {
        if !(2..=3).contains(&captured_m) {
            return Err(Error::Config(format!(
                "FlashGdnGraphKey::verify: captured_m={captured_m} outside 2..=3"
            )));
        }
        Ok(Self::current(tag, ordinal, layer, captured_m))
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

/// Fixed-address scratch, tap buffers and per-row device rollback checkpoints
/// for one `(ordinal, layer, captured_m)` verify graph. All buffers are
/// allocated BEFORE `begin_graph_capture_force` (Inkling `2837b3dcc`).
#[derive(Debug, Clone)]
pub struct VerifyWidthBuffers {
    pub io: WidthBuffers,
    /// Preallocated zero row used to pad shorter real windows to `captured_m`.
    pub zero_pad: Tensor,
    /// Captured per-row `conv_state`/`ssm_state` tap buffers plus QSA tail /
    /// draft-slot metadata for rollback on reject.
    pub rollback: Qwen38GdnRollbackBuf,
}

/// Capture registry for fixed-shape M=2/M=3 MTP verify graphs, keyed by
/// `(ordinal, layer, captured_m)` (with the MoE arm and arena tag carried by
/// [`FlashGdnGraphKey`]).
#[derive(Debug, Clone, Default)]
pub struct VerifyGraphState {
    tag: u64,
    /// Fixed captured M of the active verify window (2 or 3). Every layer's
    /// GDN step inside this scope - including the MTP draft layer - is keyed at
    /// `(ordinal, layer, captured_m)`, never at the draft step's `seq_len`.
    captured_m: usize,
    /// Host-staged `(QSA tail ring, DraftSlotMark)` per verify row, built
    /// BEFORE any capture bracket and committed to the rollback buffers after
    /// the device checkpoints are recorded.
    row_metadata: Vec<(Vec<f32>, DraftSlotMark)>,
    width_bufs: HashMap<(usize, usize, usize), VerifyWidthBuffers>,
    captured: HashSet<FlashGdnGraphKey>,
    legacy_keys: HashMap<FlashGdnGraphKey, String>,
}

impl VerifyGraphState {
    pub fn new(captured_m: usize) -> Self {
        Self {
            tag: GRAPH_TAG_GEN.fetch_add(1, Ordering::Relaxed),
            captured_m,
            row_metadata: Vec::new(),
            width_bufs: HashMap::new(),
            captured: HashSet::new(),
            legacy_keys: HashMap::new(),
        }
    }

    pub fn tag(&self) -> u64 {
        self.tag
    }

    pub fn captured_m(&self) -> usize {
        self.captured_m
    }

    /// Host-side staging of the per-row QSA tail ring and `DraftSlotMark`
    /// snapshots for one verify window. Must be called BEFORE `begin_graph_capture_force`.
    pub fn stage_window_metadata(
        &mut self,
        captured_m: usize,
        pre_qsa_tail: &[f32],
        pre_mark: &DraftSlotMark,
    ) -> Result<()> {
        if !(2..=3).contains(&captured_m) || self.captured_m != captured_m {
            return Err(Error::Config(format!(
                "VerifyGraphState::stage_window_metadata: captured_m={captured_m} does not match active M={}",
                self.captured_m
            )));
        }
        let mut staged = Vec::with_capacity(captured_m);
        for row in 0..captured_m {
            // Verify row `row` = base row + `row` accepted draft rows.
            // `pre_mark.steps[row - 1]` is the exact draft-slot state after
            // `row` committed drafted tokens (see `predict_mtp_tokens_after_forward`).
            let step = if row == 0 {
                None
            } else {
                pre_mark.steps.get(row - 1)
            };
            let mut mark = pre_mark.clone();
            // `DraftSlotMark.pos` is the last committed token position (the
            // base row's position at `pre_mark.pos` plus `row` accepted draft
            // rows), NOT `1 + row`: eager `predict_mtp_tokens_after_forward`
            // compares `mark.pos` against `session.current_pos() - 1` to fire
            // post-reject truncation on host-QSA fallback.
            mark.pos = pre_mark.pos.saturating_add(row as u32);
            if let Some(sm) = step {
                mark.qsa_len = sm.qsa_len;
                mark.k_len = sm.k_len;
                mark.v_len = sm.v_len;
                mark.dev_len = sm.dev_len;
                mark.pool_appended = sm.pool_appended;
                if let Some(cache) = sm.cache.as_ref() {
                    mark.cache = Some(cache.clone());
                }
            } else if row == 0 {
                // Base row: zero accepted drafts. On the default device-QSA
                // pool path the host mirror does not advance and the draft
                // slot's device KV arena does not advance either (only the
                // trunk layers commit the base row).
                mark.dev_len = pre_mark.dev_len;
                mark.pool_appended = pre_mark.pool_appended;
            } else {
                // Bonus/padding row with no draft-step mark: `row` accepted
                // draft rows (the draft slot runs `captured_m - 1` rows, not
                // `captured_m`).
                mark.qsa_len = pre_mark.qsa_len.saturating_add(row);
                mark.k_len = pre_mark.k_len.saturating_add(row);
                mark.v_len = pre_mark.v_len.saturating_add(row);
                mark.dev_len = pre_mark.dev_len.map(|v| v.saturating_add(row));
                mark.pool_appended = pre_mark.pool_appended.map(|v| v.saturating_add(row));
            }
            mark.steps = pre_mark.steps[..pre_mark.steps.len().min(row)].to_vec();
            staged.push((pre_qsa_tail.to_vec(), mark));
        }
        self.row_metadata = staged;
        Ok(())
    }

    /// Staged host metadata for row `row` (outside capture only).
    pub fn staged_metadata(&self, row: usize) -> Option<(&[f32], &DraftSlotMark)> {
        self.row_metadata
            .get(row)
            .map(|(tail, mark)| (tail.as_slice(), mark))
    }

    /// Key for ANY GDN step inside this active verify window, including a
    /// single-row MTP draft step: the key is keyed by `captured_m`, not by the
    /// step's `seq_len`. Short windows pad to `captured_m` inside the graph.
    pub fn verify_key_for_step(
        &self,
        ordinal: usize,
        layer: usize,
        seq_len: usize,
    ) -> Result<FlashGdnGraphKey> {
        if !(2..=3).contains(&self.captured_m)
            || seq_len == 0
            || seq_len > self.captured_m
        {
            return Err(Error::Config(format!(
                "verify graph key: step seq_len={seq_len} outside 1..={} (fixed shapes are 2 and 3)",
                self.captured_m
            )));
        }
        FlashGdnGraphKey::verify(self.tag, ordinal, layer, self.captured_m)
    }

    /// Fail-closed checkpoint validation before a verify window commits or
    /// exposes its rollback state. `layers` is `(ordinal, layer_idx)` for every
    /// layer with a live device GDN cache, draft slot included.
    pub fn validate_window_checkpoints(
        &self,
        captured_m: usize,
        layers: &[(usize, usize)],
    ) -> Result<()> {
        if self.captured_m != captured_m {
            return Err(Error::Config(format!(
                "verify graph checkpoints: active M={} != window M={captured_m}",
                self.captured_m
            )));
        }
        for &(layer_ord, li) in layers {
            let vwb = self.width_buf(layer_ord, li, captured_m).ok_or_else(|| {
                Error::Session(format!(
                    "verify graph checkpoints: missing layer {li} (ordinal {layer_ord}, M={captured_m})"
                ))
            })?;
            if vwb.rollback.rows_saved < captured_m {
                return Err(Error::Session(format!(
                    "verify graph checkpoints: layer {li} saved {} of {captured_m} rows",
                    vwb.rollback.rows_saved
                )));
            }
        }
        Ok(())
    }

    pub fn ensure_width(
        &mut self,
        device: &Device,
        ordinal: usize,
        layer: usize,
        captured_m: usize,
        conv_dim: usize,
        n_v_heads: usize,
        head_dim: usize,
        conv_state_shape: &[usize],
        ssm_state_shape: &[usize],
    ) -> Result<&mut VerifyWidthBuffers> {
        if !(2..=3).contains(&captured_m) {
            return Err(Error::Config(format!(
                "VerifyGraphState: captured_m={captured_m} outside 2..=3"
            )));
        }
        let key = (ordinal, layer, captured_m);
        if !self.width_bufs.contains_key(&key) {
            let val_dim = n_v_heads * head_dim;
            let zero_dim = conv_dim.max(val_dim).max(n_v_heads);
            let zero_pad = Tensor::new(
                Arc::from(grim_backend_rocm::RocmDevice::shared(ordinal)
                    .zeros(&Shape::new(vec![zero_dim]), DType::F32)?),
                Shape::new(vec![zero_dim]),
                DType::F32,
                QuantProvenance::default(),
                device.clone(),
            );
            let rollback = Qwen38GdnRollbackBuf::new(
                device,
                captured_m,
                conv_state_shape,
                ssm_state_shape,
            )?;
            let vwb = VerifyWidthBuffers {
                io: WidthBuffers::new(device, captured_m, conv_dim, n_v_heads, val_dim)?,
                zero_pad,
                rollback,
            };
            self.width_bufs.insert(key, vwb);
        }
        Ok(self.width_bufs.get_mut(&key).expect("inserted above"))
    }

    pub fn width_buf(
        &self,
        ordinal: usize,
        layer: usize,
        captured_m: usize,
    ) -> Option<&VerifyWidthBuffers> {
        self.width_bufs.get(&(ordinal, layer, captured_m))
    }

    pub fn is_captured(&self, key: FlashGdnGraphKey) -> bool {
        self.captured.contains(&key)
    }

    fn legacy_key(&mut self, key: FlashGdnGraphKey) -> &str {
        self.legacy_keys
            .entry(key)
            .or_insert_with(|| key.legacy_string())
            .as_str()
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

/// Captures (on first call) or replays (on subsequent calls) one fixed-shape
/// M=2/M=3 verify GDN step with per-row device rollback checkpoints recorded
/// INSIDE the capture (D2D copies only; zero allocations, H2D or readbacks in
/// the captured region). Real windows shorter than `captured_m` are padded with
/// neutral zero rows in the preallocated input buffers and the result is sliced
/// back to `actual_m`; the live GDN state is rewound to the last real row's
/// checkpoint so the padding rows never poison the recurrent state.
///
/// Fail-closed: any missing device, nested capture, capture error or replay
/// error returns `Err` instead of silently falling back to eager.
#[allow(clippy::too_many_arguments)]
pub fn capture_or_replay_verify_gdn_step(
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
    actual_m: usize,
    captured_m: usize,
    cache: &mut Qwen38GdnDeviceCache,
    state: &mut VerifyGraphState,
) -> Result<Tensor> {
    if !(2..=3).contains(&captured_m) || actual_m == 0 || actual_m > captured_m {
        return Err(Error::Config(format!(
            "verify_gdn_step: invalid window actual_m={actual_m} captured_m={captured_m} (want 1 <= actual_m <= captured_m in 2..=3)"
        )));
    }
    if state.captured_m() != captured_m {
        return Err(Error::Config(format!(
            "verify_gdn_step: active verify graph is fixed at M={} (asked for M={captured_m})",
            state.captured_m()
        )));
    }
    let expected_rows = qkv.shape().dims().first().copied().unwrap_or(0);
    if expected_rows != actual_m {
        return Err(Error::Shape(format!(
            "verify_gdn_step: qkv has {expected_rows} rows, expected {actual_m}"
        )));
    }
    let ordinal = qkv.device().ordinal().ok_or_else(|| {
        Error::Backend("verify_gdn_step: non-GPU tensor cannot be captured".into())
    })?;
    let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        Error::Backend(format!("verify_gdn_step: no live ROCm device {ordinal}"))
    })?;
    if rocm.is_capturing() {
        return Err(Error::Backend(
            "verify_gdn_step: nested HIP graph capture is forbidden (fail-closed)".into(),
        ));
    }
    let key = state.verify_key_for_step(ordinal, layer_idx, actual_m)?;
    let legacy_key = state.legacy_key(key).to_string();
    let graph_captured = state.is_captured(key) && rocm.has_captured_graph(&legacy_key);
    // Stage per-row QSA tail rings and DraftSlotMark snapshots on the host
    // BEFORE the capture bracket; no host copies/clones inside capture.
    let staged_meta: Vec<(Vec<f32>, DraftSlotMark)> = (0..captured_m)
        .map(|row| {
            let (tail, mark) = state.staged_metadata(row).ok_or_else(|| {
                Error::Session(format!(
                    "verify_gdn_step: missing staged row metadata for row {row}"
                ))
            })?;
            Ok((tail.to_vec(), mark.clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    let conv_dim = state_width_conv_dim(&cache.conv_state, actual_m, qkv.shape().elem_count());
    let val_dim = n_v_heads * head_dim;
    let vwb = state.ensure_width(
        qkv.device(),
        ordinal,
        layer_idx,
        captured_m,
        conv_dim,
        n_v_heads,
        head_dim,
        cache.conv_state.shape().dims(),
        cache.ssm_state.shape().dims(),
    )?;
    let (io, zero_pad, rollback) = (&vwb.io, &vwb.zero_pad, &mut vwb.rollback);

    // Stage real rows and zero-pad the tail BEFORE the capture boundary.
    let qkv_row_bytes = conv_dim * std::mem::size_of::<f32>();
    let ab_row_bytes = n_v_heads * std::mem::size_of::<f32>();
    let acc_row_bytes = val_dim * std::mem::size_of::<f32>();
    let zero_r = as_rocm(zero_pad, "zero_pad")?;
    let qkv_in_r = as_rocm(&io.qkv_in, "qkv_in")?;
    let alpha_in_r = as_rocm(&io.alpha_in, "alpha_in")?;
    let beta_in_r = as_rocm(&io.beta_in, "beta_in")?;
    let gate_in_r = as_rocm(&io.gate_in, "gate_in")?;
    let src_qkv_r = as_rocm(qkv, "qkv")?;
    let src_alpha_r = as_rocm(alpha, "alpha")?;
    let src_beta_r = as_rocm(beta, "beta")?;
    let src_gate_r = as_rocm(gate, "gate")?;
    rocm.launch_memcpy_d2d(qkv_in_r, src_qkv_r, 0, actual_m * qkv_row_bytes)?;
    rocm.launch_memcpy_d2d(alpha_in_r, src_alpha_r, 0, actual_m * ab_row_bytes)?;
    rocm.launch_memcpy_d2d(beta_in_r, src_beta_r, 0, actual_m * ab_row_bytes)?;
    rocm.launch_memcpy_d2d(gate_in_r, src_gate_r, 0, actual_m * acc_row_bytes)?;
    for t in actual_m..captured_m {
        rocm.launch_memcpy_d2d_offset(qkv_in_r, t * qkv_row_bytes, zero_r, 0, qkv_row_bytes)?;
        rocm.launch_memcpy_d2d_offset(alpha_in_r, t * ab_row_bytes, zero_r, 0, ab_row_bytes)?;
        rocm.launch_memcpy_d2d_offset(beta_in_r, t * ab_row_bytes, zero_r, 0, ab_row_bytes)?;
        rocm.launch_memcpy_d2d_offset(gate_in_r, t * acc_row_bytes, zero_r, 0, acc_row_bytes)?;
    }

    let mut newly_captured = false;
    if graph_captured {
        if !rocm.replay_graph_force(&legacy_key)? {
            return Err(Error::Backend(format!(
                "verify_gdn_step: replay missed graph {legacy_key}"
            )));
        }
    } else {
        let cap_res: Result<()> = (|| {
            rocm.begin_graph_capture_force(&legacy_key)?;
            let conv_w_r = as_rocm(conv_w, "conv_w")?;
            let conv_state_r = as_rocm(&cache.conv_state, "conv_state")?;
            let conv_out_r = as_rocm(&cache.conv_out_buf, "conv_out_buf")?;
            let dt_r = as_rocm(dt_bias, "dt_bias")?;
            let a_r = as_rocm(ssm_a, "ssm_a")?;
            let ssm_state_r = as_rocm(&cache.ssm_state, "ssm_state")?;
            let acc_r = as_rocm(&cache.acc_buf, "acc_buf")?;
            let out_r = as_rocm(&io.out_buf, "out_buf")?;
            let acc_seq_r = as_rocm(&io.acc_seq_buf, "acc_seq_buf")?;
            let row_qkv_r = as_rocm(&io.row_qkv, "row_qkv")?;
            let row_alpha_r = as_rocm(&io.row_alpha, "row_alpha")?;
            let row_beta_r = as_rocm(&io.row_beta, "row_beta")?;
            for t in 0..captured_m {
                rocm.launch_memcpy_d2d_offset(
                    row_qkv_r,
                    0,
                    qkv_in_r,
                    t * qkv_row_bytes,
                    qkv_row_bytes,
                )?;
                rocm.launch_memcpy_d2d_offset(
                    row_alpha_r,
                    0,
                    alpha_in_r,
                    t * ab_row_bytes,
                    ab_row_bytes,
                )?;
                rocm.launch_memcpy_d2d_offset(
                    row_beta_r,
                    0,
                    beta_in_r,
                    t * ab_row_bytes,
                    ab_row_bytes,
                )?;
                rocm.short_conv1d_causal_step_into(
                    row_qkv_r,
                    conv_w_r,
                    None,
                    conv_state_r,
                    conv_out_r,
                )?;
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
                // Per-row captured rollback checkpoint: strictly stream-ordered
                // D2D copies inside capture (no host metadata work here).
                rollback.save_device_into(&rocm, &cache.conv_state, &cache.ssm_state, t)?;
            }
            rocm.rms_norm_into(
                io.acc_seq_buf.storage().as_ref(),
                ssm_norm_w.storage().as_ref(),
                eps,
                out_r,
                &Shape::new(vec![captured_m * n_v_heads, head_dim]),
            )?;
            rocm.sigmoid_mul_into(io.gate_in.storage().as_ref(), out_r)?;
            rocm.end_graph_capture_force(&legacy_key)?;
            Ok(())
        })();
        if let Err(err) = cap_res {
            let _ = rocm.end_graph_capture_force(&legacy_key);
            return Err(Error::Backend(format!(
                "verify_gdn_step: capture failed for {legacy_key}: {err}"
            )));
        }
        newly_captured = true;
        if !rocm.replay_graph_force(&legacy_key)? {
            return Err(Error::Backend(format!(
                "verify_gdn_step: post-capture replay missed {legacy_key}"
            )));
        }
    }
    // Checkpoints are now recorded (captured+replayed or replayed). Commit the
    // host-staged QSA tail rings and DraftSlotMarks OUTSIDE capture; this is the
    // only place `rows_saved` advances.
    rollback.commit_window_metadata(staged_meta)?;

    // When the real window was shorter than the captured shape, the padding rows
    // advanced the live recurrent state: rewind to the last real row's checkpoint.
    if actual_m < captured_m {
        rollback.restore_row(&rocm, &cache.conv_state, &cache.ssm_state, actual_m - 1)?;
    }
    // Zero-copy slice of the fixed-address output buffer back to `actual_m` rows.
    let out = Tensor::new(
        io.out_buf.storage().clone(),
        Shape::new(vec![actual_m, val_dim]),
        io.out_buf.dtype(),
        io.out_buf.provenance().clone(),
        io.out_buf.device().clone(),
    );
    if newly_captured {
        state.captured.insert(key);
    }
    Ok(out)
}

fn state_width_conv_dim(conv_state: &Tensor, actual_m: usize, qkv_elems: usize) -> usize {
    let from_qkv = qkv_elems / actual_m.max(1);
    if from_qkv > 0 {
        from_qkv
    } else {
        conv_state.shape().dims().first().copied().unwrap_or(1)
    }
}

/// Captures (on first call) or replays (on subsequent calls) a HIP graph for one
/// Flash-Next GDN decode/verify step (`seq_len >= 1`) using fixed per-width device I/O buffers.
/// While an active [`VerifyGraphState`] scope is installed, the fixed-shape verify
/// graph takes precedence over every outer/decode-graph arm and fails closed (no
/// eager fallback). Otherwise falls back loudly via
/// `[flash-decode-graph] fallback: <reason>` to eager `gdn_decode_step_on_device` /
/// `gdn_sequence_on_device` on any error.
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
    // Active verify graph takes precedence over EVERY outer/decode-graph arm,
    // including `rocm.is_capturing()` (outer block graph) and non-GPU devices.
    // No silent eager fallback: any failure here is returned to the caller.
    if let Some(verify_arc) = active_verify_graph() {
        let mut verify = verify_arc.lock().unwrap_or_else(|e| e.into_inner());
        let captured_m = verify.captured_m();
        // Key construction is driven by `captured_m` for every layer, including
        // the MTP draft layer at a seq_len=1 draft step.
        verify.verify_key_for_step(qkv.device().ordinal().unwrap_or(0), layer_idx, seq_len)?;
        return capture_or_replay_verify_gdn_step(
            layer_idx, qkv, conv_w, alpha, beta, dt_bias, ssm_a, ssm_norm_w, gate, eps,
            n_v_heads, n_k_heads, head_dim, seq_len, captured_m, cache, &mut verify,
        );
    }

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
        let seq_lens = [1usize, 2, 3, 8];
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

    /// Fixed-shape verify keys cover only M=2 and M=3; shorter windows pad to
    /// `captured_m`, and every `(ordinal, layer, captured_m)` gets its own key.
    #[test]
    fn verify_graph_key_is_fixed_shape_m2_or_m3() {
        let tag = 0x1234u64;
        let mut keys = std::collections::HashSet::new();
        for ordinal in [0usize, 1] {
            for layer in [0usize, 40] {
                for captured_m in [2usize, 3] {
                    let key = FlashGdnGraphKey::verify(tag, ordinal, layer, captured_m)
                        .expect("M=2 and M=3 are fixed-shape");
                    assert_eq!(key.seq_len, captured_m);
                    assert_eq!(key.ordinal, ordinal);
                    assert_eq!(key.layer, layer);
                    assert!(keys.insert(key.legacy_string()));
                }
            }
        }
        assert_eq!(keys.len(), 8);
        for bad in [0usize, 1, 4, 8] {
            assert!(
                FlashGdnGraphKey::verify(tag, 0, 0, bad).is_err(),
                "captured_m={bad} must be rejected"
            );
        }
        let state = VerifyGraphState::new(2);
        assert!(!state.is_captured(
            FlashGdnGraphKey::verify(state.tag(), 0, 40, 2).expect("valid")
        ));
    }

    /// Non-GPU proof of fix #1: the MTP draft layer (`cfg.num_layers`) and every
    /// trunk layer are keyed at `(ordinal, layer, captured_m)` regardless of the
    /// step's `seq_len` (draft step = 1 row, padded verify window = 1..=captured_m).
    /// The rollback lookup uses this exact key.
    #[test]
    fn verify_graph_key_for_draft_layer_uses_captured_m_not_step_seq_len() {
        let ordinal = 0usize;
        for captured_m in [2usize, 3] {
            let state = VerifyGraphState::new(captured_m);
            for draft_layer in [40usize, 41] {
                for seq_len in 1..=captured_m {
                    let key = state
                        .verify_key_for_step(ordinal, draft_layer, seq_len)
                        .expect("draft step inside captured window");
                    assert_eq!(key.seq_len, captured_m, "key must be captured_m");
                    assert_eq!(key.layer, draft_layer);
                    assert_eq!(key.ordinal, ordinal);
                    assert_eq!(key.tag, state.tag());
                    assert_eq!(
                        key.legacy_string(),
                        format!(
                            "flash_gdn_{:x}_d{ordinal}_l{draft_layer}_m{captured_m}{}",
                            state.tag(),
                            key.moe_arm
                        )
                    );
                    assert!(!state.is_captured(key));
                }
                assert!(
                    state.verify_key_for_step(ordinal, draft_layer, captured_m + 1).is_err(),
                    "step wider than captured_m must fail closed"
                );
            }
        }
        assert!(VerifyGraphState::new(0).verify_key_for_step(0, 40, 1).is_err());
    }

    /// Non-GPU proof of fix #3: per-row QSA tail rings and DraftSlotMark
    /// checkpoints are staged on the host before capture, and missing layer
    /// checkpoints are detected before rollback/validation.
    #[test]
    fn verify_graph_stages_per_row_metadata_and_validates_checkpoints() {
        let captured_m = 3usize;
        let mut state = VerifyGraphState::new(captured_m);
        let pre_mark = DraftSlotMark {
            pos: 10,
            qsa_len: 5,
            k_len: 7,
            v_len: 7,
            dev_len: Some(7),
            pool_appended: Some(7),
            cache: None,
            steps: vec![
                crate::qwen4_mtp::DraftStepMark {
                    qsa_len: 5,
                    k_len: 8,
                    v_len: 8,
                    dev_len: Some(8),
                    pool_appended: Some(8),
                    cache: None,
                },
                crate::qwen4_mtp::DraftStepMark {
                    qsa_len: 5,
                    k_len: 9,
                    v_len: 9,
                    dev_len: Some(9),
                    pool_appended: Some(9),
                    cache: None,
                },
            ],
        };
        state
            .stage_window_metadata(captured_m, &[1.0, 2.0], &pre_mark)
            .expect("stage outside capture");
        for row in 0..captured_m {
            let (tail, mark) = state.staged_metadata(row).expect("staged row");
            assert_eq!(tail, &[1.0, 2.0]);
            // Eager `DraftSlotMark.pos` is the last committed token position:
            // after `row` accepted drafts, `session.current_pos() - 1` is also
            // `pre_mark.pos + row`, so host-QSA post-reject truncation fires.
            assert_eq!(mark.pos, 10 + row as u32);
            let pos_after_reject = pre_mark.pos.saturating_add(row as u32);
            assert_eq!(mark.pos, pos_after_reject, "row {row}: truncation must fire");
        }
        assert_eq!(
            state.staged_metadata(0).expect("row 0").1.dev_len,
            Some(7),
            "base row commits zero draft rows to the draft slot"
        );
        assert_eq!(state.staged_metadata(1).expect("row 1").1.dev_len, Some(8));
        assert_eq!(state.staged_metadata(1).expect("row 1").1.k_len, 8);
        assert_eq!(state.staged_metadata(2).expect("row 2").1.k_len, 9);
        assert!(state.staged_metadata(captured_m).is_none());
        assert!(
            state
                .stage_window_metadata(2, &[], &pre_mark)
                .is_err(),
            "wrong captured_m must fail closed"
        );
        assert!(
            state
                .validate_window_checkpoints(captured_m, &[(0, 0), (0, 40)])
                .is_err(),
            "missing width buffers must fail closed"
        );
    }
}
