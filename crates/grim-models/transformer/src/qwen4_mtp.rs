//! Qwen4 MTP (nextn) draft head.
//!
//! Reference: vLLM `qwen4_exp/amd/mtp.py` (the only local implementation; HF
//! ignores `mtp.*`). The draft is a one-layer Qwen4 backbone - full attention,
//! PLE forced off, hyper-connection count kept - with a fusion front-end:
//!
//! 1. `e  = fc_embedding(enorm(embed(ids)))`            `[T, H]`
//! 2. `hn = fc_hidden(hnorm(wide))` per HC stream       `[T, hc*H]`
//! 3. `x  = e.unsqueeze(-2) + hn` flattened             `[T, hc*H]`
//! 4. one QSA+MoE decoder layer on `x`
//! 5. `multi, sample = hc_head_mixer(x)` - `sample` `[T, H]` feeds the LM head,
//!    `multi` `[T, hc*H]` feeds the next draft step.
//!
//! GGUF mapping: `nextn.eh_proj` `[H, 2H]` is `concat(fc_embedding, fc_hidden)`
//! along the INPUT dimension; `nextn.hc_head_{norm,down,up}` is the final mixer
//! (no inject); `blk.<n>` holds the decoder layer itself.

use std::sync::{Arc, Mutex};

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_core::model::{AdapterHandle, CausalLm, Model, ModelConfig};
use grim_core::session::SessionT;
use grim_nn::{Linear, RmsNorm, TensorParallelConfig, WeightSource};
use grim_tensor::{CoreTensorOps, DType, Device, QuantProvenance, Shape, Tensor};

use crate::qwen4exp_flash_next::{
    GroupedRmsNorm, Qwen38FlashNextBlock, Qwen38FlashNextConfig, Qwen38HyperConnection,
};

/// Loaded Qwen4 MTP draft head.
pub struct Qwen4MtpHead {
    /// `nextn.enorm` - pre-fusion norm of the token embedding.
    pub enorm: RmsNorm,
    /// `nextn.hnorm` - pre-fusion RMSNorm over the whole flattened stream
    /// (vLLM `GemmRMSNorm(hidden_size * hc_count)`); the head mixer's norm is
    /// the grouped one.
    pub hnorm: GroupedRmsNorm,
    /// First half of `nextn.eh_proj` (input dim): embedding -> hidden.
    pub fc_embedding: Linear,
    /// Second half of `nextn.eh_proj`: each HC stream -> hidden.
    pub fc_hidden: Linear,
    /// `nextn.hc_head_{norm,down,up}` - final mixer to the sampling stream.
    pub mixer: Qwen38HyperConnection,
    /// The MTP decoder layer (`blk.<num_layers>`): full attention + MoE.
    pub layer: Qwen38FlashNextBlock,
    pub hc_count: usize,
    pub hidden_size: usize,
}

impl Qwen4MtpHead {
    /// Loads the MTP head from the block after the trunk.
    pub fn load(
        ws: &WeightSource<'_>,
        cfg: &Qwen38FlashNextConfig,
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let mtp_ws = ws.scoped("blk").scoped(&cfg.num_layers.to_string());
        let nextn = mtp_ws.scoped("nextn");

        let enorm = RmsNorm::load(&nextn.scoped("enorm"), h, cfg.rms_norm_eps)?;
        let hnorm = GroupedRmsNorm::load(&nextn.scoped("hnorm"), hc, h, cfg.rms_norm_eps)?;

        // eh_proj is quantized, and splitting the INPUT dimension cuts inside
        // a row, so it cannot stay packed: dequantize once (32 MB at H=2048)
        // and build the two H x H halves.
        let eh = nextn.get([h, 2 * h], "eh_proj.weight")?.to_vec_f32()?;
        let (mut w_e, mut w_h) = (Vec::with_capacity(h * h), Vec::with_capacity(h * h));
        for row in 0..h {
            w_e.extend_from_slice(&eh[row * 2 * h..row * 2 * h + h]);
            w_h.extend_from_slice(&eh[row * 2 * h + h..(row + 1) * 2 * h]);
        }
        let w_e_t = cpu_tensor(w_e, Shape::new(vec![h, h]));
        let w_h_t = cpu_tensor(w_h, Shape::new(vec![h, h]));
        let eh_q8 = matches!(
            std::env::var("GRIM_QWEN4_MTP_EH_Q8").as_deref(),
            Ok("1" | "true" | "on")
        );
        let (fc_embedding, fc_hidden) = if eh_q8 && h % 32 == 0 && !ws.device().is_cpu() {
            let build_q80_linear = |src: &Tensor, name: &str| -> Result<Linear> {
                use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, QuantProvenance, Storage};
                let vals = src.to_vec_f32()?;
                let q80_bytes = grim_quant::quant_q80(&vals)
                    .map_err(|e| Error::Config(format!("qwen4-mtp {name} Q8_0 quant: {e}")))?;
                let shape = Shape::new(vec![h, h]);
                let q80_dt = DType {
                    arith: ArithType::F32,
                    storage: Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80),
                };
                let ord = ws.device().ordinal().unwrap_or(0);
                let rocm = grim_backend_rocm::RocmDevice::shared(ord);
                let storage: std::sync::Arc<dyn BackendStorage> = rocm
                    .from_cpu_bytes(&q80_bytes, &shape, q80_dt.clone())
                    .map_err(|e| Error::Config(format!("qwen4-mtp {name} Q8_0 upload: {e}")))?
                    .into();
                let t = Tensor::new(
                    storage,
                    shape,
                    q80_dt,
                    QuantProvenance::default(),
                    ws.device().clone(),
                );
                let mut lin = Linear::from_tensor(t, None);
                lin.alias_transpose_to_weight();
                Ok(lin)
            };
            let fe = build_q80_linear(&w_e_t, "fc_embedding")?;
            let fh = build_q80_linear(&w_h_t, "fc_hidden")?;
            eprintln!("[qwen4-mtp] GRIM_QWEN4_MTP_EH_Q8=1: quantized eh_proj halves to Q8_0");
            (fe, fh)
        } else {
            let (w_e_dev, w_h_dev) = if ws.device().is_cpu() {
                (w_e_t, w_h_t)
            } else {
                (
                    grim_nn::modules::move_to_device(&w_e_t, &ws.device())?,
                    grim_nn::modules::move_to_device(&w_h_t, &ws.device())?,
                )
            };
            (Linear::from_tensor(w_e_dev, None), Linear::from_tensor(w_h_dev, None))
        };

        let mixer = Qwen38HyperConnection {
            hc_norm: GroupedRmsNorm::load(
                &nextn.scoped("hc_head_norm"),
                hc,
                h,
                cfg.rms_norm_eps,
            )?,
            input_mix_down: Linear::load_shape(
                &nextn.scoped("hc_head_down"),
                [hc_dim, cfg.hc_lowrank],
            )?,
            input_mix_up: Linear::load_shape(
                &nextn.scoped("hc_head_up"),
                [cfg.hc_lowrank, hc_dim],
            )?,
            block_inject: None,
        };

        let layer = Qwen38FlashNextBlock::load(&mtp_ws, cfg, cfg.num_layers, tp)?;

        Ok(Self {
            enorm,
            hnorm,
            fc_embedding,
            fc_hidden,
            mixer,
            layer,
            hc_count: hc,
            hidden_size: h,
        })
    }

    /// Fusion front-end: builds the draft decoder input `[T, hc*H]`.
    pub fn fuse(&self, token_embedding: &Tensor, wide_hidden: &Tensor) -> Result<Tensor> {
        let h = self.hidden_size;
        let hc = self.hc_count;
        let rows = token_embedding.shape().elem_count() / h;

        let e = self.fc_embedding.forward(&self.enorm.forward(token_embedding)?)?;
        // fc_hidden is shared across HC streams (H -> H per stream), so it runs
        // on the flattened [T*hc, H] view, not on the concatenated row.
        let hn = self.hnorm.forward(wide_hidden)?;
        let hn = crate::block::reshaped_view(&hn, &Shape::new(vec![rows * hc, h]))?;
        let hn = self.fc_hidden.forward(&hn)?;
        let hn = crate::block::reshaped_view(&hn, &Shape::new(vec![rows, hc * h]))?;

        if let Some(ord) = token_embedding.device().ordinal() {
            if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                let (storage, _handle) = rocm.qwen4_mtp_broadcast_add(
                    e.storage().as_ref(),
                    hn.storage().as_ref(),
                    rows,
                    hc,
                    h,
                )?;
                return Ok(Tensor::new(
                    std::sync::Arc::from(storage),
                    Shape::new(vec![rows, hc * h]),
                    grim_tensor::DType::F32,
                    e.provenance().clone(),
                    token_embedding.device().clone(),
                ));
            }
        }

        count_draft_host_copy(token_embedding.device().is_cpu());
        let e_v = e.to_vec_f32()?;
        let hn_v = hn.to_vec_f32()?;
        let mut out = vec![0.0f32; rows * hc * h];
        for t in 0..rows {
            for c in 0..hc {
                let dst = (t * hc + c) * h;
                let src = (t * hc + c) * h;
                for i in 0..h {
                    out[dst + i] = e_v[t * h + i] + hn_v[src + i];
                }
            }
        }
        let out_cpu = cpu_tensor(out, Shape::new(vec![rows, hc * h]));
        if token_embedding.device().is_cpu() {
            Ok(out_cpu)
        } else {
            Ok(grim_nn::modules::move_to_device(
                &out_cpu,
                token_embedding.device(),
            )?)
        }
    }

    /// Runs one draft step: fuse, decode through the MTP layer, then split the
    /// dual outputs with the `hc_head` mixer.
    ///
    /// Returns `(sample, multi)`: `sample` `[T, H]` goes to the LM head and
    /// `multi` `[T, hc*H]` (the pre-mixer stream) feeds the next draft step.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(
        &self,
        token_embedding: &Tensor,
        wide_hidden: &Tensor,
        positions: &[u32],
        cfg: &Qwen38FlashNextConfig,
        gdn_cache: &mut crate::qwen4exp_gdn::Qwen38GdnCache,
        qsa_keys: &mut Vec<f32>,
        kv_k: &mut Vec<f32>,
        kv_v: &mut Vec<f32>,
        dev_kv: Option<&mut Option<crate::qwen4exp_flash_next::Qwen38DevKvArena>>,
    ) -> Result<(Tensor, Tensor)> {
        self.draft_step_graph(
            token_embedding,
            wide_hidden,
            positions,
            cfg,
            gdn_cache,
            None,
            None,
            qsa_keys,
            kv_k,
            kv_v,
            dev_kv,
        )
    }

    /// Fixed-shape verify-graph variant of [`Self::draft_step`]: when a device
    /// GDN cache and decode-graph slot are supplied, the MTP layer's GDN step
    /// routes through `VerifyGraphState` (captured per `(ordinal, layer, M)`,
    /// with per-row rollback checkpoints). `None` keeps the eager host-GDN path.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step_graph(
        &self,
        token_embedding: &Tensor,
        wide_hidden: &Tensor,
        positions: &[u32],
        cfg: &Qwen38FlashNextConfig,
        gdn_cache: &mut crate::qwen4exp_gdn::Qwen38GdnCache,
        dev_gdn_cache: Option<&mut Option<crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache>>,
        decode_graph: Option<&mut Option<crate::qwen4exp_decode_graph::FlashDecodeGraphState>>,
        qsa_keys: &mut Vec<f32>,
        kv_k: &mut Vec<f32>,
        kv_v: &mut Vec<f32>,
        dev_kv: Option<&mut Option<crate::qwen4exp_flash_next::Qwen38DevKvArena>>,
    ) -> Result<(Tensor, Tensor)> {
        let x = self.fuse(token_embedding, wide_hidden)?;
        let multi = self.layer.forward_with_dev_gdn(
            &x,
            positions,
            None,
            cfg,
            gdn_cache,
            dev_gdn_cache,
            decode_graph,
            qsa_keys,
            kv_k,
            kv_v,
            dev_kv,
        )?;
        // The head mixer has no inject: `combine_and_mix` is the mixed stream.
        let sample = self.mixer.prepare(&multi, cfg)?.1;
        Ok((sample, multi))
    }
}

/// Opt-in switch for the Qwen4 fixed-shape MTP verify graph (`M=2`, `M=3`).
/// DEFAULT OFF to preserve the bitwise-default eager verify path until hardware
/// parity is proven; `GRIM_MTP_VERIFY_GRAPH=1|true|on` arms it (the same switch
/// used by `scripts/qwen4_gate.sh`).
pub fn qwen4_mtp_verify_graph_enabled() -> bool {
    grim_core::graph_policy::GraphEnv::from_env().mtp_verify
        && matches!(
            std::env::var("GRIM_MTP_VERIFY_GRAPH")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "true" | "on")
        )
}

/// Captured window width for a real verify window of `actual_m` rows.
/// Windows shorter than `captured_m` pad with a neutral zero row inside the
/// fixed-shape graph and slice the result back to `actual_m`.
pub fn qwen4_verify_captured_m(actual_m: usize) -> Result<usize> {
    match actual_m {
        1 => Ok(2),
        2 => Ok(2),
        3 => Ok(3),
        other => Err(Error::Config(format!(
            "qwen4 MTP verify graph: window M={other} outside 1..=3 (fixed shapes are M=2 and M=3)"
        ))),
    }
}

/// Whether the process environment keeps QSA on the device-QSA pool path,
/// where constant staged QSA tails are exact (the host `qsa_keys` mirror does
/// not advance inside a verify window). `GRIM_QSA_BOUNDS_CHECK` reads that host
/// mirror and disables `device_pool_active`, so it is a host-QSA trigger too.
pub fn verify_graph_qsa_env_ok() -> bool {
    use crate::qwen4exp_flash_next as fl;
    fl::qsa_device_gather_enabled()
        && !fl::qsa_host_fallback_enabled()
        && fl::qsa_device_select_enabled()
        && fl::qsa_device_pool_enabled()
        && !fl::qsa_bounds_check_enabled()
}

/// Fail-closed gate for staging the same pre-window QSA tail ring for every
/// verify row. That staging is exact only on the device-QSA pool/dense path,
/// where the host `qsa_keys` mirror does not advance inside the window.
/// Host-QSA selection appends raw indexer keys to `qsa_keys` per row, so a
/// constant staged tail would corrupt rollback; refuse the verify graph.
///
/// Closes every host-QSA trigger: env kill-switches (including
/// `GRIM_QSA_BOUNDS_CHECK`) and per-layer dev arena / K8V4 / device-select /
/// indexer-pool readiness for every full-attention QSA layer plus the MTP draft
/// slot. Fails closed when the device pool cannot serve the window.
pub fn verify_graph_qsa_tail_staging_ok(
    st: &crate::qwen4exp_flash_next::Qwen38GdnSession,
    cfg: &Qwen38FlashNextConfig,
    layers: &[Qwen38FlashNextBlock],
    draft_layer: &Qwen38FlashNextBlock,
    captured_m: usize,
) -> Result<()> {
    use crate::qwen4exp_flash_next as fl;
    if !fl::qsa_enabled() {
        return Ok(());
    }
    if layers.len() != cfg.num_layers {
        return Err(Error::Config(format!(
            "Qwen4 MTP verify graph: {} trunk layers for num_layers={}",
            layers.len(),
            cfg.num_layers
        )));
    }
    if !(2..=3).contains(&captured_m)
        || captured_m > crate::qwen4exp_qsa_blocks::QSA_DEVICE_POOL_MAX_ROWS
    {
        return Err(Error::Config(format!(
            "Qwen4 MTP verify graph: captured_m={captured_m} cannot be served by the device-QSA pool"
        )));
    }
    if !verify_graph_qsa_env_ok() {
        return Err(Error::Config(
            "Qwen4 MTP verify graph: constant QSA tail staging requires the device-QSA pool path; \
             host-QSA selection or host-mirror bounds check is active \
             (GRIM_QSA_HOST_FALLBACK / GRIM_QSA_DEVICE_GATHER / GRIM_QSA_DEVICE_SELECT / \
              GRIM_QSA_DEVICE_POOL / GRIM_QSA_BOUNDS_CHECK)"
                .into(),
        ));
    }
    let qcfgs = layers
        .iter()
        .map(|l| l.qsa_geometry(cfg))
        .chain(std::iter::once(draft_layer.qsa_geometry(cfg)));
    for (li, qcfg) in qcfgs.enumerate() {
        let arena = st.dev_kv.get(li).and_then(|a| a.as_ref());
        // `(appended, pool_serves_capacity)`; geometry/capacity come from
        // `QsaIndexerPool::serves_capacity` on the live pool.
        let pool = arena.and_then(|a| {
            a.idx_pool.as_ref().map(|p| {
                (
                    p.appended,
                    qcfg.map(|q| p.serves_capacity(q.idx_dim, q.compress_ratio, a.cap))
                        .unwrap_or(false),
                )
            })
        });
        verify_graph_qsa_layer_ok(
            li,
            qcfg.is_some(),
            arena.map(|a| {
                (
                    a.len,
                    a.cap,
                    a.k_k8.is_some(),
                    a.v_v4.is_some(),
                    a.qsa_sel_dev.is_some(),
                )
            }),
            pool,
            cfg,
            captured_m,
        )?;
    }
    Ok(())
}

/// Pure per-layer form of the QSA tail staging gate: `arena` carries
/// `(len, cap, k_k8_is_some, v_v4_is_some, qsa_sel_dev_is_some)` and `pool`
/// carries `(appended, serves_capacity)`. Every host-QSA trigger and pool
/// serving limit is checked here, so the gate is testable without a GPU.
pub fn verify_graph_qsa_layer_ok(
    li: usize,
    qsa_layer: bool,
    arena: Option<(usize, usize, bool, bool, bool)>,
    pool: Option<(usize, bool)>,
    cfg: &Qwen38FlashNextConfig,
    captured_m: usize,
) -> Result<()> {
    use crate::qwen4exp_flash_next as fl;
    if !qsa_layer {
        return Ok(()); // non-QSA layer: no indexer keys to append
    }
    let (len, cap, k8, v4, scratch) = arena.ok_or_else(|| {
        Error::Session(format!(
            "Qwen4 MTP verify graph: layer {li} has no device KV arena; \
             host-QSA selection would append qsa_keys under capture"
        ))
    })?;
    // At short context (`len + captured_m <= indexer_top_k`) the indexer
    // selects every cell, so the decode path takes direct-dense K8V4 attention:
    // it needs neither the lazily allocated device indexer pool nor selection
    // scratch, and it never appends raw indexer keys to the host `qsa_keys`
    // mirror. Only windows that can reach selection need the pool/select path;
    // fail closed there because host selection cannot run under capture.
    let direct_dense = len
        .checked_add(captured_m)
        .is_some_and(|end| end <= cfg.indexer_top_k);
    let dev_path_ready = k8 && v4 && scratch;
    let path_ok = if direct_dense {
        k8 && v4
    } else {
        dev_path_ready
            && fl::qsa_device_select_predicate(
                fl::qsa_device_gather_enabled(),
                fl::qsa_host_fallback_enabled(),
                fl::qsa_device_select_enabled(),
                fl::qsa_enabled(),
                true, // qsa_geometry present
                dev_path_ready,
                pool.is_some(),
                captured_m,
            )
    };
    if !verify_graph_qsa_env_ok() || !path_ok {
        return Err(Error::Session(format!(
            "Qwen4 MTP verify graph: layer {li} lacks the K8V4 device-QSA pool/select path \
             (len={len}, cap={cap}, k_k8={k8}, v_v4={v4}, scratch={scratch}, pool={}); \
             host-QSA selection would append qsa_keys under capture",
            pool.is_some()
        )));
    }
    if !crate::qwen4exp_qsa_blocks::qsa_graph_len_ok(
        len,
        cap,
        cfg.indexer_top_k,
        true,
        captured_m,
    ) {
        return Err(Error::Session(format!(
            "Qwen4 MTP verify graph: layer {li} KV arena cannot serve {captured_m} rows \
             (len={len}, cap={cap})"
        )));
    }
    if !direct_dense {
        let (appended, serves_capacity) = pool.expect("checked by qsa_device_select_predicate");
        if !serves_capacity || appended != len {
            return Err(Error::Session(format!(
                "Qwen4 MTP verify graph: layer {li} device-QSA pool cannot serve the window \
                 (appended={appended}, arena.len={len}, serves_capacity={serves_capacity})"
            )));
        }
    }
    Ok(())
}

/// Device checkpoint of `conv_state`/`ssm_state` for every verify row of one
/// fixed-shape MTP graph, plus the QSA tail ring and per-row `DraftSlotMark`
/// needed to restore the draft slot on a rejected window.
///
/// Tap/checkpoint tensors are allocated BEFORE `begin_graph_capture_force`
/// (Inkling `2837b3dcc`); capture only issues stream-ordered D2D copies into
/// them (`save_into`), and reject restores a row's checkpoint (`restore_row`).
#[derive(Debug, Clone)]
pub struct Qwen38GdnRollbackBuf {
    pub captured_m: usize,
    pub conv_state_shape: Vec<usize>,
    pub ssm_state_shape: Vec<usize>,
    /// Preallocated `[conv_state, ssm_state]` device tap buffer per row
    /// (`rows[t]` holds the state right after row `t` of the window).
    pub rows: Vec<(Tensor, Tensor)>,
    /// QSA key tail mirror saved with each row.
    pub qsa_tails: Vec<Vec<f32>>,
    /// Per-row draft-slot mark snapshot (lengths + recurrent cache + steps).
    pub draft_slot_marks: Vec<DraftSlotMark>,
    /// Leading rows actually saved in this window (`row < rows_saved`).
    pub rows_saved: usize,
}

impl Qwen38GdnRollbackBuf {
    /// Preallocate all device tap buffers before capture starts.
    pub fn new(
        device: &Device,
        captured_m: usize,
        conv_state_shape: &[usize],
        ssm_state_shape: &[usize],
    ) -> Result<Self> {
        if !(2..=3).contains(&captured_m) {
            return Err(Error::Config(format!(
                "Qwen38GdnRollbackBuf: captured_m={captured_m} outside 2..=3"
            )));
        }
        let ord = device.ordinal().ok_or_else(|| {
            Error::Backend("Qwen38GdnRollbackBuf: rollback buffers require a device ordinal".into())
        })?;
        let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ord).ok_or_else(|| {
            Error::Backend(format!("Qwen38GdnRollbackBuf: no live ROCm device {ord}"))
        })?;
        let mut rows = Vec::with_capacity(captured_m);
        for _ in 0..captured_m {
            let conv = Tensor::new(
                Arc::from(rocm.zeros(&Shape::new(conv_state_shape.to_vec()), DType::F32)?),
                Shape::new(conv_state_shape.to_vec()),
                DType::F32,
                QuantProvenance::default(),
                device.clone(),
            );
            let ssm = Tensor::new(
                Arc::from(rocm.zeros(&Shape::new(ssm_state_shape.to_vec()), DType::F32)?),
                Shape::new(ssm_state_shape.to_vec()),
                DType::F32,
                QuantProvenance::default(),
                device.clone(),
            );
            rows.push((conv, ssm));
        }
        Ok(Self {
            captured_m,
            conv_state_shape: conv_state_shape.to_vec(),
            ssm_state_shape: ssm_state_shape.to_vec(),
            rows,
            qsa_tails: vec![Vec::new(); captured_m],
            draft_slot_marks: vec![DraftSlotMark::default(); captured_m],
            rows_saved: 0,
        })
    }

    /// Stream-ordered D2D checkpoint of row `row`'s conv/ssm state.
    ///
    /// Only device launches happen here - no host metadata copies, allocations,
    /// H2D or readback - so it is safe to record inside a HIP capture bracket.
    /// `rows_saved` is deliberately NOT set here: call [`Self::commit_window_metadata`]
    /// outside the capture after the checkpoints have been recorded.
    pub fn save_device_into(
        &self,
        rocm: &grim_backend_rocm::RocmDevice,
        conv_state: &Tensor,
        ssm_state: &Tensor,
        row: usize,
    ) -> Result<()> {
        if row >= self.captured_m {
            return Err(Error::Config(format!(
                "Qwen38GdnRollbackBuf::save_device_into: row {row} >= captured_m {}",
                self.captured_m
            )));
        }
        let (conv_dst, ssm_dst) = &self.rows[row];
        for (dst, src, name) in [
            (conv_dst, conv_state, "conv_state"),
            (ssm_dst, ssm_state, "ssm_state"),
        ] {
            let dst_r = as_rocm_storage(dst, name)?;
            let src_r = as_rocm_storage(src, name)?;
            let bytes = src.shape().elem_count() * std::mem::size_of::<f32>();
            if dst.shape().elem_count() * std::mem::size_of::<f32>() < bytes {
                return Err(Error::Shape(format!(
                    "Qwen38GdnRollbackBuf::save_device_into: {name} tap buffer too small"
                )));
            }
            rocm.launch_memcpy_d2d(dst_r, src_r, 0, bytes)?;
        }
        Ok(())
    }

    /// Resets per-window checkpoint/metadata bookkeeping BEFORE any capture.
    /// Without this reset a shorter subsequent window could accept stale
    /// checkpoints left by a previous window.
    pub fn begin_window(&mut self) {
        self.rows_saved = 0;
        for tail in &mut self.qsa_tails {
            tail.clear();
        }
        self.draft_slot_marks.fill(DraftSlotMark::default());
    }

    /// Commits host-staged per-row QSA tail rings and `DraftSlotMark` snapshots
    /// outside any HIP capture bracket. `rows_saved` is driven by
    /// [`Self::commit_checkpoint_rows`] from the checkpoint rows actually
    /// written by the captured device program, not by host metadata presence.
    pub fn commit_window_metadata(
        &mut self,
        metadata: Vec<(Vec<f32>, DraftSlotMark)>,
    ) -> Result<()> {
        let n = metadata.len();
        if n > self.captured_m {
            return Err(Error::Config(format!(
                "Qwen38GdnRollbackBuf::commit_window_metadata: {n} rows > captured_m {}",
                self.captured_m
            )));
        }
        for (row, (tail, mark)) in metadata.into_iter().enumerate() {
            self.qsa_tails[row] = tail;
            self.draft_slot_marks[row] = mark;
        }
        Ok(())
    }

    /// Records how many leading device checkpoint rows are live after a
    /// capture/replay. Monotonic within one window; reset by [`Self::begin_window`].
    pub fn commit_checkpoint_rows(&mut self, rows: usize) -> Result<()> {
        if rows > self.captured_m {
            return Err(Error::Config(format!(
                "Qwen38GdnRollbackBuf::commit_checkpoint_rows: {rows} rows > captured_m {}",
                self.captured_m
            )));
        }
        self.rows_saved = self.rows_saved.max(rows);
        Ok(())
    }

    /// Host-only constructor for unit-testing the metadata staging gate.
    #[cfg(test)]
    fn for_host_metadata_test(captured_m: usize) -> Self {
        assert!((2..=3).contains(&captured_m));
        let row = || {
            (
                cpu_tensor(vec![0.0f32; 4], Shape::new(vec![4])),
                cpu_tensor(vec![0.0f32; 4], Shape::new(vec![4])),
            )
        };
        Self {
            captured_m,
            conv_state_shape: vec![4],
            ssm_state_shape: vec![4],
            rows: (0..captured_m).map(|_| row()).collect(),
            qsa_tails: vec![Vec::new(); captured_m],
            draft_slot_marks: vec![DraftSlotMark::default(); captured_m],
            rows_saved: 0,
        }
    }

    /// Stream-ordered D2D restore of row `row`'s checkpoint into the live
    /// conv/ssm state (called on reject outside capture).
    pub fn restore_row(
        &self,
        rocm: &grim_backend_rocm::RocmDevice,
        conv_state: &Tensor,
        ssm_state: &Tensor,
        row: usize,
    ) -> Result<()> {
        if row >= self.rows_saved {
            return Err(Error::Session(format!(
                "Qwen38GdnRollbackBuf::restore_row: row {row} not captured (rows_saved={})",
                self.rows_saved
            )));
        }
        let (conv_src, ssm_src) = &self.rows[row];
        for (dst, src, name) in [
            (conv_state, conv_src, "conv_state"),
            (ssm_state, ssm_src, "ssm_state"),
        ] {
            let dst_r = as_rocm_storage(dst, name)?;
            let src_r = as_rocm_storage(src, name)?;
            let bytes = dst.shape().elem_count() * std::mem::size_of::<f32>();
            if src.shape().elem_count() * std::mem::size_of::<f32>() < bytes {
                return Err(Error::Shape(format!(
                    "Qwen38GdnRollbackBuf::restore_row: {name} tap buffer too small"
                )));
            }
            rocm.launch_memcpy_d2d(dst_r, src_r, 0, bytes)?;
        }
        Ok(())
    }

    /// Host-side QSA tail ring and draft-slot mark saved for `row`.
    pub fn row_metadata(&self, row: usize) -> Result<(&[f32], &DraftSlotMark)> {
        if row >= self.rows_saved {
            return Err(Error::Session(format!(
                "Qwen38GdnRollbackBuf::row_metadata: row {row} not captured"
            )));
        }
        Ok((&self.qsa_tails[row], &self.draft_slot_marks[row]))
    }
}

fn as_rocm_storage<'a>(
    t: &'a Tensor,
    name: &str,
) -> Result<&'a grim_backend_rocm::RocmStorage> {
    t.storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| Error::Backend(format!("Qwen38GdnRollbackBuf: {name} is not RocmStorage")))
}

/// Captured GDN checkpoint row to restore after `accepted_count` accepted draft
/// rows, or `None` to keep the pre-window snapshot state.
///
/// Trunk/verify layers run `captured_m` rows (base row + `captured_m - 1` draft
/// rows), so checkpoint row `r` holds their state after `r + 1` window rows =
/// `r` accepted draft rows plus the committed base row. The MTP draft slot
/// (including the prefill draft seed inside the verify window) only runs
/// `captured_m - 1` rows - one per drafted token - so its checkpoint row `r`
/// holds the state after `r + 1` draft rows. Matching the eager draft-slot state
/// after `accepted_count` accepted draft rows therefore needs row
/// `accepted_count - 1`, or the untouched pre-window state when zero drafts
/// were accepted.
#[inline]
pub fn verify_rollback_row(accepted_count: usize, is_draft_slot: bool) -> Option<usize> {
    if is_draft_slot {
        accepted_count.checked_sub(1)
    } else {
        Some(accepted_count)
    }
}

/// Advance applied to a layer's pre-window device KV arena after restoring to
/// `accepted_count` accepted draft rows. Trunk layers commit the base row plus
/// every accepted draft row (`accepted_count + 1`).
///
/// The MTP draft slot never commits the base row itself: its `PrefillSeed`
/// stages `captured_m - 1` speculative rows, and eager's post-window redraft
/// plus `DraftSlotMark` truncation leaves the draft slot cursor at
/// `accepted_count + captured_m - 2` rows past the pre-window length. Graph
/// rollback must reproduce that exact cursor or `predict_mtp_tokens_after_forward`
/// sees an off-by-one arena and diverges on the next verify window.
#[inline]
pub fn verify_kv_row_advance(
    accepted_count: usize,
    is_draft_slot: bool,
    captured_m: usize,
) -> usize {
    if is_draft_slot {
        accepted_count + captured_m.saturating_sub(2)
    } else {
        accepted_count + 1
    }
}

/// Type-erased per-window state held in `MtpProviderAdapter`'s graph slot for
/// Qwen4 fixed-shape verify graphs.
#[derive(Debug)]
pub struct Qwen4MtpVerifyGraph {
    /// Shared fixed-shape capture registry (one key per `(ordinal, layer, M)`).
    pub verify: Arc<Mutex<crate::qwen4exp_decode_graph::VerifyGraphState>>,
    pub captured_m: usize,
    /// Pre-window device recurrent snapshot (taken outside capture via
    /// `Qwen38RecurrentHooks`), used to rewind on a partial accept.
    pub pre_snapshot: Option<Box<dyn std::any::Any + Send>>,
    pub pre_qsa_tail: Vec<f32>,
    pub pre_draft_slot_mark: Option<DraftSlotMark>,
    pub pre_dev_kv_lens: Vec<Option<usize>>,
    pub pre_qsa_pool_appended: Vec<Option<usize>>,
    pub rows_saved: usize,
    pub rollback_consumed: bool,
}

impl Qwen4MtpVerifyGraph {
    pub fn new(captured_m: usize, draft_layer: usize) -> Self {
        let mut verify = crate::qwen4exp_decode_graph::VerifyGraphState::new(captured_m);
        verify.set_draft_layer(draft_layer);
        Self {
            verify: Arc::new(Mutex::new(verify)),
            captured_m,
            pre_snapshot: None,
            pre_qsa_tail: Vec::new(),
            pre_draft_slot_mark: None,
            pre_dev_kv_lens: Vec::new(),
            pre_qsa_pool_appended: Vec::new(),
            rows_saved: 0,
            rollback_consumed: true,
        }
    }
}

/// Validates that a type-erased verify graph slot is fixed at `captured_m`.
/// Fail-closed on an unexpected type or a different captured width: replaying
/// a graph captured at M=2 under M=3 (or vice versa) would deserialize the
/// wrong checkpoint rows.
pub fn check_verify_graph_slot_shape(
    graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    captured_m: usize,
) -> Result<&mut Qwen4MtpVerifyGraph> {
    let g = graph_slot
        .as_mut()
        .and_then(|b| b.downcast_mut::<Qwen4MtpVerifyGraph>())
        .ok_or_else(|| {
            Error::Session("Qwen4 MTP verify graph slot holds an unexpected type".into())
        })?;
    if g.captured_m != captured_m {
        return Err(Error::Config(format!(
            "Qwen4 MTP verify graph slot is fixed at M={} (asked for M={captured_m})",
            g.captured_m
        )));
    }
    Ok(g)
}

/// Pre-draft state of the draft head's dedicated slot (index `cfg.num_layers`
/// in the session's per-layer vectors), recorded so a draft whose frontier did
/// not advance can be dropped before the next one runs. Without it the slot's
/// KV/QSA history grows monotonically and rejected rows condition later drafts.
#[derive(Debug, Clone, Default)]
pub struct DraftStepMark {
    pub qsa_len: usize,
    pub k_len: usize,
    pub v_len: usize,
    pub dev_len: Option<usize>,
    pub pool_appended: Option<usize>,
    pub cache: Option<crate::qwen4exp_gdn::Qwen38GdnCache>,
}

#[derive(Debug, Clone, Default)]
pub struct DraftSlotMark {
    /// Position the marked draft ran at (`current_pos - 1` at draft time).
    pub pos: u32,
    pub qsa_len: usize,
    pub k_len: usize,
    pub v_len: usize,
    /// Device KV arena length, when the slot has one.
    pub dev_len: Option<usize>,
    /// QSA device pool appended count, when present.
    pub pool_appended: Option<usize>,
    /// Recurrent (conv + delta-rule) state before the draft.
    pub cache: Option<crate::qwen4exp_gdn::Qwen38GdnCache>,
    /// Post-step marks after each emitted draft (one per emitted token, at most
    /// `steps`) so partial accepts (`1 <= advanced < depth`) restore the exact
    /// committed draft-slot state.
    pub steps: Vec<DraftStepMark>,
}

impl DraftSlotMark {
    /// True when no draft-slot snapshot was staged for this row.
    pub fn is_empty(&self) -> bool {
        self.pos == 0
            && self.qsa_len == 0
            && self.k_len == 0
            && self.v_len == 0
            && self.dev_len.is_none()
            && self.pool_appended.is_none()
            && self.cache.is_none()
            && self.steps.is_empty()
    }
}

/// Counts host round-trips of draft-path tensors on device runs (`0` on the D2D route).
pub static QWEN4_MTP_DRAFT_HOST_COPIES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn count_draft_host_copy(device_is_cpu: bool) {
    if !device_is_cpu {
        QWEN4_MTP_DRAFT_HOST_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Truncate draft-slot KV/QSA caches and restore the recurrent state to a marked
/// snapshot. Only shrinks lengths; the device arena length and pool counter are
/// restored alongside the host mirrors.
fn apply_draft_slot_snapshot(
    state: &mut crate::qwen4exp_flash_next::Qwen38GdnSession,
    slot: usize,
    qsa_len: usize,
    k_len: usize,
    v_len: usize,
    dev_len: Option<usize>,
    pool_appended: Option<usize>,
    cache: Option<crate::qwen4exp_gdn::Qwen38GdnCache>,
) {
    state.qsa_keys[slot].truncate(qsa_len);
    state.kv_k[slot].truncate(k_len);
    state.kv_v[slot].truncate(v_len);
    if let Some(c) = cache {
        state.caches[slot] = c;
    }
    if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
        if let Some(l) = dev_len {
            if l <= arena.len {
                arena.len = l;
                if let (Some(ord), Some(len_r)) = (
                    arena.len_dev.device().ordinal(),
                    arena
                        .len_dev
                        .storage()
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        let _ = rocm.write_i32_scalar(len_r, l as i32);
                    }
                }
            }
        }
        if let Some(app) = pool_appended {
            if let Some(pool) = arena.idx_pool.as_mut() {
                if app <= pool.appended {
                    pool.appended = app;
                }
            }
        }
    }
}

/// `MtpDepthProvider` adapter over [`Qwen4MtpHead`] for the speculative path.
///
/// The draft layer keeps its own K/V history and QSA keys in the session,
/// indexed by a dedicated slot after the trunk (`num_layers`), so each draft
/// step sees the whole draft context.
pub struct Qwen4MtpProvider {
    /// The trunk this draft extends. Owning it is what lets the provider
    /// satisfy `MtpProviderAdapter`'s `CausalLm + MtpDepthProvider` bound
    /// and reuse the trunk's `tok_embeddings` + `output` (`lm_head`) with
    /// zero duplicate VRAM allocation.
    pub base: std::sync::Arc<crate::qwen4exp_flash_next::Qwen38FlashNext>,
    pub head: Qwen4MtpHead,
    pub cfg: Qwen38FlashNextConfig,
    /// Draft depth decided at load time (never re-read from the environment:
    /// the caller may clear `GRIM_FLASH_MTP` after loading).
    pub depth: usize,
    /// Per draft row top-1 softmax probability from the last prediction call.
    pub last_confidence: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
}

/// Kill-switch semantics for the Qwen4 MTP draft: DEFAULT ON.
/// `GRIM_FLASH_MTP` set to `0`, `false` or `off` (trimmed, case-insensitive)
/// is the only way to disable; unset keeps the draft loaded.
pub fn flash_mtp_gate(flash: Option<&str>) -> bool {
    !matches!(
        flash.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

pub fn flash_mtp_gate_env() -> bool {
    flash_mtp_gate(std::env::var("GRIM_FLASH_MTP").ok().as_deref())
}

fn mtp_min_conf() -> f32 {
    std::env::var("GRIM_MTP_MIN_CONF")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.65)
}

impl Qwen4MtpProvider {
    /// Loads unless the `GRIM_FLASH_MTP` kill-switch is explicitly off.
    pub fn maybe_load(
        ws: &WeightSource<'_>,
        cfg: &Qwen38FlashNextConfig,
        tp: TensorParallelConfig,
        base: std::sync::Arc<crate::qwen4exp_flash_next::Qwen38FlashNext>,
    ) -> Result<Option<Self>> {
        if !flash_mtp_gate_env() {
            return Ok(None);
        }
        Self::load(ws, cfg, tp, base).map(Some)
    }

    /// Number of draft rows the confidence policy emits: the first draft is
    /// always emitted, subsequent rows require `>= GRIM_MTP_MIN_CONF`.
    pub fn effective_depth(rows: usize, conf: &[f32]) -> usize {
        if rows == 0 {
            return 0;
        }
        let min_conf = mtp_min_conf();
        1 + conf
            .iter()
            .skip(1)
            .take(rows - 1)
            .take_while(|&&c| c >= min_conf)
            .count()
    }

    /// Loads the MTP head, reusing the trunk's embedding and LM head (zero duplicate VRAM).
    pub fn load(
        ws: &WeightSource<'_>,
        cfg: &Qwen38FlashNextConfig,
        tp: TensorParallelConfig,
        base: std::sync::Arc<crate::qwen4exp_flash_next::Qwen38FlashNext>,
    ) -> Result<Self> {
        if base.device() != &ws.device() {
            return Err(Error::Config(format!(
                "Qwen4 MTP: trunk is on {:?} but the head weights come from {:?}",
                base.device(),
                ws.device()
            )));
        }
        let head = Qwen4MtpHead::load(ws, cfg, tp)?;
        let depth = qwen4_mtp_depth(cfg.nextn_layers, flash_mtp_gate_env());
        Ok(Self {
            base,
            head,
            cfg: cfg.clone(),
            depth,
            last_confidence: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        })
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Draft depth the Qwen4 MTP head serves.
///
/// Zero unless `GRIM_FLASH_MTP` is on (default on, kill-switch off), otherwise
/// the explicit `GRIM_MTP_DEPTH`/`GRIM_MTP_DRAFT_ITERS` override or depth 2,
/// clamped to [`crate::native_mtp::MTP_MAX_DRAFT_DEPTH`].
fn qwen4_mtp_depth(nextn_layers: usize, flash_mtp: bool) -> usize {
    if !flash_mtp || nextn_layers == 0 {
        return 0;
    }
    let env_depth = std::env::var("GRIM_MTP_DEPTH")
        .ok()
        .or_else(|| std::env::var("GRIM_MTP_DRAFT_ITERS").ok())
        .and_then(|v| v.trim().parse::<usize>().ok());
    match env_depth {
        Some(d) => d.clamp(1, crate::native_mtp::MTP_MAX_DRAFT_DEPTH),
        None => 2.min(crate::native_mtp::MTP_MAX_DRAFT_DEPTH),
    }
}

/// Prefill draft-step failures since process start.
///
/// Each one means the drafter declined to seed its KV from the prompt for
/// that request. The trunk stream is unaffected, but every later draft runs
/// without prompt context until the next successful seed. Exposed so the
/// fault-injection gate can assert the decline was counted, not silently
/// dropped.
pub static QWEN4_PREFILL_DRAFT_DECLINES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Handles a failed prefill draft step without poisoning the drafter.
///
/// A failed step may already have appended KV/QSA rows and advanced the GDN
/// cache; keeping them would condition every later draft on a half-written
/// context. Clear the draft slot back to its virgin state, count the decline,
/// and log the first one only.
fn decline_prefill_draft(
    state: &mut crate::qwen4exp_flash_next::Qwen38GdnSession,
    slot: usize,
    error: &Error,
) {
    if let Some(k) = state.kv_k.get_mut(slot) {
        k.clear();
    }
    if let Some(v) = state.kv_v.get_mut(slot) {
        v.clear();
    }
    if let Some(q) = state.qsa_keys.get_mut(slot) {
        q.clear();
    }
    if let Some(c) = state.caches.get_mut(slot) {
        *c = Default::default();
    }
    let n = QWEN4_PREFILL_DRAFT_DECLINES
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        + 1;
    if n == 1 {
        eprintln!("[qwen4-mtp] prefill draft step failed; MTP seed declined: {error}");
    }
}

impl Model for Qwen4MtpProvider {
    fn config(&self) -> &dyn ModelConfig {
        self.base.config()
    }
    fn device(&self) -> &grim_tensor::Device {
        self.base.device()
    }
    fn param_arith(&self) -> grim_tensor::ArithType {
        self.base.param_arith()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for Qwen4MtpProvider {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.base.new_session()
    }
    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        let logits = self.base.forward(session, input_ids, positions, adapters)?;
        let seq_len = input_ids.shape().elem_count();
        // Prefill blk.40's QSA KV cache on (ids[1..T], wide[0..T-1], pos[0..T-1])
        // so subsequent draft steps have the full prompt context.
        // GRIM_QWEN4_SKIP_DRAFT_PREFILL=1: parity diagnostic - skip it entirely
        // (draft quality degrades; the trunk stream must still match a plain
        // decode if this prefill is what corrupts it).
        if seq_len > 1 && !matches!(
            std::env::var("GRIM_QWEN4_SKIP_DRAFT_PREFILL").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            if let Some(wide) = session.get_last_wide_hidden_state() {
                let hc_dim = self.cfg.hc_count * self.cfg.hidden_size;
                let wide_rows = wide.shape().elem_count() / hc_dim.max(1);
                if wide_rows == seq_len {
                    // Both CPU and ROCm tensors carry token ids and positions as
                    // f32 values here. `RocmStorage::to_cpu_vec_u32` reinterprets
                    // raw f32 bits as u32 (CPU storage casts numerically), so a
                    // device-resident `positions` inside a verify graph would
                    // hand PrefillSeed garbage RoPE positions and diverge from
                    // the eager path. Cast through f32 on both backends.
                    let ids_u32: Vec<u32> = input_ids
                        .to_vec_f32()?
                        .into_iter()
                        .map(|v| v as u32)
                        .collect();
                    let pos_u32: Vec<u32> = positions
                        .to_vec_f32()?
                        .into_iter()
                        .map(|v| v as u32)
                        .collect();
                    let pre_len = seq_len - 1;
                    let embed_pre = self.base.embed_token_ids(&ids_u32[1..seq_len])?;
                    let wide_v = wide.to_vec_f32()?;
                    let wide_pre_cpu = cpu_tensor(
                        wide_v[..pre_len * hc_dim].to_vec(),
                        Shape::new(vec![pre_len, hc_dim]),
                    );
                    let wide_pre = if self.base.device().is_cpu() {
                        wide_pre_cpu
                    } else {
                        grim_nn::modules::move_to_device(&wide_pre_cpu, self.base.device())?
                    };
                    let mut state: crate::qwen4exp_flash_next::Qwen38GdnSession = match session
                        .model_state_mut()
                        .and_then(|s| s.downcast_mut())
                    {
                        Some(s) => std::mem::take(s),
                        None => Default::default(),
                    };
                    let slot = self.cfg.num_layers;
                    if state.kv_k.len() <= slot {
                        state.kv_k.resize(slot + 1, Vec::new());
                        state.kv_v.resize(slot + 1, Vec::new());
                        state.qsa_keys.resize(slot + 1, Vec::new());
                        state.caches.resize(slot + 1, Default::default());
                        state.device_caches.resize(slot + 1, None);
                        state.dev_kv.resize(slot + 1, None);
                    }
                    let graph_active =
                        crate::qwen4exp_decode_graph::active_verify_graph().is_some();
                    let draft_seed = if graph_active {
                        crate::qwen4exp_decode_graph::with_verify_gdn_role(
                            crate::qwen4exp_decode_graph::VerifyGdnRole::PrefillSeed,
                            || {
                                self.head.draft_step_graph(
                                    &embed_pre,
                                    &wide_pre,
                                    &pos_u32[..pre_len],
                                    &self.cfg,
                                    &mut state.caches[slot],
                                    state.device_caches.get_mut(slot),
                                    Some(&mut state.decode_graph),
                                    &mut state.qsa_keys[slot],
                                    &mut state.kv_k[slot],
                                    &mut state.kv_v[slot],
                                    state.dev_kv.get_mut(slot),
                                )
                            },
                        )
                    } else {
                        self.head.draft_step(
                            &embed_pre,
                            &wide_pre,
                            &pos_u32[..pre_len],
                            &self.cfg,
                            &mut state.caches[slot],
                            &mut state.qsa_keys[slot],
                            &mut state.kv_k[slot],
                            &mut state.kv_v[slot],
                            state.dev_kv.get_mut(slot),
                        )
                    };
                    if let Err(e) = draft_seed {
                        if graph_active {
                            // Under an active verify graph the captured draft
                            // slot must match its checkpoints: declining the
                            // seed would leave stale device state that can
                            // still pass `validate_window_checkpoints`.
                            session.set_model_state(Box::new(state));
                            return Err(e);
                        }
                        // Declining the seed must not fail the trunk stream,
                        // but it must be visible and must not leave partial
                        // draft rows behind.
                        decline_prefill_draft(&mut state, slot, &e);
                    }
                    // The seed advanced the slot to the prompt frontier: any
                    // mark from an earlier request is meaningless.
                    state.draft_slot_mark = None;
                    session.set_model_state(Box::new(state));
                }
            }
        }
        Ok(logits)
    }
    fn has_recurrent_state(&self) -> bool {
        self.base.has_recurrent_state()
    }
    fn num_layers_hint(&self) -> Option<usize> {
        self.base.num_layers_hint()
    }
    fn prepare_session(&self, session: &mut dyn SessionT) {
        self.base.prepare_session(session)
    }
    fn arch_hyperparams(&self) -> Option<grim_core::hyperparams::ArchHyperparameters> {
        self.base.arch_hyperparams()
    }
    fn hidden_size_hint(&self) -> Option<usize> {
        self.base.hidden_size_hint()
    }
}

impl Qwen4MtpProvider {
    /// Eager rollback of the draft slot after a verify window: shrink the
    /// draft KV/QSA/recurrent state back to `accepted_tokens` committed rows.
    /// Returns `true` when a mark was consumed and state was restored.
    pub fn rollback_draft_slot_to_accepted(
        &self,
        session: &mut dyn SessionT,
        base_pos: u32,
        accepted_tokens: usize,
    ) -> Result<bool> {
        let Some(state) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<crate::qwen4exp_flash_next::Qwen38GdnSession>())
        else {
            return Ok(false);
        };
        if !state
            .draft_slot_mark
            .as_ref()
            .map(|m| m.pos.saturating_add(1) == base_pos)
            .unwrap_or(false)
        {
            return Ok(false);
        }
        let slot = self.cfg.num_layers;
        let accepted = accepted_tokens.min(self.depth.max(1));
        // Validate before consuming the mark: a too-large accepted count must
        // leave the mark intact for the caller's next rollback attempt.
        if accepted > 0
            && !state
                .draft_slot_mark
                .as_ref()
                .map(|m| m.steps.len() >= accepted)
                .unwrap_or(false)
        {
            return Ok(false);
        }
        let mark = state.draft_slot_mark.take().expect("checked above");
        let (qsa_len, k_len, v_len, dev_len, pool_appended, cache) = if accepted == 0 {
            (
                mark.qsa_len,
                mark.k_len,
                mark.v_len,
                mark.dev_len,
                mark.pool_appended,
                mark.cache,
            )
        } else if let Some(sm) = mark.steps.get(accepted - 1) {
            (
                sm.qsa_len,
                sm.k_len,
                sm.v_len,
                sm.dev_len,
                sm.pool_appended,
                sm.cache.clone(),
            )
        } else {
            return Ok(false);
        };
        apply_draft_slot_snapshot(
            state, slot, qsa_len, k_len, v_len, dev_len, pool_appended, cache,
        );
        Ok(true)
    }

    /// Serves one M=2 or M=3 verify window through the fixed-shape Qwen4 MTP
    /// verify graph, returning `[actual_m, vocab]` logits.
    ///
    /// The graph is keyed by `(ordinal, layer, captured_m)`; shorter real
    /// windows pad with neutral zero rows and slice back to `actual_m`.
    /// Pre-window state is snapshotted outside capture; on a partial accept the
    /// captured per-row GDN checkpoints plus the QSA tail / `DraftSlotMark`
    /// restore the exact committed row without re-running the trunk.
    pub fn forward_verify_graph(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        tokens: &[u32],
        pos: u32,
        captured_m: usize,
    ) -> Result<Option<Tensor>> {
        let actual_m = tokens.len();
        let captured = qwen4_verify_captured_m(captured_m)?;
        if captured_m != captured || actual_m == 0 || actual_m > captured {
            return Err(Error::Config(format!(
                "Qwen4 MTP verify graph: actual_m={actual_m} captured_m={captured_m} (fixed shapes are 2 and 3)"
            )));
        }
        let ord = self.base.device().ordinal().ok_or_else(|| {
            Error::Backend("Qwen4 MTP verify graph requires a device ordinal".into())
        })?;
        let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ord).ok_or_else(|| {
            Error::Backend(format!("Qwen4 MTP verify graph: no live ROCm device {ord}"))
        })?;
        if rocm.is_capturing() {
            return Err(Error::Backend(
                "Qwen4 MTP verify graph: nested graph capture is forbidden".into(),
            ));
        }
        if graph_slot.is_none()
            || !graph_slot
                .as_ref()
                .and_then(|b| b.downcast_ref::<Qwen4MtpVerifyGraph>())
                .map(|g| g.captured_m == captured)
                .unwrap_or(false)
        {
            // Each fixed shape M=2 / M=3 has its own capture keys inside
            // `VerifyGraphState`, so switching width re-initializes the slot
            // instead of failing the whole decode run.
            *graph_slot = Some(Box::new(Qwen4MtpVerifyGraph::new(
                captured,
                self.cfg.num_layers,
            )));
        }
        let g = check_verify_graph_slot_shape(graph_slot, captured)?;

        // Snapshot the pre-window recurrent state OUTSIDE capture so a reject can
        // rewind device GDN + KV + QSA lengths without a host round-trip.
        let hooks = session.recurrent_hooks().ok_or_else(|| {
            Error::Session("Qwen4 MTP verify graph: session has no recurrent hooks".into())
        })?;
        let state_any = session.model_state().ok_or_else(|| {
            Error::Session("Qwen4 MTP verify graph: session has no model state".into())
        })?;
        let snap = hooks
            .snapshot_recurrent(state_any, session.current_pos())?
            .ok_or_else(|| Error::Session("Qwen4 MTP verify graph: recurrent snapshot declined".into()))?;
        let (pre_qsa_tail, pre_draft_slot_mark, pre_dev_kv_lens, pre_qsa_pool_appended) = {
            let st = session
                .model_state()
                .and_then(|s| s.downcast_ref::<crate::qwen4exp_flash_next::Qwen38GdnSession>())
                .ok_or_else(|| Error::Session("Qwen4 MTP verify graph: not a Qwen4 session".into()))?;
            let draft_slot = self.cfg.num_layers;
            // Fail closed when any host-QSA trigger is active or a layer's
            // device-QSA pool cannot serve the window: the staged per-row QSA
            // tail ring is a constant pre-window mirror, exact only when no
            // layer appends raw indexer keys to `qsa_keys` under capture.
            verify_graph_qsa_tail_staging_ok(
                st,
                &self.cfg,
                &self.base.layers,
                &self.head.layer,
                captured,
            )?;
            (
                st.qsa_keys.get(draft_slot).cloned().unwrap_or_default(),
                st.draft_slot_mark.clone(),
                st.dev_kv.iter().map(|a| a.as_ref().map(|x| x.len)).collect(),
                st.dev_kv
                    .iter()
                    .map(|a| {
                        a.as_ref()
                            .and_then(|x| x.idx_pool.as_ref().map(|p| p.appended))
                    })
                    .collect(),
            )
        };
        g.pre_snapshot = Some(snap);
        g.pre_qsa_tail = pre_qsa_tail;
        g.pre_draft_slot_mark = pre_draft_slot_mark;
        g.pre_dev_kv_lens = pre_dev_kv_lens;
        g.pre_qsa_pool_appended = pre_qsa_pool_appended;
        g.rows_saved = 0;
        g.rollback_consumed = false;
        let verify_arc = g.verify.clone();
        // Stage per-row QSA tail rings and DraftSlotMark snapshots on the host
        // BEFORE capture begins; capture/replay commits them to the rollback
        // buffers only after the device checkpoints are recorded.
        verify_arc
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stage_window_metadata(
                captured,
                &g.pre_qsa_tail,
                g.pre_draft_slot_mark.as_ref().unwrap_or(&DraftSlotMark::default()),
            )?;

        // Pad token ids/positions to the captured shape BEFORE the capture
        // bracket; neutral zero token for tail rows.
        let mut ids = tokens.to_vec();
        ids.resize(captured, 0u32);
        let ids_f32: Vec<f32> = ids.iter().map(|&t| t as f32).collect();
        let pos_f32: Vec<f32> = (0..captured).map(|i| (pos + i as u32) as f32).collect();
        let ids_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(ids_f32, Shape::new(vec![captured])),
            self.base.device(),
        )?;
        let pos_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(pos_f32, Shape::new(vec![captured])),
            self.base.device(),
        )?;

        // Verify needs logits for every captured row, not just the last row:
        // the last-row LM head optimization would otherwise return `[1, vocab]`.
        let prev_full_logits = session.full_output_logits();
        session.set_full_output_logits(true);
        let logits_res = crate::qwen4exp_decode_graph::with_active_verify_graph(
            verify_arc.clone(),
            || <Self as CausalLm>::forward(self, session, &ids_dev, &pos_dev, &[]),
        );
        session.set_full_output_logits(prev_full_logits);
        let logits = logits_res?;
        // Fail closed if any layer (including the MTP draft slot) did not record
        // its captured per-row checkpoints: a missing checkpoint cannot be
        // rolled back exactly on a mid-window reject.
        {
            let verify = verify_arc.lock().unwrap_or_else(|e| e.into_inner());
            let st = session
                .model_state()
                .and_then(|s| s.downcast_ref::<crate::qwen4exp_flash_next::Qwen38GdnSession>())
                .ok_or_else(|| Error::Session("Qwen4 MTP verify graph: not a Qwen4 session".into()))?;
            let mut layers: Vec<(usize, usize)> = st
                .device_caches
                .iter()
                .enumerate()
                .filter_map(|(li, dc)| {
                    dc.as_ref()
                        .and_then(|c| c.conv_state.device().ordinal())
                        .map(|lord| (lord, li))
                })
                .collect();
            // The MTP draft slot (layer `cfg.num_layers`) must have its own
            // checkpoint at `(ord, cfg.num_layers, captured_m)`, not a seq_len=1
            // draft graph key - but only when that slot actually has a device
            // GDN cache. A full-attention draft layer has no GDN step (and
            // therefore no width_buf); its rollback is carried by the QSA tail
            // ring, DraftSlotMark and pre-window recurrent snapshot.
            let draft_layer = self.cfg.num_layers;
            let draft_has_gdn = st
                .device_caches
                .get(draft_layer)
                .and_then(|c| c.as_ref())
                .is_some();
            if draft_has_gdn && !layers.contains(&(ord, draft_layer)) {
                layers.push((ord, draft_layer));
            }
            verify.validate_window_checkpoints(
                captured,
                &layers,
                if draft_has_gdn { draft_layer } else { usize::MAX },
            )?;
        }
        g.rows_saved = captured;
        // The graph adopts session state; the wrapper assumes the graph does not
        // advance the logical position itself (it sets it on commit).
        session.set_pos(pos as usize);

        // Shorter real windows: rewind the GDN state from the captured checkpoint
        // of the last real row so padded rows never poison the window commit.
        if actual_m < captured {
            let rows_saved = self.restore_verify_graph_row_inner(graph_slot, session, actual_m - 1)?;
            if !rows_saved {
                return Err(Error::Session(
                    "Qwen4 MTP verify graph: padding rollback declined".into(),
                ));
            }
        }

        let vocab = *logits.shape().dims().last().unwrap_or(&0);
        if vocab == 0 || logits.shape().elem_count() < captured * vocab {
            return Err(Error::Shape(format!(
                "Qwen4 MTP verify graph: logits hold {} values, expected at least {}",
                logits.shape().elem_count(),
                captured * vocab
            )));
        }
        // Zero-copy slice of the fixed-shape logits back to `actual_m` rows.
        let sliced = Tensor::new(
            logits.storage().clone(),
            Shape::new(vec![actual_m, vocab]),
            logits.dtype(),
            logits.provenance().clone(),
            logits.device().clone(),
        );
        Ok(Some(sliced))
    }

    /// Restores the captured per-row GDN checkpoint and QSA / draft-slot state
    /// after a partial accept (`accepted_count` = number of accepted draft rows).
    /// Called from `MtpProviderAdapter::publish_m2_graph_hidden_row`, which runs
    /// with `session` immediately before `rollback_m2_graph_to_accepted`.
    pub fn restore_verify_graph_row(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        accepted_count: usize,
    ) -> Result<bool> {
        self.restore_verify_graph_row_inner(graph_slot, session, accepted_count)
    }

    fn restore_verify_graph_row_inner(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        accepted_count: usize,
    ) -> Result<bool> {
        let Some(g) = graph_slot
            .as_mut()
            .and_then(|b| b.downcast_mut::<Qwen4MtpVerifyGraph>())
        else {
            return Ok(false);
        };
        if g.rollback_consumed || g.rows_saved == 0 {
            return Ok(false);
        }
        // Full accept: the whole window is committed; drop the pre-window snapshot.
        if accepted_count + 1 >= g.captured_m {
            g.pre_snapshot = None;
            g.rollback_consumed = true;
            return Ok(true);
        }
        let hooks = session.recurrent_hooks().ok_or_else(|| {
            Error::Session("Qwen4 MTP verify graph rollback: session has no recurrent hooks".into())
        })?;
        let state_any = session.model_state_mut().ok_or_else(|| {
            Error::Session("Qwen4 MTP verify graph rollback: session has no model state".into())
        })?;
        if g.pre_snapshot.is_none() {
            return Err(Error::Session(
                "Qwen4 MTP verify graph rollback: pre-window snapshot missing".into(),
            ));
        }
        let st = state_any
            .downcast_mut::<crate::qwen4exp_flash_next::Qwen38GdnSession>()
            .ok_or_else(|| Error::Session("Qwen4 MTP verify graph rollback: not a Qwen4 session".into()))?;
        let ord = self.base.device().ordinal().ok_or_else(|| {
            Error::Backend("Qwen4 MTP verify graph rollback: no device ordinal".into())
        })?;
        let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ord).ok_or_else(|| {
            Error::Backend(format!("Qwen4 MTP verify graph rollback: no live ROCm device {ord}"))
        })?;
        let slot = self.cfg.num_layers;

        // Pre-validate EVERY checkpoint before mutating live state: a missing
        // layer checkpoint or row metadata must fail closed with Err, never
        // leave a half-restored recurrent/KV state behind.
        let (checkpoint_rows, draft_qsa_tail) = {
            let verify = g.verify.lock().unwrap_or_else(|e| e.into_inner());
            let mut checkpoint_rows = Vec::new();
            for (li, dc_opt) in st.device_caches.iter().enumerate() {
                let Some(dc) = dc_opt.as_ref() else { continue };
                let layer_ord = dc.conv_state.device().ordinal().unwrap_or(ord);
                let vwb = verify
                    .width_buf(layer_ord, li, g.captured_m)
                    .ok_or_else(|| {
                        Error::Session(format!(
                            "Qwen4 MTP verify graph rollback: missing layer {li} checkpoint"
                        ))
                    })?;
                let row = verify_rollback_row(accepted_count, li == slot);
                let needed = row.unwrap_or(0);
                if vwb.rollback.rows_saved <= needed {
                    return Err(Error::Session(format!(
                        "Qwen4 MTP verify graph rollback: missing row {needed} on layer {li}"
                    )));
                }
                checkpoint_rows.push((li, row));
            }
            // A full-attention draft slot has no GDN checkpoint; its QSA tail
            // falls back to the pre-window snapshot below.
            let draft_qsa_tail = if st.device_caches.get(slot).and_then(|c| c.as_ref()).is_some() {
                let draft_vwb = verify
                    .width_buf(ord, slot, g.captured_m)
                    .ok_or_else(|| {
                        Error::Session(format!(
                            "Qwen4 MTP verify graph rollback: missing draft slot {slot} checkpoint"
                        ))
                    })?;
                let (tail, _mark) = draft_vwb.rollback.row_metadata(accepted_count)?;
                tail.to_vec()
            } else {
                Vec::new()
            };
            (checkpoint_rows, draft_qsa_tail)
        };
        for (li, arena_opt) in st.dev_kv.iter().enumerate() {
            if arena_opt.is_some()
                && (g.pre_dev_kv_lens.len() <= li || g.pre_qsa_pool_appended.len() <= li)
            {
                return Err(Error::Session(format!(
                    "Qwen4 MTP verify graph rollback: missing pre-window KV metadata for layer {li}"
                )));
            }
        }

        // All checkpoints present: restore the pre-window recurrent state
        // (which also resets the draft slot when zero drafts were accepted),
        // then replay the committed row's captured conv/ssm checkpoint on each
        // trunk layer and, for >= 1 accepted draft, on the draft slot at its
        // one-row-shifted checkpoint index.
        hooks.restore_recurrent(state_any, g.pre_snapshot.as_deref().expect("validated above"))?;
        let st = state_any
            .downcast_mut::<crate::qwen4exp_flash_next::Qwen38GdnSession>()
            .expect("downcast validated above");
        let verify = g.verify.lock().unwrap_or_else(|e| e.into_inner());
        for (li, row) in checkpoint_rows {
            let Some(row) = row else {
                continue;
            };
            let dc = st.device_caches[li]
                .as_mut()
                .expect("validated above");
            verify
                .width_buf(dc.conv_state.device().ordinal().unwrap_or(ord), li, g.captured_m)
                .expect("validated above")
                .rollback
                .restore_row(&rocm, &dc.conv_state, &dc.ssm_state, row)?;
        }

        // Replay the committed row's PLE dilated-conv history and n-gram
        // context exactly as the eager `commit_window_rows` fast path does.
        // `hooks.restore_recurrent` above rewinds both to pre-window; leaving
        // them there makes the next window's PLE inputs diverge bitwise.
        for p in st.ple_conv_dev.iter_mut().flatten() {
            let Some(ord) = p.device().ordinal() else { continue };
            if !crate::qwen4exp_flash_next::ple_base_row::restore_row(ord, accepted_count, p)? {
                return Err(Error::Session(format!(
                    "Qwen4 MTP verify graph rollback: no PLE row for accepted_count={accepted_count}"
                )));
            }
        }
        if let Some(ng) = st
            .ngram_window_rows
            .get(accepted_count)
            .filter(|v| !v.is_empty())
        {
            st.ngram_ctx = ng.clone();
        } else if accepted_count == 0 && !st.ngram_base_row.is_empty() {
            st.ngram_ctx = st.ngram_base_row.clone();
        }
        if accepted_count > 0 {
            if let Some(h) = st
                .window_row_hidden
                .get(accepted_count)
                .and_then(|o| o.clone())
            {
                st.window_base_hidden = Some(h);
            }
        }

        // Restore the captured QSA tail ring for the committed row, then
        // re-expose the window's device KV rows.
        if st.qsa_keys.len() <= slot {
            st.qsa_keys.resize(slot + 1, Vec::new());
        }
        st.qsa_keys[slot] = if draft_qsa_tail.is_empty() {
            g.pre_qsa_tail.clone()
        } else {
            draft_qsa_tail
        };
        // `Qwen4MtpProvider::forward` clears `draft_slot_mark` when PrefillSeed
        // advances the draft slot to the verify window's prompt frontier. Eager
        // rollback therefore leaves no mark for `predict_mtp_tokens_after_forward`
        // to consume on redraft; re-installing a staged mark here would trigger
        // a spurious draft-slot truncation and desync the KV/QSA cursor.
        st.draft_slot_mark = None;
        for (li, arena_opt) in st.dev_kv.iter_mut().enumerate() {
            let Some(arena) = arena_opt.as_mut() else { continue };
            let adv = verify_kv_row_advance(accepted_count, li == slot, g.captured_m);
            let pre_len = g.pre_dev_kv_lens.get(li).copied().flatten();
            if let Some(base) = pre_len {
                arena.len = base.saturating_add(adv);
                if let (Some(ord), Some(len_r)) = (
                    arena.len_dev.device().ordinal(),
                    arena
                        .len_dev
                        .storage()
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        rocm.write_i32_scalar(len_r, arena.len as i32)?;
                    }
                }
            }
            let pre_app = g.pre_qsa_pool_appended.get(li).copied().flatten();
            if let (Some(base), Some(pool)) = (pre_app, arena.idx_pool.as_mut()) {
                pool.appended = base.saturating_add(adv);
            }
        }
        g.pre_snapshot = None;
        g.rollback_consumed = true;
        Ok(true)
    }

    /// Full-accept bookkeeping: drop the pre-window rollback snapshot.
    pub fn commit_verify_graph(&self, graph_slot: &mut Option<Box<dyn std::any::Any + Send>>) -> Result<()> {
        if let Some(g) = graph_slot
            .as_mut()
            .and_then(|b| b.downcast_mut::<Qwen4MtpVerifyGraph>())
        {
            g.pre_snapshot = None;
            g.rollback_consumed = true;
        }
        Ok(())
    }
}

impl crate::native_mtp::MtpDepthProvider for Qwen4MtpProvider {
    fn mtp_depth(&self) -> usize {
        // Decided at load: default-on with `GRIM_FLASH_MTP=0` kill switch; capped at the hard max.
        self.depth
    }

    fn last_draft_confidence(&self) -> Vec<f32> {
        self.last_confidence
            .lock()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    fn predict_mtp_tokens(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<Vec<u32>> {
        let base_logits = self.base.forward(session, input_ids, positions, &[])?;
        self.predict_mtp_tokens_after_forward(session, &base_logits)
    }

    fn predict_mtp_tokens_after_forward(
        &self,
        session: &mut dyn SessionT,
        base_logits: &Tensor,
    ) -> Result<Vec<u32>> {
        let vocab = self.cfg.vocab_size;
        let next_id = if !base_logits.device().is_cpu()
            && crate::qwen4exp_flash_next::qwen4_device_argmax_enabled()
        {
            crate::qwen4exp_flash_next::argmax_last_row_on_device(base_logits)?
        } else {
            let logits = base_logits.to_vec_f32()?;
            if logits.len() < vocab {
                return Err(Error::Session(format!(
                    "MTP draft: base logits hold {} values, need {vocab}",
                    logits.len()
                )));
            }
            argmax(&logits[logits.len() - vocab..]) as u32
        };

        let wide = session
            .get_last_wide_hidden_state()
            .ok_or_else(|| Error::Session("MTP draft: no wide hidden state; run the base forward first".into()))?;
        let hc_dim = self.cfg.hc_count * self.cfg.hidden_size;
        let rows = wide.shape().elem_count() / hc_dim.max(1);
        let wide_last = if rows > 1 {
            if let Some(rocm) = wide
                .device()
                .ordinal()
                .and_then(grim_backend_rocm::RocmDevice::shared_if_alive)
            {
                let (storage, _handle) =
                    rocm.slice_rows_f32(wide.storage().as_ref(), rows - 1, 1, hc_dim)?;
                Tensor::new(
                    std::sync::Arc::from(storage),
                    Shape::new(vec![1, hc_dim]),
                    grim_tensor::DType::F32,
                    wide.provenance().clone(),
                    wide.device().clone(),
                )
            } else {
                count_draft_host_copy(wide.device().is_cpu());
                let v = wide.to_vec_f32()?;
                let t = cpu_tensor(
                    v[(rows - 1) * hc_dim..].to_vec(),
                    Shape::new(vec![1, hc_dim]),
                );
                if self.base.device().is_cpu() {
                    t
                } else {
                    grim_nn::modules::move_to_device(&t, self.base.device())?
                }
            }
        } else {
            wide
        };

        let mut state: crate::qwen4exp_flash_next::Qwen38GdnSession = match session
            .model_state_mut()
            .and_then(|s| s.downcast_mut())
        {
            Some(s) => std::mem::take(s),
            None => Default::default(),
        };
        // Dedicated draft slot after the trunk layers.
        let slot = self.cfg.num_layers;
        if state.kv_k.len() <= slot {
            state.kv_k.resize(slot + 1, Vec::new());
            state.kv_v.resize(slot + 1, Vec::new());
            state.qsa_keys.resize(slot + 1, Vec::new());
            state.caches.resize(slot + 1, Default::default());
            state.device_caches.resize(slot + 1, None);
            state.dev_kv.resize(slot + 1, None);
        }
        let graph_active = crate::qwen4exp_decode_graph::active_verify_graph().is_some();
        let pos = session.current_pos().saturating_sub(1) as u32;

        // A marked draft whose frontier did not advance (or only partially advanced
        // when depth > 1) left uncommitted draft rows in the draft slot: truncate
        // the rejected tail so future drafts are never conditioned on rejected tokens.
        if let Some(mark) = state.draft_slot_mark.take() {
            let advanced = pos.saturating_sub(mark.pos) as usize;
            if mark.pos == pos {
                state.qsa_keys[slot].truncate(mark.qsa_len);
                state.kv_k[slot].truncate(mark.k_len);
                state.kv_v[slot].truncate(mark.v_len);
                if let Some(c) = mark.cache {
                    state.caches[slot] = c;
                }
                if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
                    if let Some(l) = mark.dev_len {
                        arena.len = l;
                        if let (Some(ord), Some(len_r)) = (
                            arena.len_dev.device().ordinal(),
                            arena
                                .len_dev
                                .storage()
                                .as_any()
                                .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                        ) {
                            if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                                let _ = rocm.write_i32_scalar(len_r, l as i32);
                            }
                        }
                    }
                    if let Some(app) = mark.pool_appended {
                        if let Some(pool) = arena.idx_pool.as_mut() {
                            pool.appended = app;
                        }
                    }
                }
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!("[qwen4-mtp-trunc] pos={pos} dropped an uncommitted draft row");
                }
            } else if advanced < self.depth {
                // Multi-step draft partially accepted: restore the exact draft-slot
                // state right after the `advanced` committed rows.
                if let Some(sm) = mark.steps.get(advanced - 1) {
                    state.qsa_keys[slot].truncate(sm.qsa_len);
                    state.kv_k[slot].truncate(sm.k_len);
                    state.kv_v[slot].truncate(sm.v_len);
                    if let Some(c) = sm.cache.clone() {
                        state.caches[slot] = c;
                    }
                    if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
                        if let Some(target_len) = sm.dev_len {
                            if target_len < arena.len {
                                arena.len = target_len;
                                if let (Some(ord), Some(len_r)) = (
                                    arena.len_dev.device().ordinal(),
                                    arena
                                        .len_dev
                                        .storage()
                                        .as_any()
                                        .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                                ) {
                                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                                        let _ = rocm.write_i32_scalar(len_r, target_len as i32);
                                    }
                                }
                            }
                        }
                        if let Some(target_app) = sm.pool_appended {
                            if let Some(pool) = arena.idx_pool.as_mut() {
                                if target_app < pool.appended {
                                    pool.appended = target_app;
                                }
                            }
                        }
                    }
                } else if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
                    if let Some(base_len) = mark.dev_len {
                        let target_len = (base_len + advanced).min(arena.len);
                        if target_len < arena.len {
                            arena.len = target_len;
                            if let (Some(ord), Some(len_r)) = (
                                arena.len_dev.device().ordinal(),
                                arena
                                    .len_dev
                                    .storage()
                                    .as_any()
                                    .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                            ) {
                                if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                                    let _ = rocm.write_i32_scalar(len_r, target_len as i32);
                                }
                            }
                        }
                    }
                    if let Some(base_app) = mark.pool_appended {
                        if let Some(pool) = arena.idx_pool.as_mut() {
                            let target_app = (base_app + advanced).min(pool.appended);
                            pool.appended = target_app;
                        }
                    }
                }
            }
        }
        let mut mark = DraftSlotMark {
            pos,
            qsa_len: state.qsa_keys[slot].len(),
            k_len: state.kv_k[slot].len(),
            v_len: state.kv_v[slot].len(),
            dev_len: state.dev_kv.get(slot).and_then(|a| a.as_ref()).map(|a| a.len),
            pool_appended: state
                .dev_kv
                .get(slot)
                .and_then(|a| a.as_ref())
                .and_then(|a| a.idx_pool.as_ref())
                .map(|p| p.appended),
            cache: Some(state.caches[slot].clone()),
            steps: Vec::new(),
        };

        let steps = self.depth.max(1);
        let mut drafts = Vec::with_capacity(steps);
        let mut cur_tok = next_id;
        let mut cur_wide = wide_last;
        let mut step_err: Option<Error> = None;
        if let Ok(mut c) = self.last_confidence.lock() {
            c.clear();
        }
        let min_conf = mtp_min_conf();
        for step in 0..steps {
            let embed = match self.base.embed_single_token(cur_tok) {
                Ok(e) => e,
                Err(e) => {
                    step_err = Some(e);
                    break;
                }
            };
            let draft = if graph_active {
                crate::qwen4exp_decode_graph::with_verify_gdn_role(
                    crate::qwen4exp_decode_graph::VerifyGdnRole::DraftStep,
                    || {
                        self.head.draft_step_graph(
                            &embed,
                            &cur_wide,
                            &[pos + step as u32],
                            &self.cfg,
                            &mut state.caches[slot],
                            state.device_caches.get_mut(slot),
                            Some(&mut state.decode_graph),
                            &mut state.qsa_keys[slot],
                            &mut state.kv_k[slot],
                            &mut state.kv_v[slot],
                            state.dev_kv.get_mut(slot),
                        )
                    },
                )
            } else {
                self.head.draft_step(
                    &embed,
                    &cur_wide,
                    &[pos + step as u32],
                    &self.cfg,
                    &mut state.caches[slot],
                    &mut state.qsa_keys[slot],
                    &mut state.kv_k[slot],
                    &mut state.kv_v[slot],
                    state.dev_kv.get_mut(slot),
                )
            };
            let (sample, multi) = match draft {
                Ok(pair) => pair,
                Err(e) => {
                    step_err = Some(e);
                    break;
                }
            };
            let draft_logits = match crate::draft_head::draft_head_logits(
                &sample,
                self.base.output_head(),
            ) {
                Some(l) => l,
                None => match self.base.lm_head_forward(&sample) {
                    Ok(l) => l,
                    Err(e) => {
                        step_err = Some(e);
                        break;
                    }
                },
            };
            // Tier 2: on ROCm with device argmax enabled, fuse argmax + top-1
            // confidence into ONE kernel launch and ONE 8-byte D2H round-trip.
            // On CPU / flag-off, keep the existing host-argmax + confidence path.
            let fused = !draft_logits.device().is_cpu()
                && matches!(draft_logits.device(), Device::Rocm(_))
                && crate::qwen4exp_flash_next::qwen4_device_argmax_enabled()
                && !matches!(
                    std::env::var("GRIM_MTP_FUSED_ARGMAX_CONF").ok().as_deref(),
                    Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
                );
            let (conf, draft_id) = if fused {
                match crate::qwen4exp_flash_next::argmax_and_conf_last_row_on_device(&draft_logits)
                {
                    Ok((id, c)) => (c, id),
                    Err(e) => {
                        step_err = Some(e);
                        break;
                    }
                }
            } else {
                let conf = match crate::qwen4exp_flash_next::top1_confidence_on_device(&draft_logits)
                {
                    Ok(c) => c,
                    Err(e) => {
                        step_err = Some(e);
                        break;
                    }
                };
                let row_len = draft_logits
                    .shape()
                    .dims()
                    .last()
                    .copied()
                    .unwrap_or(vocab);
                let draft_id = match draft_logits.to_vec_f32() {
                    Ok(logits) => argmax(&logits[logits.len().saturating_sub(row_len)..]) as u32,
                    Err(e) => {
                        step_err = Some(Error::Tensor(e));
                        break;
                    }
                };
                (conf, draft_id)
            };
            if step > 0 && conf < min_conf {
                // `draft_step` already appended a row: restore the pre-step
                // snapshot so no un-emitted row conditions later drafts and
                // `mark.steps` stays aligned with emitted tokens.
                let (qsa_len, k_len, v_len, dev_len, pool_appended, cache) =
                    match mark.steps.last() {
                        Some(sm) => (
                            sm.qsa_len,
                            sm.k_len,
                            sm.v_len,
                            sm.dev_len,
                            sm.pool_appended,
                            sm.cache.clone(),
                        ),
                        None => (
                            mark.qsa_len,
                            mark.k_len,
                            mark.v_len,
                            mark.dev_len,
                            mark.pool_appended,
                            mark.cache.clone(),
                        ),
                    };
                apply_draft_slot_snapshot(
                    &mut state, slot, qsa_len, k_len, v_len, dev_len, pool_appended, cache,
                );
                break;
            }
            if let Ok(mut c) = self.last_confidence.lock() {
                c.push(conf);
            }
            drafts.push(draft_id);
            mark.steps.push(DraftStepMark {
                qsa_len: state.qsa_keys[slot].len(),
                k_len: state.kv_k[slot].len(),
                v_len: state.kv_v[slot].len(),
                dev_len: state.dev_kv.get(slot).and_then(|a| a.as_ref()).map(|a| a.len),
                pool_appended: state
                    .dev_kv
                    .get(slot)
                    .and_then(|a| a.as_ref())
                    .and_then(|a| a.idx_pool.as_ref())
                    .map(|p| p.appended),
                cache: Some(state.caches[slot].clone()),
            });
            cur_tok = draft_id;
            cur_wide = multi;
        }
        state.draft_slot_mark = Some(mark);
        session.set_model_state(Box::new(state));
        if let Some(e) = step_err {
            return Err(e);
        }
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!("[qwen4-mtp-draft] pos={pos} next_id={next_id} drafts={drafts:?}");
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_mtp_gate_defaults_on_and_is_a_kill_switch() {
        assert!(flash_mtp_gate(None));
        assert!(flash_mtp_gate(Some("1")));
        assert!(flash_mtp_gate(Some("true")));
        assert!(!flash_mtp_gate(Some("0")));
        assert!(!flash_mtp_gate(Some("false")));
        assert!(!flash_mtp_gate(Some("off")));
        assert!(!flash_mtp_gate(Some("  OFF ")));
    }

    #[test]
    fn depth_defaults_to_two_and_is_capped_to_the_hard_max() {
        let expected = 2.min(crate::native_mtp::MTP_MAX_DRAFT_DEPTH);
        assert_eq!(qwen4_mtp_depth(8, true), expected);
        assert_eq!(qwen4_mtp_depth(1, true), expected);
        assert_eq!(qwen4_mtp_depth(0, true), 0);
    }

    #[test]
    fn depth_requires_flash_mtp() {
        assert_eq!(qwen4_mtp_depth(2, false), 0);
    }

    #[test]
    fn draft_slot_snapshot_restores_rejected_rows() {
        let slot = 2;
        let mut state = crate::qwen4exp_flash_next::Qwen38GdnSession::default();
        state.qsa_keys.resize(slot + 1, vec![1.0, 2.0, 3.0]);
        state.kv_k.resize(slot + 1, vec![4.0, 5.0, 6.0]);
        state.kv_v.resize(slot + 1, vec![7.0, 8.0, 9.0]);
        state.caches.resize(slot + 1, Default::default());
        apply_draft_slot_snapshot(
            &mut state,
            slot,
            2,
            1,
            1,
            None,
            None,
            Some(Default::default()),
        );
        assert_eq!(state.qsa_keys[slot], vec![1.0, 2.0]);
        assert_eq!(state.kv_k[slot], vec![4.0]);
        assert_eq!(state.kv_v[slot], vec![7.0]);
    }

    #[test]
    fn failed_prefill_seed_is_declined_and_counted() {
        let slot = 3;
        let mut state = crate::qwen4exp_flash_next::Qwen38GdnSession::default();
        state.kv_k.resize(slot + 1, vec![1.0, 2.0]);
        state.kv_v.resize(slot + 1, vec![3.0]);
        state.qsa_keys.resize(slot + 1, vec![4.0, 5.0, 6.0]);
        let before = QWEN4_PREFILL_DRAFT_DECLINES.load(std::sync::atomic::Ordering::Relaxed);
        let err = Error::Session("injected draft failure".into());
        decline_prefill_draft(&mut state, slot, &err);
        assert!(state.kv_k[slot].is_empty(), "partial draft K rows must not survive");
        assert!(state.kv_v[slot].is_empty(), "partial draft V rows must not survive");
        assert!(state.qsa_keys[slot].is_empty(), "partial QSA keys must not survive");
        assert_eq!(
            QWEN4_PREFILL_DRAFT_DECLINES.load(std::sync::atomic::Ordering::Relaxed),
            before + 1,
            "the decline must be counted"
        );
    }

    #[test]
    fn verify_captured_m_pads_m1_to_m2_and_accepts_m2_m3() {
        assert_eq!(qwen4_verify_captured_m(1).expect("M=1 pads to M=2"), 2);
        assert_eq!(qwen4_verify_captured_m(2).expect("M=2"), 2);
        assert_eq!(qwen4_verify_captured_m(3).expect("M=3"), 3);
        for bad in [0usize, 4, 8] {
            assert!(qwen4_verify_captured_m(bad).is_err(), "M={bad} must fail closed");
        }
    }

    #[test]
    fn verify_graph_slot_rejects_cpu_device_and_shape_change() {
        assert!(
            Qwen38GdnRollbackBuf::new(&Device::Cpu, 2, &[4, 3], &[2, 4, 4]).is_err(),
            "device tap buffers require a live ROCm device"
        );
        let mut slot: Option<Box<dyn std::any::Any + Send>> =
            Some(Box::new(Qwen4MtpVerifyGraph::new(2, 40)));
        assert_eq!(
            check_verify_graph_slot_shape(&mut slot, 2)
                .expect("M=2 slot matches M=2 window")
                .captured_m,
            2
        );
        let err = check_verify_graph_slot_shape(&mut slot, 3)
            .expect_err("M=2 slot must reject an M=3 window");
        assert!(
            err.to_string().contains("fixed at M=2"),
            "shape mismatch must be explicit: {err}"
        );
        let mut wrong_type: Option<Box<dyn std::any::Any + Send>> = Some(Box::new(7u32));
        assert!(
            check_verify_graph_slot_shape(&mut wrong_type, 2).is_err(),
            "unexpected slot type must fail closed"
        );
    }

    #[test]
    fn rollback_buf_commits_row_metadata_only_after_checkpoints() {
        let mut rb = Qwen38GdnRollbackBuf::for_host_metadata_test(2);
        assert_eq!(rb.rows_saved, 0);
        assert!(rb.row_metadata(0).is_err(), "no metadata before commit");
        let metadata = vec![
            (vec![1.0f32, 2.0], DraftSlotMark { pos: 11, qsa_len: 3, ..Default::default() }),
            (vec![3.0f32, 4.0], DraftSlotMark { pos: 12, qsa_len: 4, ..Default::default() }),
        ];
        rb.commit_window_metadata(metadata.clone())
            .expect("commit staged rows");
        assert_eq!(rb.rows_saved, 0, "host metadata alone must not mark checkpoints live");
        assert!(rb.row_metadata(0).is_err(), "no checkpoint rows are live yet");
        rb.commit_checkpoint_rows(2).expect("commit device checkpoint rows");
        assert_eq!(rb.rows_saved, 2);
        assert_eq!(rb.row_metadata(0).expect("row 0").0, &[1.0, 2.0]);
        assert_eq!(rb.row_metadata(1).expect("row 1").1.pos, 12);
        assert!(rb.row_metadata(2).is_err(), "uncaptured row must fail closed");
        assert!(
            rb.commit_window_metadata(vec![metadata[0].clone(); 3]).is_err(),
            "too many metadata rows must fail closed"
        );
        assert!(
            rb.commit_checkpoint_rows(3).is_err(),
            "checkpoint count above captured_m must fail closed"
        );
        assert_eq!(rb.rows_saved, 2, "a rejected commit must not advance rows_saved");
        rb.begin_window();
        assert_eq!(rb.rows_saved, 0, "a new window must discard stale checkpoint counts");
        assert!(rb.row_metadata(0).is_err(), "a new window must clear stale metadata");
    }

    /// Non-GPU proof of the F1 fix: drives the exact captured row/checkpoint
    /// programs produced by `VerifyGraphState::next_verify_gdn_plan` (the same
    /// plans consumed by `capture_or_replay_verify_gdn_step`'s HIP capture loop)
    /// over an M=3 verify window, using a deterministic order-sensitive
    /// recurrence in place of the GDN kernel. No fabricated checkpoint vectors.
    ///
    /// For M=3 with `accepted_count=1`, `verify_rollback_row(1, true) = Some(0)`
    /// must restore S1 (state after draft token 1), NOT S2 (state after the
    /// last draft step).
    #[test]
    fn verify_gdn_capture_program_m3_draft_rollback_restores_s1() {
        use crate::qwen4exp_decode_graph::{VerifyGdnPlan, VerifyGdnRole};
        let captured_m = 3usize;
        let draft_layer = 40usize;
        let mut state = crate::qwen4exp_decode_graph::VerifyGraphState::new(captured_m);
        state.set_draft_layer(draft_layer);
        state
            .stage_window_metadata(captured_m, &[], &DraftSlotMark::default())
            .expect("stage per-window metadata");

        // Order-sensitive scalar recurrence standing in for the device GDN step.
        let step_state = |s: f32, input: f32| 0.5 * s + input;
        // Draft slot inputs: 2 prefill-seed rows then 2 drafted-token rows.
        let draft_inputs = [10.0f32, 20.0, 100.0, 200.0];
        let mut live = 1.0f32; // pre-window draft state S0
        let mut checkpoints: Vec<Option<f32>> = vec![None; captured_m];
        let mut rows_saved = 0usize;
        let mut graph_slots = Vec::new();

        let mut run_program = |plan: &VerifyGdnPlan, live: &mut f32| {
            for &row in &plan.rows {
                *live = step_state(*live, draft_inputs[row.input_row]);
                if let Some(cp) = row.checkpoint_row {
                    checkpoints[cp] = Some(*live);
                    rows_saved = rows_saved.max(cp + 1);
                }
            }
            if let Some(rewind) = plan.rewind_row {
                *live = checkpoints[rewind].expect("rewind checkpoint exists");
            }
        };

        // Prefill draft seed: exactly captured_m - 1 real rows, no padding and
        // no draft-step checkpoint overwrites.
        let (k_seed, plan_seed) = state
            .next_verify_gdn_plan(0, draft_layer, VerifyGdnRole::PrefillSeed, 2)
            .expect("prefill seed program");
        assert_eq!(plan_seed.rows.len(), 2);
        assert!(plan_seed.rows.iter().all(|r| r.checkpoint_row.is_none()));
        assert_eq!(plan_seed.rewind_row, None);
        graph_slots.push(k_seed.verify_slot);
        run_program(&plan_seed, &mut live);

        // Draft step 0 records cumulative checkpoint row 0 = S1.
        let (k0, p0) = state
            .next_verify_gdn_plan(0, draft_layer, VerifyGdnRole::DraftStep, 1)
            .expect("draft step 0 program");
        assert_eq!(p0.rows.len(), 1);
        assert_eq!(p0.rows[0].checkpoint_row, Some(0));
        assert_eq!(p0.rewind_row, None);
        run_program(&p0, &mut live);
        let s1 = live;
        graph_slots.push(k0.verify_slot);

        // Draft step 1 records cumulative checkpoint row 1 = S2 (no overwrite
        // of row 0).
        let (k1, p1) = state
            .next_verify_gdn_plan(0, draft_layer, VerifyGdnRole::DraftStep, 1)
            .expect("draft step 1 program");
        assert_eq!(p1.rows.len(), 1);
        assert_eq!(p1.rows[0].checkpoint_row, Some(1));
        run_program(&p1, &mut live);
        let s2 = live;
        assert_ne!(s1, s2, "two drafted tokens must advance the draft slot");
        graph_slots.push(k1.verify_slot);
        assert_eq!(
            rows_saved,
            captured_m - 1,
            "cumulative checkpoint rows cover every draft step"
        );
        assert_eq!(
            graph_slots,
            vec![1, 2, 3],
            "prefill seed and each draft step need distinct HIP capture slots"
        );

        // M=3 accepted_count=1: restore S1, never S2.
        let rollback_row = verify_rollback_row(1, true).expect("S1 checkpoint row");
        assert_eq!(rollback_row, 0);
        assert_eq!(checkpoints[rollback_row], Some(s1));
        assert_ne!(
            checkpoints[rollback_row],
            Some(s2),
            "checkpoint row 0 must not hold state after the last draft step"
        );
        assert_eq!(verify_kv_row_advance(0, true, 3), 1, "M=3 zero accepts keep one draft-slot row");
        assert_eq!(verify_kv_row_advance(1, true, 3), 2, "M=3 one accepted draft");
        assert_eq!(verify_kv_row_advance(2, true, 3), 3, "M=3 two accepted drafts");
        assert_eq!(verify_kv_row_advance(0, true, 2), 0, "M=2 zero accepts keep zero draft-slot rows");
        assert_eq!(verify_rollback_row(0, true), None, "zero accepts keep pre-window S0");

        // Trunk layers still run captured_m rows with checkpoints 0..captured_m.
        let (_kt, pt) = state
            .next_verify_gdn_plan(0, 0, VerifyGdnRole::Trunk, 3)
            .expect("trunk program");
        assert_eq!(pt.rows.len(), captured_m);
        assert_eq!(
            pt.rows.iter().map(|r| r.checkpoint_row).collect::<Vec<_>>(),
            vec![Some(0), Some(1), Some(2)]
        );
        assert_eq!(verify_rollback_row(1, false), Some(1));
        assert_eq!(verify_kv_row_advance(1, false, 3), 2);
        let (_kt2, pt2) = state
            .next_verify_gdn_plan(0, 1, VerifyGdnRole::Trunk, 1)
            .expect("padded trunk program");
        assert_eq!(pt2.rows.len(), captured_m);
        assert_eq!(pt2.rewind_row, Some(0));
        // Wrong roles, shapes and exhausted draft steps fail closed.
        assert!(state.next_verify_gdn_plan(0, draft_layer, VerifyGdnRole::Trunk, 1).is_err());
        assert!(state.next_verify_gdn_plan(0, 0, VerifyGdnRole::DraftStep, 1).is_err());
        assert!(state.next_verify_gdn_plan(0, draft_layer, VerifyGdnRole::DraftStep, 1).is_err());
    }

    /// F2 fail-closed env gate: constant QSA tail staging is allowed only on
    /// the device-QSA pool path; host-QSA selection and host-mirror bounds
    /// checks must reject the verify graph.
    #[test]
    fn verify_graph_qsa_tail_gate_rejects_host_selection() {
        fn with_env<T>(k: &str, v: &str, f: impl FnOnce() -> T) -> T {
            temp_env::with_var(k, Some(v), f)
        }
        let gate = verify_graph_qsa_env_ok;
        // Opt-out of QSA (dense) is always safe: the host mirror never changes.
        assert!(with_env("GRIM_QWEN38_QSA", "0", gate));
        for (key, value, label) in [
            ("GRIM_QSA_HOST_FALLBACK", "1", "host fallback"),
            ("GRIM_QSA_DEVICE_GATHER", "0", "host gather"),
            ("GRIM_QSA_DEVICE_SELECT", "0", "host select"),
            ("GRIM_QSA_DEVICE_POOL", "0", "no device pool"),
            ("GRIM_QSA_BOUNDS_CHECK", "1", "host-mirror bounds check"),
        ] {
            let ok = with_env("GRIM_QWEN38_QSA", "1", || with_env(key, value, gate));
            assert!(!ok, "{label} must fail closed under verify graph");
        }
        // Default device-QSA environment allows the constant-tail staging.
        let defaults_ok = [
            ("GRIM_QSA_HOST_FALLBACK", "0"),
            ("GRIM_QSA_DEVICE_GATHER", "1"),
            ("GRIM_QSA_DEVICE_SELECT", "1"),
            ("GRIM_QSA_DEVICE_POOL", "1"),
        ]
        .into_iter()
        .fold(true, |acc, (k, v)| {
            acc && temp_env::with_var(k, Some(v), gate)
        });
        assert!(defaults_ok, "device-QSA pool path must be allowed");
    }

    /// Non-GPU proof of the per-layer QSA tail staging gate: every trigger that
    /// forces host selection (missing dev arena, missing K8V4 / scratch / pool,
    /// `GRIM_QSA_BOUNDS_CHECK`) or leaves the device pool unable to serve the
    /// captured window (capacity, contiguous `appended`) must fail closed.
    #[test]
    fn verify_graph_qsa_layer_gate_closes_arena_k8v4_pool_and_bounds_check() {
        let cfg = Qwen38FlashNextConfig::default();
        let gate = |arena, pool| verify_graph_qsa_layer_ok(3, true, arena, pool, &cfg, 2);
        let top_k = cfg.indexer_top_k;
        // Long-context window: selection actually runs, so pool + scratch are
        // required and host selection must fail closed.
        let long_arena = Some((top_k + 1, 4096usize, true, true, true));
        let long_pool = Some((top_k + 1, true));
        // Non-QSA layer has no indexer keys to advance.
        assert!(verify_graph_qsa_layer_ok(3, false, None, None, &cfg, 2).is_ok());
        // Missing dev arena / K8V4 / device-select scratch / indexer pool.
        assert!(gate(None, long_pool).is_err(), "missing device KV arena");
        assert!(gate(Some((top_k + 1, 4096, false, true, true)), long_pool).is_err(), "missing K8");
        assert!(gate(Some((top_k + 1, 4096, true, false, true)), long_pool).is_err(), "missing V4");
        assert!(gate(Some((top_k + 1, 4096, true, true, false)), long_pool).is_err(), "missing scratch");
        assert!(gate(long_arena, None).is_err(), "missing device indexer pool");
        // Pool cannot serve the window: geometry/capacity or lagging `appended`.
        assert!(gate(long_arena, Some((top_k + 1, false))).is_err(), "undersized pool capacity");
        assert!(gate(long_arena, Some((top_k, true))).is_err(), "non-contiguous pool");
        // Arena capacity cannot hold the captured window.
        assert!(gate(Some((4095, 4096, true, true, true)), long_pool).is_err(), "arena too small");
        let defaults_ok = [
            ("GRIM_QSA_HOST_FALLBACK", "0"),
            ("GRIM_QSA_DEVICE_GATHER", "1"),
            ("GRIM_QSA_DEVICE_SELECT", "1"),
            ("GRIM_QSA_DEVICE_POOL", "1"),
        ]
        .into_iter()
        .fold(Ok(()), |acc, (k, v)| {
            acc.and_then(|()| temp_env::with_var(k, Some(v), || gate(long_arena, long_pool)))
        });
        assert!(defaults_ok.is_ok(), "ready device-QSA pool must be allowed");
        let bounds_reject = temp_env::with_var("GRIM_QSA_BOUNDS_CHECK", Some("1"), || {
            gate(long_arena, long_pool)
        });
        assert!(bounds_reject.is_err(), "GRIM_QSA_BOUNDS_CHECK must fail closed per layer");

        // Short context: direct-dense K8V4 attention needs neither scratch nor
        // an indexer pool, and never appends to the host qsa_keys mirror.
        let short_arena = Some((24usize, 4096usize, true, true, false));
        assert!(gate(short_arena, None).is_ok(), "short-context direct dense must be allowed");
        assert!(gate(Some((24, 4096, false, true, false)), None).is_err(), "direct dense still needs K8");
        assert!(gate(Some((24, 4096, true, false, false)), None).is_err(), "direct dense still needs V4");
        assert!(temp_env::with_var("GRIM_QSA_BOUNDS_CHECK", Some("1"), || {
            gate(short_arena, None)
        })
        .is_err(), "host-mirror bounds check must still fail closed");
    }

    /// Host-side analogue of `mid_window_reject_restores_base_row_state`:
    /// M=3 verify where row 0 accepts and rows 1..2 reject must leave the draft
    /// slot lengths and QSA tail equal to the no-draft baseline after restore.
    #[test]
    fn mid_window_rollback_metadata_restores_base_row() {
        let slot = 2usize;
        let mut state = crate::qwen4exp_flash_next::Qwen38GdnSession::default();
        state.qsa_keys.resize(slot + 1, vec![1.0, 2.0]);
        state.kv_k.resize(slot + 1, vec![3.0, 4.0]);
        state.kv_v.resize(slot + 1, vec![5.0, 6.0]);
        state.caches.resize(slot + 1, Default::default());

        // Pre-window mark (before any draft row of this window).
        let base = DraftSlotMark {
            pos: 10,
            qsa_len: 2,
            k_len: 2,
            v_len: 2,
            dev_len: None,
            pool_appended: None,
            cache: Some(Default::default()),
            steps: Vec::new(),
        };
        // Three verify rows: row 0 accepts, rows 1 and 2 reject.
        let mut mark = base.clone();
        for r in 1..=3 {
            mark.steps.push(DraftStepMark {
                qsa_len: 2 + r,
                k_len: 2 + r,
                v_len: 2 + r,
                dev_len: None,
                pool_appended: None,
                cache: Some(Default::default()),
            });
        }
        // Simulate the whole M=3 window having appended its rows.
        state.qsa_keys[slot].extend([7.0, 8.0, 9.0]);
        state.kv_k[slot].extend([7.0, 8.0, 9.0]);
        state.kv_v[slot].extend([7.0, 8.0, 9.0]);

        // Restore to `accepted_count = 0` (row 0's checkpoint).
        let sm = mark.steps.first().expect("row 0 step mark");
        apply_draft_slot_snapshot(
            &mut state,
            slot,
            sm.qsa_len,
            sm.k_len,
            sm.v_len,
            sm.dev_len,
            sm.pool_appended,
            sm.cache.clone(),
        );
        assert_eq!(state.qsa_keys[slot], vec![1.0, 2.0, 7.0]);
        assert_eq!(state.kv_k[slot], vec![3.0, 4.0, 7.0]);
        assert_eq!(state.kv_v[slot], vec![5.0, 6.0, 7.0]);
        assert_eq!(
            state.qsa_keys[slot].len(),
            base.qsa_len + 1,
            "only the accepted base row survives"
        );
        // QSA tail ring bytes must match the no-draft row-0 baseline bitwise.
        assert_eq!(
            state.qsa_keys[slot][..2].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            vec![1.0f32.to_bits(), 2.0f32.to_bits()]
        );
    }

    #[test]
    fn eh_proj_q80_roundtrip_and_mutant_check() {
        let h = 64usize;
        let w: Vec<f32> = (0..h * h)
            .map(|i| (((i * 37) % 97) as f32 - 48.0) / 100.0)
            .collect();
        let x: Vec<f32> = (0..h)
            .map(|i| (((i * 19) % 53) as f32 - 26.0) / 50.0)
            .collect();
        let q8 = grim_quant::quant_q80(&w).expect("quant_q80");
        let w_deq = grim_quant::dequant_q80(&q8, h * h).expect("dequant_q80");

        let matvec = |mat: &[f32]| -> Vec<f32> {
            (0..h)
                .map(|r| (0..h).map(|c| mat[r * h + c] * x[c]).sum())
                .collect()
        };
        let y_f32 = matvec(&w);
        let y_q8 = matvec(&w_deq);
        let max_err = y_f32
            .iter()
            .zip(&y_q8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let sq_err: f32 = y_f32.iter().zip(&y_q8).map(|(a, b)| (a - b) * (a - b)).sum();
        let sq_ref: f32 = y_f32.iter().map(|a| a * a).sum();
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        assert!(
            max_err < 1e-2 && rel_l2 < 1e-2,
            "Q8_0 eh_proj error too high: max_err={max_err} rel_l2={rel_l2}"
        );

        // Negative-control mutant: zero one row of w_deq and prove error jumps.
        let mut w_mut = w_deq.clone();
        w_mut[..h].fill(0.0);
        let y_mut = matvec(&w_mut);
        let mut_err = (y_f32[0] - y_mut[0]).abs();
        assert!(
            mut_err > max_err * 5.0,
            "mutant not caught: mut_err={mut_err} max_err={max_err}"
        );
    }
}
