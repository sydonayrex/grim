//! Generic Decode Graph Capture & Replay trait for ROCm CausalLM models.
//!
//! Provides `DecodeGraphModel` trait, standardizing decode-step HIP graph recording,
//! KV seeding, and replay across architectures (LFM2, Llama, and derivatives).
use grim_backend_rocm::scythe_task_descriptors::UploadDescriptor;

use std::sync::Arc;

use grim_backend_rocm::RocmStorage;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::decode_graph_buffers::{
    BoundaryExtra, ConvDeviceSeed, ConvRingSeed, DecodeGraph, DecodeGraphBuffers, EagerKdaSource, EagerKvSource,
    check_layer_topology, decode_graph_enabled, launch_attention, launch_qkv_gemv,
};
use grim_core::error::Result;
use grim_nn::NormKind;
use grim_tensor::backend::ElementwiseOps;
use grim_tensor::{BackendStorage, CoreTensorOps, Device, MemoryOps, RopeConfig, Shape};

use crate::block::LlamaBlock;
use crate::chameleon::{Chameleon, ChameleonBlock};
use crate::deepseek2::DeepSeek2;
use crate::deepseek4::DeepSeek4;
use crate::deepseek32::DeepSeek32;
/// Deduplicate device ordinals preserving first-seen order, optionally appending `extra`.
#[inline]
fn dedup_ords(src: &[usize], extra: Option<usize>) -> Vec<usize> {
    let mut out = Vec::new();
    for &ord in src {
        if !out.contains(&ord) {
            out.push(ord);
        }
    }
    if let Some(e) = extra {
        if !out.contains(&e) {
            out.push(e);
        }
    }
    out
}

// Per-process env latches: these flags were re-read via std::env::var on every
// decode step (several sites on the per-token path). Env is not mutated at
// runtime by the engine, so read once.
std::thread_local! {
    static QWEN35_PENDING_ADOPTED_KV: std::cell::RefCell<
        Option<Vec<Option<(grim_backend_rocm::RocmStorage, grim_backend_rocm::RocmStorage)>>>,
    > = const { std::cell::RefCell::new(None) };
}

fn decode_graph_m2_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        !matches!(
            std::env::var("GRIM_DECODE_GRAPH_M2").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        )
    })
}
fn mtp_pre_norm_h_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("GRIM_MTP_PRE_NORM_H").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    })
}

/// Advance the host KV cursor of a decode graph by `rows` replayed rows.
///
/// Contract X2: the one place that bumps `buffers.current_pos` after a replay
/// (a plain M=1 step passes 1, a verify window passes the accepted count).
/// Wrapping matches the manual `current_pos.wrapping_add(1)` sites it
/// replaces: the capped arena lets the cursor outgrow `max_ctx` by design, and
/// the next window re-seeds it from the session position.
pub fn advance_graph_cursor(g: &mut grim_backend_rocm::FullDecodeGraph, rows: usize) {
    debug_assert!(
        rows <= u32::MAX as usize,
        "graph cursor advance of {rows} rows overflows u32"
    );
    g.buffers.current_pos = g.buffers.current_pos.wrapping_add(rows as u32);
}

/// One-shot breadcrumb for a discarded WARMUP result.
///
/// Warmup forwards run on every capture (and every new batch size), so a
/// failure must neither vanish nor spam: log the first failure per `what` and
/// stay quiet after. The checked capture that follows is the authority on
/// whether the graph is usable.
fn warmup_failed_once(what: &str, err: &grim_core::error::Error) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(Vec::new()));
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    if seen.iter().any(|s| s.as_str() == what) {
        return;
    }
    seen.push(what.to_string());
    eprintln!("[decode-graph] warmup {what} failed (logged once): {err}");
}

use crate::gemma2::{Gemma2, Gemma2Block};
use crate::glm4_moe_lite::Glm4MoeLite;
use crate::granite_moe_hybrid::GraniteMoeHybrid;
use crate::hyv3::HyV3;
use crate::minimax_m3::MiniMaxM3;
use crate::model::Llama;
use crate::qwen35::{Qwen35, Qwen35Block, Qwen35LayerCache};

type Dev = grim_backend_rocm::RocmDevice;
type Storage = dyn grim_tensor::BackendStorage;

/// Common trait for models that support single-step or batched decode HIP graph capture and replay.
pub trait DecodeGraphModel: Send + Sync {
    /// Report layer split across ROCm devices (e.g. `(layers_on_dev0, layers_on_dev1)`).
    fn layer_devices_split(&self) -> Option<(usize, usize)> {
        None
    }

    /// Debug: zero the per-application graph debug bank (`GRIM_INKLING2_GRAPH_DBG`).
    fn dbg_clear_graph_bank(&self, _ord: usize) -> Result<()> {
        Ok(())
    }

    /// Debug: read back the per-application graph debug bank (`GRIM_INKLING2_GRAPH_DBG`),
    /// synchronized before D2H copy.
    fn dbg_read_graph_bank(&self, _ord: usize) -> Option<Vec<f32>> {
        None
    }

    /// Allocate or retrieve a fixed decode buffer pool for this model.
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph>;

    /// Track 2: Prepare zero-copy adoption of pre-sized eager Q8_1 KV arenas
    /// before `get_or_create_decode_graph` allocates buffers (returns per-layer
    /// adopted mask). Default: no-op (copy-seed path).
    fn prepare_zero_copy_kv_adopt(
        &self,
        _session: &mut dyn grim_core::session::SessionT,
        _kv_cap: usize,
    ) -> (Vec<bool>, usize) {
        (Vec::new(), 0)
    }

    /// Snapshot row 0 (attention sink) of adopted KV arenas before warmup capture.
    fn snapshot_adopted_kv_row0(
        &self,
        _g: &DecodeGraph,
        _adopted_mask: &[bool],
    ) -> Vec<(usize, Vec<u8>, Vec<u8>)> {
        Vec::new()
    }

    /// Restore row 0 (attention sink) of adopted KV arenas after capture.
    fn restore_adopted_kv_row0(
        &self,
        _g: &mut DecodeGraph,
        _saved: &[(usize, Vec<u8>, Vec<u8>)],
        _valid_rows: u32,
    ) {
    }

    /// Lossless fallback: if graph capture/seeding fails after zero-copy KV adoption,
    /// restore row 0 and move the adopted KV arenas back into `session` so eager
    /// decode continues with intact prompt KV.
    fn return_adopted_kv_to_session(
        &self,
        _g: DecodeGraph,
        _session: &mut dyn grim_core::session::SessionT,
        _adopted_mask: &[bool],
        _saved_row0: &[(usize, Vec<u8>, Vec<u8>)],
    ) {
    }

    /// Lossless fallback: if `get_or_create_decode_graph` itself returns `Err`,
    /// return any unconsumed pending adopted KV arenas back into `session`.
    fn return_pending_adopted_kv_to_session(
        &self,
        _session: &mut dyn grim_core::session::SessionT,
    ) {
    }

    /// Populate the decode-only u4-lane weight memo for every K-quant linear
    /// in the model.
    ///
    /// Pure preparation: it reads no session state and writes none, and the
    /// weights it converts are read-only, so it may run on a background thread
    /// while prefill drives the SAME weights through their packed route. The
    /// first decode step would otherwise pay this on the critical path —
    /// measured 3.5 s for the Qwen3.5-9B (201 tensors: D2H of the packed
    /// weight for the cache key, the on-disk lane read, then the H2D upload).
    fn prewarm_lane_weights(&self) -> Result<()> {
        Ok(())
    }

    /// Record a decode step (single token) into the provided DecodeGraph bracket.
    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()>;

    /// Replay an instantiated decode graph with the given token ID.
    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()>;

    /// Record a 2-token (`m = 2`) decode step into the provided DecodeGraph bracket.
    fn forward_capture_m2(&self, graph: &mut DecodeGraph, tokens: [u32; 2]) -> Result<()> {
        let _ = (graph, tokens);
        Err(grim_core::error::Error::Unimplemented(
            "model does not support m=2 DecodeGraph capture".into(),
        ))
    }

    /// Replay an instantiated 2-token (`m = 2`) decode graph.
    fn forward_replay_m2(&self, graph: &mut DecodeGraph, tokens: [u32; 2]) -> Result<()> {
        let _ = (graph, tokens);
        Err(grim_core::error::Error::Unimplemented(
            "model does not support m=2 DecodeGraph replay".into(),
        ))
    }

    /// Record an N-token decode step (MTP verify batch: anchor + N-1 drafts)
    /// into the provided DecodeGraph bracket. The graph must have been created
    /// with `batch = tokens.len()`.
    fn forward_capture_mn(&self, graph: &mut DecodeGraph, tokens: &[u32]) -> Result<()> {
        let _ = (graph, tokens);
        Err(grim_core::error::Error::Unimplemented(
            "model does not support m=n DecodeGraph capture".into(),
        ))
    }

    /// Replay an instantiated N-token decode graph with the given token ids.
    fn forward_replay_mn(&self, graph: &mut DecodeGraph, tokens: &[u32]) -> Result<()> {
        let _ = (graph, tokens);
        Err(grim_core::error::Error::Unimplemented(
            "model does not support m=n DecodeGraph replay".into(),
        ))
    }
    /// Replay WITHOUT the pre-launch device fence and WITHOUT the trailing
    /// device synchronize (chained-MTP path, `GRIM_MTP_DRAFT_CHAIN=1`).
    /// Contract: the caller has staged every input write on each device's
    /// default stream; `forward_replay_q` event-orders those writes with the
    /// segment launch streams BEFORE replay, and the caller must not consume
    /// outputs until a later stream-ordered barrier (verify argmax D2H).
    /// Replay WITHOUT the pre-launch device fence and WITHOUT the trailing
    /// device synchronize (chained-MTP path, `GRIM_MTP_DRAFT_CHAIN=1`).
    fn forward_replay_nosync(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        let _ = (graph, token_id);
        Err(grim_core::error::Error::Unimplemented(
            "model does not support nosync replay".into(),
        ))
    }

    /// M2: interpret the PUBLISHED task graph for one decode step.
    ///
    /// Walks `graph.buffers.emitted_task_graph` in dependency order
    /// (`task_graph_exec::execute`) and dispatches each node through this
    /// model's EXISTING launchers — the compatibility oracle of plan task M2:
    /// "IR execution == graph replay, for any model", available before any new
    /// kernel exists. The FALLBACK contract lives here: a node whose opcode
    /// this model cannot dispatch individually runs through the model's
    /// ordinary launcher path for that stage rather than erroring, so one
    /// exotic op costs a model its megakernel only on that node.
    ///
    /// Default: `Unimplemented` — a model without an interpreter still
    /// captures and replays; only the IR-execution oracle is unavailable.
    fn forward_interpret_ir(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        let _ = (graph, token_id);
        Err(grim_core::error::Error::Unimplemented(
            "model has no task-graph interpreter (forward_interpret_ir)".into(),
        ))
    }

    /// M4: interpret the published IR with its GEMM nodes routed to the
    /// persistent task ring instead of their launchers.
    ///
    /// `ring` is the caller's REUSABLE context ([`TaskRingContext`]): the
    /// descriptors are staged once, so the context outlives a single step and the
    /// steady-state step performs no upload. Every node that is NOT an
    /// executable GEMM goes through its ordinary launcher exactly as
    /// [`Self::forward_interpret_ir`] does, which is the fallback contract the
    /// conversion relies on.
    ///
    /// Default: `Unimplemented` — M4 converts one opcode at a time, so a model
    /// without this method is simply not ring-converted yet.
    fn forward_interpret_ir_ring(
        &self,
        graph: &mut DecodeGraph,
        token_id: u32,
        ring: &mut grim_backend_rocm::kernels::task_ring::TaskRingContext,
    ) -> Result<()> {
        let _ = (graph, token_id, ring);
        Err(grim_core::error::Error::Unimplemented(
            "model has no task-graph ring interpreter (forward_interpret_ir_ring)".into(),
        ))
    }

    /// The shared IR walk behind the two entry points above.
    ///
    /// `ring = None` is the M2 route: GEMM nodes are served by the block
    /// launchers (ATTENTION's dispatch) and the head stage. `Some` routes each
    /// GEMM node to the persistent wave instead — ONE launch for the whole set.
    ///
    /// Declared on the trait (default `Unimplemented`) rather than as an
    /// inherent method so every model's interpreter shares ONE walk: the two
    /// entry points cannot drift apart, and a model that has not converted to
    /// the ring still gets the M2 walk for free.
    fn interpret_ir(
        &self,
        graph: &mut DecodeGraph,
        token_id: u32,
        ring: Option<&mut grim_backend_rocm::kernels::task_ring::TaskRingContext>,
    ) -> Result<()> {
        let _ = (graph, token_id, ring);
        Err(grim_core::error::Error::Unimplemented(
            "model has no task-graph IR walk (interpret_ir)".into(),
        ))
    }

    /// Attach pre-allocated `DecodeGraphBuffers` to an eager session before prefill
    /// so prefill writes KV/state directly into the graph arenas (zero-copy handoff).
    fn attach_decode_graph_arenas(
        &self,
        _session: &mut dyn grim_core::session::SessionT,
        _buffers: &grim_backend_rocm::DecodeGraphBuffers,
    ) -> Result<()> {
        Ok(())
    }

    /// Export eager device KV arenas for prefill KV seeding into the graph pool.
    fn eager_kv_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
        valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>>;

    /// True when the model seeds its own KV / recurrent state while adopting
    /// the session (`attach_decode_graph_arenas`) — slot-based models move
    /// their arenas across devices themselves, so the driver must not demand
    /// `eager_kv_seed_sources`.
    fn kv_seeding_is_model_internal(&self) -> bool {
        false
    }

    /// Export eager device KDA states for recurrent state seeding.
    fn eager_kda_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
    ) -> Result<Vec<Option<EagerKdaSource<'a>>>> {
        Ok(Vec::new())
    }

    /// Host conv-ring snapshots for recurrent-layer seeding (default: no
    /// conv layers). Indexed by layer; `None` for attention layers. Borrowed
    /// from the session state — must outlive the seed H2D copy.
    fn eager_conv_seed_rings<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
    ) -> Result<Vec<Option<ConvRingSeed<'a>>>> {
        Ok(Vec::new())
    }

    /// Device conv rings for recurrent-layer seeding: when the eager prefill
    /// ran the D2D conv, the LIVE ring is `conv_state_dev` and the host mirror
    /// is stale — seeding from the mirror uploads zeros. Indexed by layer;
    /// non-empty return means "seed rings D2D from these" and the host-ring
    /// seed is skipped. Default: empty (host-ring seeding).
    fn eager_conv_device_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
    ) -> Result<Vec<Option<ConvDeviceSeed<'a>>>> {
        Ok(Vec::new())
    }
}

// ─── Helpers for Graph Recording ──────────────────────────────────────────

fn dev_for_llama(llama: &Llama) -> Result<Arc<Dev>> {
    match &llama.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

/// Refuse graph capture when the KV arena's format has no DEVICE-TOTAL
/// append + attention pair.
///
/// Asked of the resolved FORMAT, not of an env spelling list. The list this
/// replaced had to be extended for every new format, and it answered a
/// different question from the one that matters: K2V4 has EAGER kernels and no
/// capturable pair, so `has_device_kernels` is true while `graph_kernel_pair`
/// is false. Getting that wrong is silent — capture succeeds, and the 8-bit
/// kernels read 4-codes-per-byte keys as if each byte were one code.
fn refuse_uncapturable_kv_arena(device: &Device) -> Result<()> {
    use grim_backend_rocm::KvArenaFormat as F;
    let fmt = crate::qwen35::kv_arena_format_qwen(device);
    if fmt.graph_kernel_pair() || matches!(fmt, F::F32 | F::F16) {
        return Ok(());
    }
    Err(grim_core::error::Error::Backend(format!(
        "decode graph: {fmt:?} has no device-total append/attend kernel pair \
         (eager fallback)"
    )))
}

pub(crate) fn rocm_storage(t: &grim_tensor::Tensor) -> Result<&grim_backend_rocm::RocmStorage> {
    dst_downcast(t.storage().as_ref())
}

fn dst_downcast(dst: &dyn grim_tensor::BackendStorage) -> Result<&grim_backend_rocm::RocmStorage> {
    dst.as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("need RocmStorage".into()))
}

/// Prism rotated-domain runtime (plans/PLAN-prism-hadamard-bonsai.md Task 4;
/// fork reference llama-model.cpp:2090-2262 + llama-graph.cpp:1684-1712).
///
/// Every linear whose weight is listed in `prism.hadamard.weight_names` is
/// stored FOLDED: `W_f = W·D·H`. Since H·H = D·D = I, the runtime recovers
/// `W·x = W_f·(H·(D·x))` — apply the sign vector, then the FWHT, to the
/// linear's INPUT, and run the (unchanged) GEMV against the folded weights.
/// `None` (no metadata) ⇒ zero behavioral change for every other model.
pub struct HadamardPlan {
    pub block_size: u32,
    pub gdn_v_grouped: bool,
    /// GGUF name -> entry. Keyed by FULL name ("blk.3.attn_q.weight").
    pub folded: std::collections::HashSet<String>,
    /// Full input dim -> sign vector (the fork's `hdmd.sign_data`).
    pub signs: std::collections::HashMap<usize, std::vec::Vec<i32>>,
    /// GDN perm for `.ssm_out.` tensors (llama-model.cpp:2408-2413 +
    /// llama-model.h:692-701): reshapes activations `[perm_hd, perm_nk, perm_rep]`
    /// to `[perm_hd, perm_rep, perm_nk]` BEFORE signs and rotation.
    /// Derived from `set_gdn_v_perm(n_in, ssm_dt_rank, ssm_n_group)`:
    /// perm_hd = n_in / n_v, perm_nk = n_k, perm_rep = n_v / n_k.
    /// Bonsai (n_in=6144, n_v=ssm_dt_rank=48, n_k=ssm_n_group=16):
    /// [hd=128, nk=16, rep=3] -> [hd=128, rep=3, nk=16].
    pub ssm_perm: Option<(usize, usize, usize)>,
    /// Inverse-side weight names (after-lookup transform, REVERSED order:
    /// FWHT first, then signs — models/qwen35.cpp:750-754).
    pub inverse: std::collections::HashSet<String>,
}

impl HadamardPlan {
    /// Build from GGUF metadata + tensor names. Transcribes the fork's
    /// whitelists (llama-model.cpp:2167-2238): only verified archs and
    /// foldable weight kinds may be listed; lookups are exact.
    /// Input fields mirror the parser output (grim-format is a dev-dep of
    /// this crate, so the plan takes decomposed fields, not the parser type).
    pub fn from_names(
        block_size: u32,
        sign_widths: &[i32],
        sign_values: &[i32],
        weight_names: &[String],
        inverse_weight_names: &[String],
        gdn_v_grouped: bool,
        arch: &str,
        arch_verified: bool,
        tensor_names: &std::collections::HashSet<String>,
    ) -> Result<Self> {
        const ALLOWED_ARCHS: &[&str] = &[
            "llama",
            "qwen3",
            "qwen3moe",
            "qwen35",
            "qwen35moe",
            "qwen3next",
            "dspark",
            "gemma4",
        ];
        if !ALLOWED_ARCHS.contains(&arch) || !arch_verified {
            return Err(grim_core::error::Error::Config(format!(
                "prism.hadamard: arch '{arch}' is not verified to apply the activation transform to all folded weights"
            )));
        }
        // Foldable weight kinds (llama-model.cpp:2173-2191), matched after
        // the `blk.<n>.` prefix; output head goes through the same graph path.
        const FOLDABLE: &[&str] = &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_qkv.weight",
            "attn_gate.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "ffn_gate_up_exps.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ssm_out.weight",
            "nextn.draft_head.weight",
        ];
        let is_foldable = |name: &str| -> bool {
            if name == "output.weight" {
                return true;
            }
            let Some(rest) = name.strip_prefix("blk.") else {
                return false;
            };
            let pos = rest
                .find('.')
                .filter(|p| *p > 0 && rest[..*p].chars().all(|c| c.is_ascii_digit()));
            let Some(pos) = pos else { return false };
            let tail = &rest[pos + 1..];
            FOLDABLE.iter().any(|&k| tail == k)
        };
        let mut folded = std::collections::HashSet::new();
        let mut signs = std::collections::HashMap::new();
        for name in weight_names {
            if !is_foldable(name.as_str()) {
                return Err(grim_core::error::Error::Config(format!(
                    "prism.hadamard: weight '{name}' is not on a verified Hadamard-aware matmul path"
                )));
            }
            if !folded.insert(name.clone()) {
                return Err(grim_core::error::Error::Config(format!(
                    "duplicate prism.hadamard weight: {name}"
                )));
            }
            if !tensor_names.contains(name) {
                return Err(grim_core::error::Error::Config(format!(
                    "prism.hadamard weight not found: {name}"
                )));
            }
        }
        let mut inverse = std::collections::HashSet::new();
        for name in inverse_weight_names {
            // The graph applies the inverse only after the token-embedding
            // lookup; anything else is unverified (llama-model.cpp:2227-2237).
            if name != "token_embd.weight" {
                return Err(grim_core::error::Error::Config(format!(
                    "prism.hadamard: weight '{name}' is not a verified inverse-after-lookup table"
                )));
            }
            if !inverse.insert(name.clone()) {
                return Err(grim_core::error::Error::Config(format!(
                    "duplicate prism.hadamard inverse weight: {name}"
                )));
            }
        }
        // Sign vectors must cover every distinct folded input dim; a tensor
        // whose width has no group is a hard error, never a silent skip
        // (llama-model.cpp:2395-2396).
        for w in sign_widths {
            let w = *w as usize;
            if w % block_size as usize != 0 {
                return Err(grim_core::error::Error::Config(format!(
                    "invalid prism.hadamard sign width: {w}"
                )));
            }
            let mut off = 0usize;
            for &sw in sign_widths {
                if sw as usize == w {
                    let v = &sign_values[off..off + w];
                    signs.insert(w, v.to_vec());
                    break;
                }
                off += sw as usize;
            }
        }
        let ssm_perm = if gdn_v_grouped {
            // n_in is ssm_out's input dim; n_v = ssm_dt_rank, n_k = ssm_n_group —
            // resolved by the caller via thread_hparams; store them raw here.
            None
        } else {
            None
        };
        Ok(Self {
            block_size,
            gdn_v_grouped,
            folded,
            signs,
            ssm_perm,
            inverse,
        })
    }
}
thread_local! {
    static CURRENT_HADAMARD: std::cell::Cell<*const HadamardPlan> =
        const { std::cell::Cell::new(std::ptr::null()) };
}
pub fn set_current_hadamard_plan(plan: Option<&HadamardPlan>) {
    CURRENT_HADAMARD.with(|c| {
        c.set(plan.map_or(std::ptr::null(), |p| p as *const _));
    });
}
pub fn current_hadamard_plan() -> Option<&'static HadamardPlan> {
    CURRENT_HADAMARD.with(|c| {
        let p = c.get();
        if p.is_null() {
            None
        } else {
            Some(unsafe { &*p })
        }
    })
}

/// Process-wide scratch storage for Hadamard transforms (stable address across
/// capture replays). One buffer per distinct size, never freed, so a transform
/// always gets a storage whose shape matches its data exactly (reusing a
/// larger buffer would make `linear_decode_into` misread K).
static HADAMARD_SCRATCHES: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<(usize, usize), usize>>,
> = std::sync::LazyLock::new(|| {
    std::sync::Mutex::new(std::collections::HashMap::new())
});

pub fn hadamard_scratch_ensure(
    dev: &Dev,
    need: usize,
) -> Result<&'static grim_backend_rocm::RocmStorage> {
    let need = need.max(1);
    let key = (dev.ordinal(), need);
    let mut guard = HADAMARD_SCRATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ptr) = guard.get(&key).copied() {
        drop(guard);
        return Ok(unsafe { &*(ptr as *const grim_backend_rocm::RocmStorage) });
    }
    let s = grim_backend_rocm::RocmStorage::alloc_gpu(
        &grim_tensor::Shape::new(vec![need]),
        grim_tensor::DType {
            arith: grim_tensor::ArithType::F32,
            storage: grim_tensor::dtype::Storage::Native,
        },
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
    let ptr = Box::into_raw(Box::new(s));
    guard.insert(key, ptr as usize);
    drop(guard);
    Ok(unsafe { &*ptr })
}

/// Signs+FWHT prologue for a Hadamard-folded linear (Task 4).
///
/// Emits `x' = mul(x, signs)`, then `y = FWHT(x')` into `fwht_out`, so the
/// caller runs the folded GEMV against `fwht_out`. Returns zeros-cost pass-
/// through (no launches) when `signs` is `None` and `fwht` is identity —
/// callers gate on the plan, so plain models pay nothing.
///
/// Order matches the fork: signs BEFORE the transform
/// (llama-graph.cpp:1705-1710 `ggml_mul(x, signs)` then
/// `llama_mul_mat_hadamard`). `rows` = activation rows (batch).
/// `block` = the FWHT width (plan.block_size; 1024 for Bonsai).
/// mul_tmp must be DISTINCT from `x` — normed activations are shared by
/// several linears (q/k/v) and one folded consumer must not clobber the row
/// for the next consumer.
#[allow(dead_code)]
fn hadamard_prologue(
    dev: &Dev,
    x: &dyn BackendStorage,
    signs: Option<&grim_backend_rocm::RocmStorage>,
    mul_tmp: &grim_backend_rocm::RocmStorage,
    fwht_out: &grim_backend_rocm::RocmStorage,
    block: u32,
    rows: usize,
) -> Result<()> {
    let src: &dyn BackendStorage = match signs {
        Some(sg) => {
            dev.mul_into(x, sg, mul_tmp)?;
            mul_tmp
        }
        None => x,
    };
    let src_rocm = src.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(
        || grim_core::error::Error::Backend("hadamard_prologue: need RocmStorage".into()),
    )?;
    grim_backend_rocm::launch_fwht_signed(dev, src_rocm, fwht_out, None, block, rows)?;
    Ok(())
}

/// Upload-once host sign vector (the fork materializes one
/// `prism.hadamard.signs.%u` device tensor per width,
/// llama-model.cpp:2399-2420). Cached process-wide per (device, width).
#[allow(dead_code)]
fn hadamard_signs_rocm(
    dev: &Dev,
    signs: &[i32],
    width: usize,
) -> Result<Arc<grim_backend_rocm::RocmStorage>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(u64, usize), Arc<grim_backend_rocm::RocmStorage>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (dev.ordinal() as u64, width);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = guard.get(&key) {
        return Ok(Arc::clone(s));
    }
    let s = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::new(vec![width]),
        grim_tensor::DType {
            arith: grim_tensor::ArithType::F32,
            storage: grim_tensor::dtype::Storage::Native,
        },
        &dev.allocator_handle(),
        dev.ordinal(),
    )?;
    // H2D the sign vector once (device-f32 bytes of ±1.0).
    let f32v: Vec<f32> = signs.iter().map(|&x| x as f32).collect();
    dev.write_f32_into(&s, &f32v).map_err(|e| {
        grim_core::error::Error::Backend(e.to_string())
    })?;
    guard.insert(key, Arc::new(s));
    Ok(Arc::clone(guard.get(&key).unwrap()))
}

/// Folded-GGUF-name -> frozen-vector proof: Bonsai-27B's GGUF carries tensors
/// named `blk.3.attn_qkv.weight` while grim's in-memory layers expose them as
/// SEPARATE `wq/wk/wv` Linears from `Linear::load f`... no wait — qwen35.rs
/// loads `attn_qkv` fused and splits it into wq/wk/wv at load (attn_qkv:
/// Option<Linear>). The FOLDED names in metadata (`blk.N.attn_qkv.weight`,
/// `blk.N.attn_q.weight`, ...) therefore match grim's STORAGE, not the
/// runtime split: each split slice inherits the folded name `blk.N.attn_q.weight`
/// etc. for provenance only. This module's fold lookup is by FULL tensor name
/// for provenance; the runtime decision is by (layer, split-kind) at the
/// linear call sites via `HadamardPlan::linear_folded`.
///
/// Maps (layer, linear role) -> whether the linear's GGUF tensor is listed
/// in the folded set. Role names are the decode-graph `what` strings for the
/// split projections, and the suffixes for fused names.

impl HadamardPlan {
    /// Folded lookup used at every decode-graph linear site.
    /// `what` = the decode-graph linear label ("attn_q", "ffn.gate",
    /// "kda.attn_qkv", "output", ...); layer = block index.
    /// Convenience constructor from a parsed PrismHadamardMeta (Task 4 interface).
    pub fn from_meta(
        meta: &grim_format::prism_hadamard::PrismHadamardMeta,
        tensor_names: &std::collections::HashSet<String>,
        ssm_dt_rank: u32,
        ssm_n_group: u32,
    ) -> Result<Self> {
        let mut plan = Self::from_names(
            meta.block_size,
            &meta.sign_widths,
            &meta.sign_values,
            &meta.weight_names,
            &meta.inverse_weight_names,
            meta.gdn_v_grouped,
            "qwen35",
            true,
            tensor_names,
        )?;
        if meta.gdn_v_grouped {
            // Derive n_in = the sign width divisible by ssm_dt_rank.
            let n_in = meta
                .sign_widths
                .iter()
                .copied()
                .map(|w| w as usize)
                .find(|&w| ssm_dt_rank > 0 && w % ssm_dt_rank as usize == 0)
                .unwrap_or(0);
            let n_v = ssm_dt_rank as usize;
            let n_k = ssm_n_group as usize;
            if n_k > 0 && n_v % n_k == 0 && n_in > 0 && n_in % n_v == 0 {
                plan.ssm_perm = Some((n_in / n_v, n_k, n_v / n_k));
            }
        }
        Ok(plan)
    }

    pub fn linear_folded(&self, layer: usize, what: &str) -> bool {
        // Normalize graph-side labels to the fork's folded-weight kinds
        // (llama-model.cpp:2173-2191) so transforms apply regardless of the
        // exact launcher label ("attn.wo_out", "kda.attn_qkv", ...).
        let canonical = match what {
            "output" => "output",
            "attn.wo_out" | "attn_out" | "wo" => "attn_output",
            "kda.attn_qkv" => "attn_qkv",
            "kda.attn_gate" => "attn_gate",
            "kda.attn_q" => "attn_q",
            "kda.attn_k" => "attn_k",
            "kda.attn_v" => "attn_v",
            other => other,
        };
        if canonical == "output" {
            return self.folded.contains("output.weight");
        }
        let name_turn = canonical.replace('.', "_");
        self.folded.contains(&format!("blk.{layer}.{name_turn}.weight"))
            || self.folded.contains(&format!("blk.{layer}.{canonical}.weight"))
            || (matches!(canonical, "attn_q" | "attn_k" | "attn_v" | "attn_qkv")
                && self.folded.contains(&format!("blk.{layer}.attn_qkv.weight")))
    }

    /// Look up (and create) the signs device buffer for a full input width.
    pub fn signs_for(&self, dev: &Dev, width: usize) -> Result<Option<Arc<grim_backend_rocm::RocmStorage>>> {
        match self.signs.get(&width) {
            Some(v) => Ok(Some(hadamard_signs_rocm(dev, v, width)?)),
            None => {
                // The fork throws here; grim returns a shaped error at use.
                Err(grim_core::error::Error::Config(format!(
                    "prism.hadamard has no sign vector for width {width}"
                )))
            }
        }
    }
}

/// One decode GEMV into a preallocated graph buffer.
///
/// `what` and `layer` are not decoration: a shape mismatch here aborts the
/// WHOLE capture, so the run silently drops to eager for every subsequent
/// token. A bare "expected [1, 4096], got [1, 12288]" names neither the
/// projection nor the layer, which is why this class of bug kept costing a
/// full round of guessing — name them at the point of failure instead.
fn linear_into(
    dev: &Dev,
    a: &Storage,
    w: &grim_tensor::Tensor,
    out: &grim_backend_rocm::RocmStorage,
    act_q81: &grim_backend_rocm::RocmStorage,
) -> Result<()> {
    linear_into_named(dev, a, w, out, act_q81, "?", usize::MAX)
}

fn linear_into_named(
    dev: &Dev,
    a: &Storage,
    w: &grim_tensor::Tensor,
    out: &grim_backend_rocm::RocmStorage,
    act_q81: &grim_backend_rocm::RocmStorage,
    what: &str,
    layer: usize,
) -> Result<()> {
    linear_into_named_ready(dev, a, w, out, act_q81, what, layer, false)
}

/// Task 2.6: `linear_into_named` with a caller-supplied `q81_ready` — the
/// fused norm+q81 dual kernel has already filled `act_q81`, so q81-consuming
/// linears skip their own quantize.
#[allow(clippy::too_many_arguments)]
fn linear_into_named_ready(
    dev: &Dev,
    a: &Storage,
    w: &grim_tensor::Tensor,
    out: &grim_backend_rocm::RocmStorage,
    act_q81: &grim_backend_rocm::RocmStorage,
    what: &str,
    layer: usize,
    q81_ready: bool,
) -> Result<()> {
    let mut q81_ready = q81_ready;
    let mut u4_ready = false;
    linear_into_named_dedup(
        dev,
        a,
        w,
        out,
        act_q81,
        what,
        layer,
        &mut q81_ready,
        &mut u4_ready,
    )
}

#[allow(clippy::too_many_arguments)]
fn linear_into_named_dedup(
    dev: &Dev,
    a: &Storage,
    w: &grim_tensor::Tensor,
    out: &grim_backend_rocm::RocmStorage,
    act_q81: &grim_backend_rocm::RocmStorage,
    what: &str,
    layer: usize,
    q81_ready: &mut bool,
    u4_ready: &mut bool,
) -> Result<()> {
    let ws = rocm_storage(w)?;
    // Shapes up front: a failure below is almost always a buffer sized for a
    // different projection, and having both ends makes that visible.
    let w_dims = w.shape().dims().to_vec();
    let a_dims = a.shape().dims().to_vec();
    let o_dims = out.shape().dims().to_vec();

    let orig_a = a;
    let (a, _hadamard_scratch_guard) = if let Some(plan) = current_hadamard_plan() {
        if plan.linear_folded(layer, what) {
            if std::env::var_os("GRIM_HADAMARD_TRACE").is_some() {
                eprintln!("[hadamard-transform] layer={layer} what={what}");
            }
            *q81_ready = false;
            *u4_ready = false;
            let input_dim = w.shape().dims().last().copied().unwrap_or(0) as usize;
            if input_dim > 0 {
                let canonical_what = match what {
                    "attn.wo_out" | "attn_out" | "wo" => "attn_output",
                    "kda.attn_qkv" => "attn_qkv",
                    "kda.attn_gate" => "attn_gate",
                    "kda.attn_q" => "attn_q",
                    "kda.attn_k" => "attn_k",
                    "kda.attn_v" => "attn_v",
                    other => other,
                };
                let rows = orig_a.shape().elem_count() / input_dim.max(1);
                if canonical_what == "ssm_out" && std::env::var_os("GRIM_HADAMARD_NO_GDN_PERM").is_none() {
                    if let Some((hd, nk, rep)) = plan.ssm_perm {
                        let scratch_perm = hadamard_scratch_ensure(dev, rows * input_dim)?;
                        let src_rocm = dst_downcast(orig_a).map_err(|e| {
                            grim_core::error::Error::Backend(format!("hadamard src: {e}"))
                        })?;
                        grim_backend_rocm::device::hadamard_launch::launch_gdn_perm(
                            dev,
                            src_rocm,
                            scratch_perm,
                            rows,
                            hd,
                            nk,
                            rep,
                        )
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!("hadamard gdn_perm: {e}"))
                        })?;
                        let signs = plan.signs_for(dev, input_dim)
                            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                            .ok_or_else(|| {
                                grim_core::error::Error::Backend(format!(
                                    "prism.hadamard has no sign vector for width {input_dim}"
                                ))
                            })?;
                        let n_blk = (input_dim / plan.block_size as usize) as u32;
                        grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                            dev,
                            scratch_perm,
                            scratch_perm,
                            Some(&*signs),
                            1024,
                            n_blk,
                            rows,
                        )
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!("hadamard fwht: {e}"))
                        })?;
                        (scratch_perm as &Storage, Some(()))
                    } else {
                        let signs = plan.signs_for(dev, input_dim)
                            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                            .ok_or_else(|| {
                                grim_core::error::Error::Backend(format!(
                                    "prism.hadamard has no sign vector for width {input_dim}"
                                ))
                            })?;
                        let n_blk = (input_dim / plan.block_size as usize) as u32;
                        let scratch = hadamard_scratch_ensure(dev, rows * input_dim)?;
                        let src_rocm = dst_downcast(orig_a).map_err(|e| {
                            grim_core::error::Error::Backend(format!("hadamard src: {e}"))
                        })?;
                        grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                            dev,
                            src_rocm,
                            scratch,
                            Some(&*signs),
                            1024,
                            n_blk,
                            rows,
                        )
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!("hadamard fwht: {e}"))
                        })?;
                        (scratch as &Storage, Some(()))
                    }
                } else {
                    let signs = plan.signs_for(dev, input_dim)
                        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                        .ok_or_else(|| {
                            grim_core::error::Error::Backend(format!(
                                "prism.hadamard has no sign vector for width {input_dim}"
                            ))
                        })?;
                    let n_blk = (input_dim / plan.block_size as usize) as u32;
                    let scratch = hadamard_scratch_ensure(dev, rows * input_dim)?;
                    let src_rocm = dst_downcast(orig_a).map_err(|e| {
                        grim_core::error::Error::Backend(format!("hadamard src: {e}"))
                    })?;
                    grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                        dev,
                        src_rocm,
                        scratch,
                        Some(&*signs),
                        1024,
                        n_blk,
                        rows,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("hadamard fwht: {e}"))
                    })?;
                    (scratch as &Storage, Some(()))
                }
            } else {
                (orig_a, None)
            }
        } else {
            (orig_a, None)
        }
    } else {
        (orig_a, None)
    };
    let _ = _hadamard_scratch_guard;

    if std::env::var_os("GRIM_XING_TRACE").is_some() {
        eprintln!(
            "[xing-linear] L{layer} {what}: {:?} {:?}",
            w.dtype().storage,
            w_dims
        );
    }

    // WhiteRaven blocked FP8 (16x16-blocked E4M3) cannot use
    // `linear_decode_into` here: its act path does a D2H readback plus an
    // allocation, and inside a capture the allocation is CAPTURE_POISON while
    // the sync stalls replay. Route it through the capture-safe leg, which
    // quantizes A on device into a preallocated scratch
    // (`linear_decode_blocked_into`). A hard error if the scratch is missing —
    // a silent eager fallback here would capture a subset of the graph and
    // then diverge from eager, which is the failure this whole file guards.
    if matches!(
        w.dtype().storage,
        grim_tensor::Storage::FloatPack(grim_tensor::FloatPackScheme::Fp8Blocked16)
    ) {
        let a_s = dst_downcast(a).map_err(|e| {
            grim_core::error::Error::Backend(format!(
                "linear_decode[{what} @ layer {layer}]: act not RocmStorage: {e}"
            ))
        })?;
        // Scratch is published by `DecodeGraphBuffers::begin_capture` and
        // cleared by end/abort_capture, so it cannot outlive its buffers.
        let pad = grim_backend_rocm::decode_graph_buffers::capture_fp8_pad_scratch().ok_or_else(
            || {
                grim_core::error::Error::Backend(format!(
                    "linear_decode[{what} @ layer {layer}]: WhiteRaven blocked weight found but no \
                 padded-fp8 act scratch is installed for capture (act {:?}, weight {:?}, out {:?})",
                    a_dims, w_dims, o_dims
                ))
            },
        )?;
        let k = a_s.shape().dims().last().copied().unwrap_or(0);
        let m = a_s.shape().elem_count().checked_div(k.max(1)).unwrap_or(0);
        let need = m.div_ceil(16) * 16 * k;
        if pad.bytes() < need {
            return Err(grim_core::error::Error::Backend(format!(
                "linear_decode[{what} @ layer {layer}]: fp8 scratch {}B < {need}B",
                pad.bytes()
            )));
        }
        dev.linear_decode_blocked_into(a_s, ws, out, pad)
            .map(|_| ())
            .map_err(|e| {
                grim_core::error::Error::Backend(format!(
                    "linear_decode_blocked[{what} @ layer {layer}]: {e} \
                     (act {:?}, weight {:?}, out {:?})",
                    a_dims, w_dims, o_dims
                ))
            })?;
        return Ok(());
    }

    let k = a.shape().dims().last().copied().unwrap_or(0);
    let m = a.shape().elem_count().checked_div(k.max(1)).unwrap_or(0);
    let n = out.shape().elem_count().checked_div(m.max(1)).unwrap_or(0);
    let (uses_q81, uses_u4) = dev.linear_decode_quant_kind(ws, m, n, k);

    // Strangler Step 2 (Task 5B.2): Track and validate quantization flags through grim_graph
    let mut q_flags = grim_graph::QuantFlags {
        q81_ready: *q81_ready,
        u4_ready: *u4_ready,
    };

    dev.linear_decode_into_prequant(a, ws, out, act_q81, q_flags.q81_ready, q_flags.u4_ready)
        .map_err(|e| {
            grim_core::error::Error::Backend(format!(
                "linear_decode[{what} @ layer {layer}]: {e} \
                 (act {:?}, weight {:?}, out {:?})",
                a_dims, w_dims, o_dims
            ))
        })?;
    if uses_q81 {
        q_flags.q81_ready = true;
    }
    if uses_u4 {
        q_flags.u4_ready = true;
    }
    *q81_ready = q_flags.q81_ready;
    *u4_ready = q_flags.u4_ready;

    // Task 10.1 Step 4: After the base GEMV/GEMM writes `out`, if active multi-LoRA dispatch
    // is registered for (layer, what), accumulate delta into `out` in-place.
    if let Some(dispatch_state) = grim_backend_rocm::decode_graph_buffers::active_lora_dispatch() {
        if let Some(disp) = dispatch_state.get_dispatch(layer, what) {
            if disp.num_tokens > 0 && disp.max_rank > 0 && disp.num_adapters > 0 {
                unsafe {
                    let d_token_adapter = &*disp.d_token_adapter;
                    let d_adapters = &*disp.d_adapters;
                    let scratch_v = &*disp.scratch_v;
                    let a_s = dst_downcast(a).map_err(|e| {
                        grim_core::error::Error::Backend(format!(
                            "lora_dispatch[{what} @ layer {layer}]: act not RocmStorage: {e}"
                        ))
                    })?;
                    grim_backend_rocm::kernels::batched_lora::launch_batched_lora_dispatched_storage(
                        dev,
                        a_s,
                        out,
                        scratch_v,
                        d_token_adapter,
                        d_adapters,
                        disp.num_tokens,
                        disp.num_adapters,
                        k,
                        n,
                        disp.max_rank,
                    )?;
                }
            }
        }
    }

    Ok(())
}

/// The coverage table's QuantFormat axis (plan condition 3): the GEMM `params[0]`
/// scalar. `0` = native (unquantized f32/f16 weights — no QuantFormat variant
/// exists for it by design); otherwise the `QuantFormat` enum ordinal via
/// `TryFrom<&Storage>`. A storage with no mapping (legacy Q4_0/Q4_1) records 0
/// too — those dequantize at load, so the launcher that runs IS native.
pub(crate) fn gemm_quant_param(w: &grim_tensor::Tensor) -> u32 {
    grim_tensor::QuantFormat::try_from(&w.dtype().storage)
        .map(|f| f as u32)
        .unwrap_or(0)
}

/// GEMM node params for a node the RING (M4) could actually execute: `[0]` quant,
/// `[1]` output width N, `[2]` K, `[3]` M. Roles on the args are what bind the
/// operands (`arg_role::WEIGHT` names the weight matrix — see
/// `task_ring::TaskRingPlan::from_graph`), so a ring that could not see geometry
/// would still be able to refuse a node rather than guess.
pub(crate) fn gemm_params_geom(quant: u32, n: u32, k: u32, m: u32) -> [u32; 16] {
    let mut p = gemm_params(quant, n);
    p[2] = k;
    p[3] = m;
    p
}

/// Built here rather than as a 16-literal at each call site because the axis
/// is only useful if EVERY emitter agrees on slot 0 — a geometry value in
/// slot 0 (the head nodes used to put `vocab_size` there) reads as a valid
/// format id and silently widens the coverage set.
fn gemm_params(quant: u32, out_width: u32) -> [u32; 16] {
    let mut p = [0u32; 16];
    p[0] = quant;
    p[1] = out_width;
    p
}

pub(crate) fn is_q80(t: &grim_tensor::Tensor) -> bool {
    matches!(
        t.dtype().storage,
        grim_tensor::Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80)
    )
}

pub(crate) fn is_f32_native(t: &grim_tensor::Tensor) -> bool {
    t.dtype().arith == grim_tensor::dtype::ArithType::F32
        && matches!(t.dtype().storage, grim_tensor::Storage::Native)
}

pub(crate) fn dot_fused_ok(dev: &Dev, hidden: usize) -> bool {
    hidden != 0
        && hidden % 32 == 0
        && dev.supports_dot4()
        && !matches!(
            std::env::var("GRIM_DOT_GEMV").as_deref(),
            Ok("0" | "false" | "off")
        )
}

fn publish_into(dev: &Dev, dst: &Storage, src: &Storage) -> Result<()> {
    let n = dst.shape().elem_count();
    dev.copy_slice_into(dst, src, 0, n)
        .map_err(grim_core::error::Error::Tensor)
}

fn add_graph(
    a: &dyn grim_tensor::BackendStorage,
    b: &dyn grim_tensor::BackendStorage,
    dst: &grim_backend_rocm::RocmStorage,
    dev: &Dev,
) -> Result<()> {
    dev.add_into(a, b, dst)
        .map_err(grim_core::error::Error::Tensor)?;
    Ok(())
}

fn axpy_graph(
    a: &dyn grim_tensor::BackendStorage,
    s: f32,
    b: &dyn grim_tensor::BackendStorage,
    dst: &grim_backend_rocm::RocmStorage,
    dev: &Dev,
) -> Result<()> {
    dev.axpy_into(a, s, b, dst)
        .map_err(grim_core::error::Error::Tensor)?;
    Ok(())
}

/// ROCm graph emitter for builder-migrated blocks.
/// Unifies kernel execution on `dev` and IR node recording on `emit`.
struct RocmGraphEmitter<'a, 'b, 'e> {
    pub dev: &'a Dev,
    pub emit: Option<&'b mut LaunchEmitter<'e>>,
}

impl<'a, 'b, 'e> grim_graph::NormEmitter<Storage, grim_tensor::Tensor, grim_backend_rocm::RocmStorage>
    for RocmGraphEmitter<'a, 'b, 'e>
{
    fn emit_norm(
        &mut self,
        input: &Storage,
        weight: &grim_tensor::Tensor,
        out: &grim_backend_rocm::RocmStorage,
        eps: f32,
        kind: grim_graph::NormKind,
        batch: usize,
        hidden: usize,
    ) -> Result<()> {
        let h_shape = Shape::new(vec![batch, hidden]);
        self.dev
            .rms_norm_into(
                input,
                &**weight.storage(),
                eps,
                out,
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

        if let Some(e) = self.emit.as_deref_mut() {
            let opcode = match kind {
                grim_graph::NormKind::Norm => grim_backend_rocm::task_graph::op::NORM,
                grim_graph::NormKind::Fallback => grim_backend_rocm::task_graph::op::FALLBACK,
            };
            let in_rocm = dst_downcast(input)?;
            e.launch(
                opcode,
                [0, hidden as u32, batch as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                &[
                    (
                        in_rocm.device_ptr_u64().unwrap_or(0),
                        in_rocm.bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_IN,
                    ),
                    (
                        out.device_ptr_u64().unwrap_or(0),
                        out.bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                    ),
                ],
            );
        }
        Ok(())
    }
}

impl<'a, 'b, 'e> grim_graph::LinearEmitter<Storage, grim_tensor::Tensor, grim_backend_rocm::RocmStorage, grim_backend_rocm::RocmStorage>
    for RocmGraphEmitter<'a, 'b, 'e>
{
    fn emit_linear(
        &mut self,
        input: &Storage,
        weight: &grim_tensor::Tensor,
        out: &grim_backend_rocm::RocmStorage,
        scratch_q81: &grim_backend_rocm::RocmStorage,
        what: &str,
        layer: usize,
        flags: grim_graph::QuantFlags,
        record_ir: bool,
    ) -> Result<grim_graph::QuantFlags> {
        let mut q81_ready = flags.q81_ready;
        let mut u4_ready = flags.u4_ready;
        linear_into_named_dedup(
            self.dev,
            input,
            weight,
            out,
            scratch_q81,
            what,
            layer,
            &mut q81_ready,
            &mut u4_ready,
        )?;

        if record_ir {
            if let Some(e) = self.emit.as_deref_mut() {
                let native = crate::decode_graph::rocm_storage(weight)
                    .map(|s| s.dtype().storage == grim_tensor::Storage::Native)
                    .unwrap_or(false);
                let n = weight.shape().dim(0).unwrap_or(0) as u32;
                let k = weight.shape().dim(1).unwrap_or(0) as u32;
                e.launch(
                    if native {
                        grim_backend_rocm::task_graph::op::GEMM
                    } else {
                        grim_backend_rocm::task_graph::op::FALLBACK
                    },
                    [0, n, k, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    &[],
                );
            }
        }

        Ok(grim_graph::QuantFlags {
            q81_ready,
            u4_ready,
        })
    }
}

// ─── Llama Block Graph Forward ────────────────────────────────────────────

impl LlamaBlock {
    /// Enqueue all kernels for this Llama block into the decode graph bracket.
    pub fn forward_graph(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
    ) -> Result<()> {
        check_layer_topology(buffers, layer_idx)
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

        // 1. Attention norm into norm_buf. Dispatch on kind: the fused decode
        // graph has a `rms_norm` and a `layer_norm` kernel, and picking the
        // wrong one is the phi2 bug (rms where the reference needs layer).
        // `device_weight` supplies a ones vector when the checkpoint has no
        // norm weight, which `olmo.cpp:65-67` does.
        let attn_in = &buffers.layer_input[layer_idx];
        let hidden = attn_in.shape().dims().last().copied().unwrap_or(0);
        let attn_w = self
            .attn_norm
            .device_weight(self._cfg.hidden_size)
            .map_err(grim_core::error::Error::Tensor)?;

        let fused_qkv = self
            .wqkv_q80_fused
            .as_ref()
            .filter(|_| dot_fused_ok(dev, hidden) && current_hadamard_plan().is_none());

        let norm_fused_qkv = fused_qkv.is_none()
            && self.attn_norm.kind == NormKind::Rms
            && dot_fused_ok(dev, hidden)
            && is_q80(&self.wq.weight())
            && is_q80(&self.wk.weight())
            && is_q80(&self.wv.weight())
            && (self._cfg.local_num_heads * self._cfg.head_dim) % 4 == 0
            && (self._cfg.local_num_kv_heads * self._cfg.head_dim) % 4 == 0;

        let fuse_norm_quant = self.attn_norm.kind == NormKind::Rms
            && buffers.batch.max(1) == 1
            && !matches!(
                std::env::var("GRIM_FUSE_NORM_QUANT").as_deref(),
                Ok("0" | "false" | "off")
            )
            && (|| {
                // Exact same predicate the linears will apply later: fuse
                // iff ANY of q/k/v consumes q8_1 (then the dual kernel's
                // q8_1 output is consumed; non-q81 consumers are unaffected).
                let trace = std::env::var("GRIM_FUSE_TRACE").as_deref() == Ok("1");
                for (name, t) in [
                    ("q", self.wq.weight()),
                    ("k", self.wk.weight()),
                    ("v", self.wv.weight()),
                ] {
                    let w = match rocm_storage(t) {
                        Ok(w) => w,
                        Err(e) => {
                            if trace {
                                eprintln!("[fuse-trace] layer {layer_idx} {name}: rocm_storage ERR {e}");
                            }
                            return false;
                        }
                    };
                    let n = t.shape().dims().first().copied().unwrap_or(0);
                    let (q81, u4) = dev.linear_decode_quant_kind(w, 1, n, hidden);
                    if trace {
                        eprintln!(
                            "[fuse-trace] layer {layer_idx} {name}: dtype={:?} n={n} hidden={hidden} q81={q81} u4={u4}",
                            w.dtype().storage
                        );
                    }
                    if q81 {
                        return true;
                    }
                }
                false
            })();
        if !norm_fused_qkv {
            // Task 2.6: fuse the q8_1 quantize into the norm launch when any
            // qkv consumer needs q8_1 — one dual-output kernel replaces
            // norm + first quantize. Byte-identity to the split path is
            // pinned by rmsnorm_quant_parity::rmsnorm_quant_q81_dual_parity.
            // m == 1 only: the dual kernel is decode-shaped (single row).
            match self.attn_norm.kind {
                NormKind::Rms if fuse_norm_quant => {
                    let norm_w = rocm_storage(&attn_w)?;
                    dev.launch_rms_norm_quant_q81_dual(
                        dst_downcast(attn_in)?,
                        norm_w,
                        &buffers.norm_buf[layer_idx],
                        &buffers.act_q81_buf[layer_idx],
                        hidden,
                        self.attn_norm.eps,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("fused norm+q81: {e}")))?;
                }
                NormKind::Rms => {
                    // 5B.5: routed through the grim_graph emit layer
                    // (RocmGraphEmitter performs the launch; the fused dual
                    // kernel above and LayerNorm below stay hand-rolled).
                    let batch_m = buffers.batch.max(1);
                    grim_graph::emit_norm(
                        &mut RocmGraphEmitter { dev, emit: None },
                        attn_in,
                        &attn_w,
                        &buffers.norm_buf[layer_idx],
                        self.attn_norm.eps,
                        batch_m,
                        hidden,
                    )?;
                }
                NormKind::LayerNorm => {
                    let b = self.attn_norm.bias.as_ref().map(|t| t.storage());
                    dev.layer_norm_into(
                        attn_in,
                        &**attn_w.storage(),
                        b.as_deref().map(|s| s.as_ref()),
                        self.attn_norm.eps,
                        &buffers.norm_buf[layer_idx],
                        &attn_in.shape().clone(),
                    )
                    .map_err(grim_core::error::Error::Tensor)?;
                }
            }
        }
        let normed: &Storage = &buffers.norm_buf[layer_idx];
        let act = &buffers.act_q81_buf[layer_idx];
        let batch = buffers.batch.max(1);

        // 2. QKV projection
        if let Some(fused) = fused_qkv {
            let norm_rocm = dst_downcast(normed)?;
            let m = buffers.batch.max(1);
            // Task 2.6: when the dual norm+q81 kernel already filled `act`,
            // this quantize is redundant — skip it.
            if !fuse_norm_quant {
                dev.launch_quantize_q8_1(norm_rocm, act, m, hidden)
                    .map_err(|e| grim_core::error::Error::Backend(format!("qkv quant: {e}")))?;
            }
            dev.launch_fused_qkv_dot4_into(
                act,
                &fused.storage,
                &buffers.fused_qkv_out[layer_idx],
                fused.n_q,
                fused.n_k,
                hidden,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("fused qkv: {e}")))?;
            let staged: &Storage = &buffers.fused_qkv_out[layer_idx];
            dev.copy_slice_into(&buffers.q_buf[layer_idx], staged, 0, fused.n_q)
                .map_err(grim_core::error::Error::Tensor)?;
            dev.copy_slice_range(&buffers.k_buf[layer_idx], 0, staged, fused.n_q, fused.n_k)
                .map_err(grim_core::error::Error::Tensor)?;
            dev.copy_slice_range(
                &buffers.v_buf[layer_idx],
                0,
                staged,
                fused.n_q + fused.n_k,
                fused.n_v,
            )
            .map_err(grim_core::error::Error::Tensor)?;
        } else if norm_fused_qkv && current_hadamard_plan().is_none() {
            let n_q = self._cfg.local_num_heads * self._cfg.head_dim;
            let n_kv = self._cfg.local_num_kv_heads * self._cfg.head_dim;
            dev.fused_qkv_dot4_norm_into(
                &buffers.layer_input[layer_idx],
                rocm_storage(&attn_w)?,
                self.attn_norm.eps,
                rocm_storage(self.wq.weight())?,
                rocm_storage(self.wk.weight())?,
                rocm_storage(self.wv.weight())?,
                &buffers.q_buf[layer_idx],
                &buffers.k_buf[layer_idx],
                &buffers.v_buf[layer_idx],
                n_q,
                n_kv,
                hidden,
            )
                .map_err(|e| grim_core::error::Error::Backend(format!("fused norm qkv dot4: {e}")))?;
        } else if fuse_norm_quant {
            // Task 2.6 / 5B.5: launched via the grim_graph linear dedup
            // emitter. The dual norm+q81 kernel already filled `act`, so
            // every qkv consumer starts q81_ready=true (per-call fresh flags
            // — matches the pre-migration linear_into_named_ready literals).
            let mut em = RocmGraphEmitter { dev, emit: None };
            let flags = grim_graph::QuantFlags { q81_ready: true, u4_ready: false };
            grim_graph::emit_linear_dedup(
                &mut em, normed, self.wq.weight(), &buffers.q_buf[layer_idx], act,
                "attn_q", layer_idx, flags, false,
            )?;
            grim_graph::emit_linear_dedup(
                &mut em, normed, self.wk.weight(), &buffers.k_buf[layer_idx], act,
                "attn_k", layer_idx, flags, false,
            )?;
            grim_graph::emit_linear_dedup(
                &mut em, normed, self.wv.weight(), &buffers.v_buf[layer_idx], act,
                "attn_v", layer_idx, flags, false,
            )?;
        } else {
            // 5B.5: same emitter; q runs cold, k/v reuse the q8_1 the q
            // launch produced (per-call fresh flags as before).
            let mut em = RocmGraphEmitter { dev, emit: None };
            grim_graph::emit_linear_dedup(
                &mut em, normed, self.wq.weight(), &buffers.q_buf[layer_idx], act,
                "attn_q", layer_idx,
                grim_graph::QuantFlags { q81_ready: false, u4_ready: false }, false,
            )?;
            let kv_flags = grim_graph::QuantFlags { q81_ready: true, u4_ready: false };
            grim_graph::emit_linear_dedup(
                &mut em, normed, self.wk.weight(), &buffers.k_buf[layer_idx], act,
                "attn_k", layer_idx, kv_flags, false,
            )?;
            grim_graph::emit_linear_dedup(
                &mut em, normed, self.wv.weight(), &buffers.v_buf[layer_idx], act,
                "attn_v", layer_idx, kv_flags, false,
            )?;
        }

        // 3. Optional QK-norm
        let hd = self._cfg.head_dim;
        let nh = self._cfg.local_num_heads;
        let nkv = self._cfg.local_num_kv_heads;

        if let Some(qn) = &self.q_norm {
            let qn_shape = Shape::new(vec![batch * nh, hd]);
            dev.rms_norm_into(
                &buffers.q_buf[layer_idx],
                &**qn.weight.storage(),
                qn.eps,
                &buffers.q_buf[layer_idx],
                &qn_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }
        if let Some(kn) = &self.k_norm {
            let kn_shape = Shape::new(vec![batch * nkv, hd]);
            dev.rms_norm_into(
                &buffers.k_buf[layer_idx],
                &**kn.weight.storage(),
                kn.eps,
                &buffers.k_buf[layer_idx],
                &kn_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }

        // 4. RoPE in-place using device position base (`pos_dev`)
        let steps = 1usize;
        let rope_cfg = RopeConfig::new(hd, self.rope.config.base);
        let q3 = Shape::new(vec![batch, nh * steps, hd]);
        dev.rope_dev_base_into(
            &buffers.q_buf[layer_idx],
            buffers.pos_dev_for(dev.ordinal()),
            &buffers.q_buf[layer_idx],
            &rope_cfg,
            &q3,
            nh,
            steps,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        let k3 = Shape::new(vec![batch, nkv * steps, hd]);
        dev.rope_dev_base_into(
            &buffers.k_buf[layer_idx],
            buffers.pos_dev_for(dev.ordinal()),
            &buffers.k_buf[layer_idx],
            &rope_cfg,
            &k3,
            nkv,
            steps,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        // 5. KV append to arenas
        let kv_stride = nkv * hd;
        let arena_slot_stride = buffers.max_ctx * kv_stride;
        let max_ctx = buffers.max_ctx;
        // Phase 3: bounds-check the RING row, not the absolute pos. With a
        // capped arena `current_pos` outgrows `max_ctx` by design once the
        // ring wraps; rejecting it would drop capture to eager exactly when
        // eviction is carrying the load.
        grim_backend_rocm::launch_qkv_gemv_ring(
            &buffers.k_arena[layer_idx],
            buffers.current_pos,
            max_ctx,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
        grim_backend_rocm::launch_attention_ring(
            &buffers.k_arena[layer_idx],
            buffers.current_pos,
            max_ctx,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

        grim_backend_rocm::launch_kv_append_batch(
            dev,
            &buffers.k_arena[layer_idx],
            &buffers.k_buf[layer_idx],
            &buffers.layer_totals[layer_idx],
            kv_stride,
            steps,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

        grim_backend_rocm::launch_kv_append_batch(
            dev,
            &buffers.v_arena[layer_idx],
            &buffers.v_buf[layer_idx],
            &buffers.layer_totals[layer_idx],
            kv_stride,
            steps,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;

        // 6. Attention kernel
        grim_backend_rocm::launch_qkv_attention_dev_batch(
            dev,
            &buffers.q_buf[layer_idx],
            &buffers.k_arena[layer_idx],
            &buffers.v_arena[layer_idx],
            &buffers.attn_out_buf[layer_idx],
            &buffers.attn_max_buf[layer_idx],
            &buffers.attn_sum_buf[layer_idx],
            &buffers.layer_totals[layer_idx],
            nh as u32,
            nkv as u32,
            hd as u32,
            steps as u32,
            steps as u32,
            1.0 / (hd as f32).sqrt(),
            0,
            0.0,
            buffers.attn_dummy_for(dev.ordinal()),
            0,
            0,
            buffers.attn_dummy_for(dev.ordinal()),
            0,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention: {e}")))?;

        // Bump pos_dev
        grim_backend_rocm::launch_bump_i32_slots(
            dev,
            buffers.pos_dev_for(dev.ordinal()),
            steps,
            batch,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("bump: {e}")))?;
        // D1-2a: the layer OWN total -- the append row index and the
        // attention live-row count come from here, so a per-layer CurDKV
        // compaction can reset it without touching the shared rope position.
        grim_backend_rocm::launch_bump_i32_slots(
            dev,
            &buffers.layer_totals[layer_idx],
            steps,
            batch,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("bump layer total: {e}")))?;
        // D1: clamp the layer total to the ring capacity, reproducing the
        // eager path reset of current_pos at the eviction boundary (no-op
        // when the ring is unlimited).
        grim_backend_rocm::launch_clamp_layer_total(
            dev,
            &buffers.layer_totals[layer_idx],
            buffers.kv_ring.cap_rows,
            batch,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("clamp total: {e}")))?;

        // NOTE: there is deliberately NO attention-output-gate epilogue here.
        //
        // This block used to end with
        // `sigmoid_mul_into(q_gate_buf[layer_idx], attn_out_buf[layer_idx])`,
        // copied from the Qwen3.5 block below, where it is correct
        // (`qwen35.cpp:321-328`). `q_gate_buf` is written by exactly one
        // producer — `Qwen35Block::forward_graph`, which splits the fused
        // Q+gate projection into `q_buf`/`q_gate_buf` — so in the Llama block
        // that read is of an UNWRITTEN buffer, and the gate is a per-layer
        // `out *= sigmoid(garbage)` on every attention layer.
        //
        // Measured on `Llama-3.2-1B-Instruct-Q4_1` (the plan's condition-1a
        // fixture), graph replay vs the same model's eager path, step 0 of an
        // empty arena: `grim_sigmoid_mul` ran 16x per graph forward and 0x per
        // eager forward, and the replayed logits were uncorrelated with eager
        // (worst |diff| 1.070e1 against an eager logit scale of 1.069e1,
        // argmax 29299 vs eager 17346, 74242/128256 columns off by >10% of the
        // scale). The Q6_K head both paths use was separately verified against
        // a host `dequant_q6k` reference at this exact shape
        // (`examples/q6k_head_probe.rs`: graph leg 7.0e-7, eager leg 2.7e-4),
        // which is what localized the divergence to this epilogue.
        //
        // A Llama-family model that genuinely has an attention output gate must
        // FILL `q_gate_buf` here first; until something does, the graph's job is
        // to reproduce the eager path, and the eager path has no gate.

        // 7. Output projection (wo) + residual add — through the grim-graph
        // emitter (5B.5 deletion: no hand-rolled launch/record duality; the
        // node contract is unchanged, record_ir=false preserves today's IR).
        {
            let mut graph_emitter = RocmGraphEmitter {
                dev,
                emit: None,
            };
            let _ = grim_graph::emit_linear_dedup(
                &mut graph_emitter,
                &buffers.attn_out_buf[layer_idx],
                self.wo.weight(),
                &buffers.norm_buf[layer_idx],
                act,
                "attn.wo_out",
                layer_idx,
                grim_graph::QuantFlags::default(),
                false,
            )?;
        }

        // Publish destination for block output (Fix 3: residual add writes directly into next layer or head_input)
        let n_layers = buffers.layer_input.len();
        let residual_dst: &Storage = if layer_idx + 1 < n_layers {
            &buffers.layer_input[layer_idx + 1]
        } else {
            &buffers.head_input
        };

        // 8. FFN sublayer
        if !self.ffn_disabled {
            let ffn_shape = buffers.layer_output[layer_idx].shape().clone();
            let ffn_w = self
                .ffn_norm
                .device_weight(self._cfg.hidden_size)
                .map_err(grim_core::error::Error::Tensor)?;

            let wg_opt = self.w_gate.as_ref();
            let wu_opt = self.w_up.as_ref();
            // Per-row FFN (same env as the other rowwise arms): the batched
            // gate/up/down GEMVs sum in a different order than the M=1
            // kernels, which is the residual M-row variance the soak sees.
            let rowwise_ffn = buffers.batch.max(1) >= 2
                && matches!(
                    std::env::var("GRIM_KDA_ROWWISE_ATTN").as_deref(),
                    Ok("1" | "on" | "true")
                );
            let fused_residual_ffn = self.ffn_norm.kind == NormKind::Rms
                && dot_fused_ok(dev, hidden)
                && wg_opt.map(|w| is_q80(w.weight())).unwrap_or(false)
                && wu_opt.map(|w| is_q80(w.weight())).unwrap_or(false)
                && current_hadamard_plan().is_none();

            if fused_residual_ffn {
                let wg = wg_opt.unwrap();
                let wu = wu_opt.unwrap();
                dev.fused_add_rms_norm_gate_up_silu_dot4_into(
                    &buffers.layer_input[layer_idx],
                    &buffers.norm_buf[layer_idx],
                    rocm_storage(&ffn_w)?,
                    self.ffn_norm.eps,
                    rocm_storage(wg.weight())?,
                    rocm_storage(wu.weight())?,
                    &buffers.layer_output[layer_idx],
                    &buffers.activated_buf[layer_idx],
                    batch.max(1),
                    wg.weight().shape().dim(0).unwrap_or(0),
                    hidden,
                )
                .map_err(|e| {
                    grim_core::error::Error::Backend(format!("fused residual+gateup: {e}"))
                })?;
            } else {
                // Residual add + next-input norm: ONE fused node when the norm
                // is RMS (grim_add_rms_norm; production route: 48 add + 60
                // rms_norm/step, the 48 pairs collapse to 48 nodes). The fused
                // kernel is BIT-EXACT vs the split path (gate:
                // fused_add_rms_norm_into::fused_add_rms_norm_matches_split_path,
                // tightened to to_bits equality) and norm_out aliases the
                // residual input exactly as this site's buffers do.
                // LayerNorm keeps the split path (no fused kernel for it).
                let ffn_weight = ffn_w.storage();
                let fused_ok = self.ffn_norm.kind == NormKind::Rms
                    && ffn_weight
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .is_some();
                if fused_ok {
                    dev.fused_add_rms_norm_into(
                        &buffers.layer_input[layer_idx],
                        &buffers.norm_buf[layer_idx],
                        &**ffn_weight,
                        self.ffn_norm.eps,
                        &buffers.layer_output[layer_idx],
                        &buffers.norm_buf[layer_idx],
                        &ffn_shape,
                    )
                    .map_err(grim_core::error::Error::Tensor)?;
                } else {
                    add_graph(
                        &buffers.layer_input[layer_idx],
                        &buffers.norm_buf[layer_idx],
                        &buffers.layer_output[layer_idx],
                        dev,
                    )?;

                    match self.ffn_norm.kind {
                        NormKind::Rms => {
                            // 5B.5: routed through the grim_graph emit layer
                            grim_graph::emit_norm(
                                &mut RocmGraphEmitter { dev, emit: None },
                                &buffers.layer_output[layer_idx],
                                &ffn_w,
                                &buffers.norm_buf[layer_idx],
                                self.ffn_norm.eps,
                                batch,
                                hidden,
                            )?;
                        }
                        NormKind::LayerNorm => {
                            let b = self.ffn_norm.bias.as_ref().map(|t| t.storage());
                            dev.layer_norm_into(
                                &buffers.layer_output[layer_idx],
                                &**ffn_w.storage(),
                                b.as_deref().map(|s| s.as_ref()),
                                self.ffn_norm.eps,
                                &buffers.norm_buf[layer_idx],
                                &ffn_shape,
                            )
                            .map_err(grim_core::error::Error::Tensor)?;
                        }
                    }
                }

                let normed_ffn: &Storage = &buffers.norm_buf[layer_idx];

                let use_fused_silu = dot_fused_ok(dev, hidden)
                    && wg_opt.map(|w| is_q80(w.weight())).unwrap_or(false)
                    && wu_opt.map(|w| is_q80(w.weight())).unwrap_or(false);

                if use_fused_silu {
                    let wg = wg_opt.unwrap();
                    let wu = wu_opt.unwrap();
                    dev.fused_gate_up_silu_dot4_into(
                        normed_ffn,
                        rocm_storage(wg.weight())?,
                        rocm_storage(wu.weight())?,
                        &buffers.activated_buf[layer_idx],
                        wg.weight().shape().dim(0).unwrap_or(0),
                        hidden,
                        act,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("fused gateup silu: {e}"))
                    })?;
                } else if let Some(fused_gu) = self
                    .w_gate_up_q80_fused
                    .as_ref()
                    .filter(|_| dot_fused_ok(dev, hidden) && current_hadamard_plan().is_none())
                {
                    let norm_rocm = dst_downcast(normed_ffn)?;
                    dev.launch_quantize_q8_1(norm_rocm, act, batch, hidden)
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!("gateup quant: {e}"))
                        })?;
                    dev.launch_fused_gate_up_dot4_into(
                        act,
                        &fused_gu.storage,
                        &buffers.gate_up_buf[layer_idx],
                        fused_gu.n_gate,
                        fused_gu.n_up,
                        hidden,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("fused gateup: {e}")))?;
                    eprintln!("[ffn-path] fused_gu layer {layer_idx} rows={}", buffers.batch.max(1));
                    let staged: &Storage = &buffers.gate_up_buf[layer_idx];
                    dev.copy_slice_into(&buffers.gate_buf[layer_idx], staged, 0, fused_gu.n_gate)
                        .map_err(grim_core::error::Error::Tensor)?;
                    dev.copy_slice_range(
                        &buffers.up_buf[layer_idx],
                        0,
                        staged,
                        fused_gu.n_gate,
                        fused_gu.n_up,
                    )
                    .map_err(grim_core::error::Error::Tensor)?;
                    dev.silu_mul_into(
                        &buffers.gate_buf[layer_idx],
                        &buffers.up_buf[layer_idx],
                        &buffers.activated_buf[layer_idx],
                    )
                    .map_err(grim_core::error::Error::Tensor)?;
                } else {
                    let wg = self
                        .w_gate
                        .as_ref()
                        .ok_or_else(|| grim_core::error::Error::Backend("missing w_gate".into()))?;
                    let wu = self
                        .w_up
                        .as_ref()
                        .ok_or_else(|| grim_core::error::Error::Backend("missing w_up".into()))?;

                    // Fused FP32 Gate-Up + SwiGLU: When weights are native FP32, batch=1, and K % 4 == 0,
                    // run fused in-register SwiGLU kernel to stream weights simultaneously and save roundtrips.
                    let n_dim = wg.weight().shape().dim(0).unwrap_or(0);
                    let use_fp32_fused = batch == 1
                        && hidden % 4 == 0
                        && is_f32_native(wg.weight())
                        && is_f32_native(wu.weight())
                        && !matches!(
                            std::env::var("GRIM_FP32_GATE_UP_FUSED").as_deref(),
                            Ok("0" | "false" | "off")
                        );

                    if use_fp32_fused {
                        let a_rocm = dst_downcast(normed_ffn)?;
                        let gw_rocm = rocm_storage(wg.weight())?;
                        let uw_rocm = rocm_storage(wu.weight())?;
                        let out_rocm = &buffers.activated_buf[layer_idx];
                        dev.launch_fp32_gate_up_silu_mm_tile_for_ab(
                            a_rocm, gw_rocm, uw_rocm, out_rocm, batch, n_dim, hidden,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("fp32 fused gateup: {e}")))?;
                    } else {
                        if rowwise_ffn {
                            let n_g = wg.weight().shape().dim(0).unwrap_or(0);
                            let n_u = wu.weight().shape().dim(0).unwrap_or(0);
                            let mut graph_emitter = RocmGraphEmitter { dev, emit: None };
                            for t in 0..batch.max(1) {
                                for (w, dst, n_dim, tag) in [
                                    (wg.weight(), &buffers.gate_buf[layer_idx], n_g, "ffn.gate"),
                                    (wu.weight(), &buffers.up_buf[layer_idx], n_u, "ffn.up"),
                                ] {
                                    dev.copy_slice_range(
                                        &buffers.ffn_in_scratch[layer_idx],
                                        0,
                                        &buffers.norm_buf[layer_idx],
                                        t * hidden,
                                        hidden,
                                    )
                                    .map_err(|e| grim_core::error::Error::Backend(format!("{tag} rowwise in copy: {e}")))?;
                                    let _ = grim_graph::emit_linear_dedup(
                                        &mut graph_emitter,
                                        &buffers.ffn_in_scratch[layer_idx],
                                        w,
                                        &buffers.ffn_out_scratch[layer_idx],
                                        act,
                                        tag,
                                        layer_idx,
                                        grim_graph::QuantFlags::default(),
                                        false,
                                    )?;
                                    dev.copy_slice_range(
                                        dst,
                                        t * n_dim,
                                        &buffers.ffn_out_scratch[layer_idx],
                                        0,
                                        n_dim,
                                    )
                                    .map_err(|e| grim_core::error::Error::Backend(format!("{tag} rowwise out copy: {e}")))?;
                                }
                            }
                            eprintln!("[rowwise-graph] ffn gate/up layer {layer_idx} rows={}", batch.max(1));
                        } else {
                            let mut graph_emitter = RocmGraphEmitter {
                                dev,
                                emit: None,
                            };
                            let _ = grim_graph::emit_linear_dedup(
                                &mut graph_emitter,
                                normed_ffn,
                                wg.weight(),
                                &buffers.gate_buf[layer_idx],
                                act,
                                "ffn.gate",
                                layer_idx,
                                grim_graph::QuantFlags::default(),
                                false,
                            )?;
                            let _ = grim_graph::emit_linear_dedup(
                                &mut graph_emitter,
                                normed_ffn,
                                wu.weight(),
                                &buffers.up_buf[layer_idx],
                                act,
                                "ffn.up",
                                layer_idx,
                                grim_graph::QuantFlags::default(),
                                false,
                            )?;
                        }
                        dev.silu_mul_into(
                            &buffers.gate_buf[layer_idx],
                            &buffers.up_buf[layer_idx],
                            &buffers.activated_buf[layer_idx],
                        )
                        .map_err(grim_core::error::Error::Tensor)?;
                    }
                }
            }
            let wd = self
                .w_down
                .as_ref()
                .ok_or_else(|| grim_core::error::Error::Backend("missing w_down".into()))?;
            let ffn_k = buffers.activated_buf[layer_idx]
                .shape()
                .dims()
                .last()
                .copied()
                .unwrap_or(0);
            let use_fused_down = dot_fused_ok(dev, ffn_k) && is_q80(wd.weight())
            && current_hadamard_plan().is_none();
            if use_fused_down {
                // M7.3: the launcher STOPS FUSING, so the IR can name the
                // dot4 and the residual add as separate nodes. The
                // decomposition is SAFE, and measured: the fused kernel's
                // `C[out_idx] = res + facc[j]` and the split path's `dot4`
                // then `grim_add` are the same f32 add of the same values
                // (the `fused_decomposition_bit_exact` gate measures 0/4096
                // elements differing, under the default tiling AND both the
                // TILE16 and TILE8 switches). The cost is 1.08x — one extra
                // launch.
                dev.launch_dot4_q80_f32act_gemv(
                    &buffers.activated_buf[layer_idx],
                    rocm_storage(wd.weight())?,
                    dst_downcast(&buffers.norm_buf[layer_idx])?,
                    batch.max(1),
                    wd.weight().shape().dim(0).unwrap_or(0),
                    ffn_k,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("down dot4: {e}")))?;
                add_graph(
                    &buffers.layer_output[layer_idx],
                    &buffers.norm_buf[layer_idx],
                    dst_downcast(residual_dst)?,
                    dev,
                )?;
            } else {
                if rowwise_ffn {
                    let n_d = wd.weight().shape().dim(0).unwrap_or(0);
                    let mut graph_emitter = RocmGraphEmitter { dev, emit: None };
                    for t in 0..batch.max(1) {
                        dev.copy_slice_range(
                            &buffers.ffn_in_scratch[layer_idx],
                            0,
                            &buffers.activated_buf[layer_idx],
                            t * ffn_k,
                            ffn_k,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("ffn.down rowwise in copy: {e}")))?;
                        let _ = grim_graph::emit_linear_dedup(
                            &mut graph_emitter,
                            &buffers.ffn_in_scratch[layer_idx],
                            wd.weight(),
                            &buffers.ffn_out_scratch[layer_idx],
                            act,
                            "ffn.down",
                            layer_idx,
                            grim_graph::QuantFlags::default(),
                            false,
                        )?;
                        dev.copy_slice_range(
                            &buffers.norm_buf[layer_idx],
                            t * n_d,
                            &buffers.ffn_out_scratch[layer_idx],
                            0,
                            n_d,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("ffn.down rowwise out copy: {e}")))?;
                    }
                } else {
                    let mut graph_emitter = RocmGraphEmitter {
                        dev,
                        emit: None,
                    };
                    let _ = grim_graph::emit_linear_dedup(
                        &mut graph_emitter,
                        &buffers.activated_buf[layer_idx],
                        wd.weight(),
                        &buffers.norm_buf[layer_idx],
                        act,
                        "ffn.down",
                        layer_idx,
                        grim_graph::QuantFlags::default(),
                        false,
                    )?;
                }

                add_graph(
                    &buffers.layer_output[layer_idx],
                    &buffers.norm_buf[layer_idx],
                    dst_downcast(residual_dst)?,
                    dev,
                )?;
            }
        } else {
            add_graph(
                &buffers.layer_input[layer_idx],
                &buffers.norm_buf[layer_idx],
                dst_downcast(residual_dst)?,
                dev,
            )?;
        }
        Ok(())
    }
}

// ─── DecodeGraphModel implementation for Llama ─────────────────────────────

/// Convert one linear weight's K-quant storage to u4 lanes, best-effort.
///
/// Shared by every `DecodeGraphModel::prewarm_lane_weights` implementation:
/// the Llama/Lfm2/Gemma2/... block structs differ, but the per-tensor work is
/// identical (scheme gate, budgeted conversion). Returns true when the tensor
/// ended up with lanes available.
pub(crate) fn prewarm_one_kquant_linear(dev: &Arc<Dev>, w: &grim_tensor::Tensor) -> bool {
    use grim_backend_rocm::RocmStorage;
    use grim_tensor::KQuantScheme;
    let dims = w.shape().dims().to_vec();
    let Some(&k) = dims.last() else { return false };
    if k == 0 {
        return false;
    }
    let scheme = match &w.dtype().storage {
        grim_tensor::Storage::KQuant(s) => *s,
        _ => return false,
    };
    if !matches!(
        scheme,
        KQuantScheme::Q4K
            | KQuantScheme::Q5K
            | KQuantScheme::Q6K
            | KQuantScheme::Q3K
            | KQuantScheme::IQ3S
            | KQuantScheme::Q2K
            | KQuantScheme::IQ4NL
            | KQuantScheme::GsqRco3p5
    ) {
        return false;
    }
    let Some(ws) = w.storage().as_any().downcast_ref::<RocmStorage>() else {
        return false;
    };
    let n = w.shape().elem_count() / k;
    matches!(
        dev.u4_lane_weights_budgeted(ws, n, k, scheme, true),
        Ok(Some(_))
    )
}

/// Walk a model's linear weights and convert every lane-served K-quant.
pub(crate) fn prewarm_lane_weights_for(
    dev: &Arc<Dev>,
    weights: Vec<&grim_tensor::Tensor>,
) -> Result<()> {
    let total = weights.len();
    let done = weights
        .iter()
        .filter(|w| prewarm_one_kquant_linear(dev, w))
        .count();
    eprintln!(
        "[prewarm] u4 lane weights: {done} ready, {} skipped",
        total - done
    );
    Ok(())
}

impl Llama {
    /// The coverage table's QuantFormat axis lives in the emitted nodes; the
    /// head launch is shared verbatim by capture and by the M2 interpreter.
    fn head_graph(&self, graph: &mut DecodeGraph, dev: &Dev) -> Result<()> {
        // Final norm + output head. Dispatch on kind exactly as the per-layer
        // norms do: picking rms where the reference needs layer is the phi2
        // bug, and the final norm is a second place it can happen.
        let h_shape = graph.buffers.head_input.shape().clone();
        let head_w = self
            .norm
            .device_weight(self.cfg.hidden_size)
            .map_err(grim_core::error::Error::Tensor)?;
        match self.norm.kind {
            NormKind::Rms => {
                dev.rms_norm_into(
                    &graph.buffers.head_input,
                    &**head_w.storage(),
                    self.norm.eps,
                    &graph.buffers.head_input,
                    &h_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;
            }
            NormKind::LayerNorm => {
                let b = self.norm.bias.as_ref().map(|x| x.storage());
                dev.layer_norm_into(
                    &graph.buffers.head_input,
                    &**head_w.storage(),
                    b.as_deref().map(|s| s.as_ref()),
                    self.norm.eps,
                    &graph.buffers.head_input,
                    &h_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;
            }
        }

        linear_into(
            dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;
        Ok(())
    }

    fn moe_graph_arm(&self, i: usize, graph: &mut DecodeGraph, dev: &Dev) -> Result<()> {
        let Some(Some(moe_block)) = self.moe_blocks.get(i) else {
            return Ok(());
        };
        let batch = graph.buffers.batch.max(1);
        let act = &graph.buffers.act_q81_buf[i];
        let ffn_shape = graph.buffers.layer_output[i].shape().clone();

        // 1. FFN norm into staging
        dev.rms_norm_into(
            &graph.buffers.layer_output[i],
            &**moe_block.ffn_norm.weight.storage(),
            moe_block.ffn_norm.eps,
            &graph.buffers.norm_buf[i],
            &ffn_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;
        let normed: &Storage = &graph.buffers.norm_buf[i];

        // 2. Router gate GEMV [batch, n_expert]
        linear_into(
            &dev,
            normed,
            moe_block.moe.router.gate.weight(),
            &graph.buffers.moe_gate_logits[i],
            act,
        )?;

        // 3. Top-K routing on-device
        let num_experts = moe_block.moe.router.num_experts;
        let top_k = moe_block.moe.router.top_k.min(num_experts).max(1);
        let (route_mode, bias_rocm) = match moe_block.moe.router.kind {
            grim_nn::moe::RouterKind::SoftmaxTopK | grim_nn::moe::RouterKind::SoftmaxTopKRenorm => {
                (moe_block.moe.router.softmax_route_mode(), None)
            }
            grim_nn::moe::RouterKind::SigmoidTopKWithBias => {
                let b_rocm = moe_block.moe.router.correction_bias.as_ref().and_then(|b| {
                    b.storage()
                        .as_ref()
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>()
                });
                (2, b_rocm)
            }
        };

        dev.moe_route_topk_on_device(
            &graph.buffers.moe_gate_logits[i],
            bias_rocm,
            &graph.buffers.moe_route_tokens,
            &graph.buffers.moe_route_experts,
            &graph.buffers.moe_route_weights,
            batch,
            num_experts,
            top_k,
            route_mode,
            // Mirrors the eager-GPU path: upstream's `norm_w`. A no-op for the
            // renormalized softmax mode (route_mode 3 already sums to 1), but
            // required for sigmoid gating.
            moe_block.moe.router.renorm,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("moe route: {e}")))?;

        // 4. Resident scratch + stacked weights (cache hit after warmup)
        let experts = (0..num_experts)
            .map(|e| crate::shared_moe::MoeExpert {
                gate: moe_block.moe.experts.gate[e].clone(),
                up: moe_block.moe.experts.up[e].clone(),
                down: moe_block.moe.experts.down[e].clone(),
            })
            .collect::<Vec<_>>();

        // Global / layer charon cache: ensure resident weights
        static CHARON_CACHES: std::sync::OnceLock<
            std::sync::Mutex<
                std::collections::HashMap<usize, std::sync::Arc<crate::shared_moe::CharonCache>>,
            >,
        > = std::sync::OnceLock::new();
        let caches =
            CHARON_CACHES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let cache = {
            let mut guard = caches.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .entry(i)
                .or_insert_with(|| std::sync::Arc::new(crate::shared_moe::CharonCache::new()))
                .clone()
        };

        let (_, _, _, gate_buf, up_buf, down_buf) = crate::shared_moe::ensure_charon_scratch(
            dev.ordinal(),
            batch,
            top_k,
            &experts,
            &cache,
        )?;

        let norm_rocm = dst_downcast(normed)?;
        dev.moe_fused_dispatch_resident_routing_into(
            norm_rocm,
            gate_buf.as_ref(),
            up_buf.as_ref(),
            down_buf.as_ref(),
            &graph.buffers.moe_route_tokens,
            &graph.buffers.moe_route_experts,
            &graph.buffers.moe_route_weights,
            batch * top_k,
            &graph.buffers.moe_out[i],
            self.cfg.hidden_size,
            experts[0].gate.weight.shape().dim(0).unwrap_or(0),
            moe_block.moe.routed_scaling_factor,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("moe dispatch: {e}")))?;

        // 5. Residual add in place
        add_graph(
            &graph.buffers.layer_output[i],
            &graph.buffers.moe_out[i],
            &graph.buffers.layer_output[i],
            &dev,
        )?;

        // Publish to next layer or head_input
        let n_layers = graph.buffers.layer_input.len();
        let dst: &Storage = if i + 1 < n_layers {
            &graph.buffers.layer_input[i + 1]
        } else {
            &graph.buffers.head_input
        };
        publish_into(&dev, dst, &graph.buffers.layer_output[i])?;
        Ok(())
    }
}

impl DecodeGraphModel for Llama {
    /// Convert every K-quant linear to u4 lanes now (see prewarm_lane_weights).
    fn prewarm_lane_weights(&self) -> Result<()> {
        let dev = dev_for_llama(self)?;
        let mut weights: Vec<&grim_tensor::Tensor> = Vec::new();
        for b in &self.layers {
            for l in [
                Some(&b.wq),
                Some(&b.wk),
                Some(&b.wv),
                b.g_proj.as_ref(),
                b.w_gate.as_ref(),
                b.w_up.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                weights.push(l.weight());
            }
            weights.push(&b.wo.weight());
            if let Some(d) = b.w_down.as_ref() {
                weights.push(&d.weight());
            }
        }
        weights.push(&self.output.weight());
        prewarm_lane_weights_for(&dev, weights)
    }

    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        let dev = dev_for_llama(self)?;
        // Refuse capture for any arena whose DEVICE-TOTAL kernel pair does not
        // exist. Asked of the resolved FORMAT, not of an env spelling list: a
        // list has to be extended for every new format and answers a different
        // question from the one that matters (the eager kernels exist for K2V4;
        // the capturable pair does not).
        refuse_uncapturable_kv_arena(&self.device)?;
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_kv_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_heads;

        let (n_expert, top_k) = self
            .moe_blocks
            .iter()
            .find_map(|mb| {
                mb.as_ref()
                    .map(|m| (m.moe.router.num_experts, m.moe.router.top_k))
            })
            .unwrap_or((0, 0));

        let buffers = DecodeGraphBuffers::allocate(
            &dev,
            self.layers.len(),
            hidden,
            // Non-hybrid call site: the branch width IS n_q here, so
            // behaviour is unchanged for it.
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            n_expert,
            top_k,
            0,
            0,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        let ords: Vec<usize> = buffers.layer_devices.clone();
        let mut graph = DecodeGraph::new(&dev, buffers, stream);
        // A6: derive the per-device capture segments from the placement the
        // buffers were allocated with. Single-device models get one segment
        // and stay on the legacy single-graph path (split_capture() == false).
        graph.set_layer_devices(&ords);
        Ok(graph)
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_llama(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        // Embedding gather
        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        // M2/PM-3 emitter (condition 1a): one node per model-level launch, only
        // inside the capture bracket — warmups run this same code with
        // capturing=false and must not push duplicate nodes. Each layer emits
        // an ATTENTION block node plus its FFN node (GEMM, or MOE_DISPATCH when
        // the layer is an MoE block); the per-launch refinement inside
        // `forward_graph` is follow-on work.
        let mut emit_last: u32 = u32::MAX;
        if graph.emitter.is_some() && graph.capturing {
            let seg0 = graph
                .segments
                .first()
                .map(|s| s.device)
                .unwrap_or(dev.ordinal());
            emit_last = graph.emit_node(
                grim_backend_rocm::task_graph::op::ELEMENTWISE,
                [
                    hidden as u32,
                    batch as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                &[
                    (
                        graph.buffers.token_ids_dev.device_ptr_u64().unwrap_or(0),
                        graph.buffers.token_ids_dev.bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_IN,
                    ),
                    (
                        graph.buffers.layer_input[0].device_ptr_u64().unwrap_or(0),
                        graph.buffers.layer_input[0].bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                    ),
                ],
                &[],
                seg0 as u8,
            );
        }

        // Forward all layers
        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward_graph(i, &graph.buffers, &dev)?;

            if graph.emitter.is_some() && graph.capturing {
                let ord = dev.ordinal() as u8;
                let blk = graph.emit_node(
                    grim_backend_rocm::task_graph::op::ATTENTION,
                    [
                        self.cfg.head_dim as u32,
                        self.cfg.num_heads as u32,
                        self.cfg.num_kv_heads as u32,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ],
                    &[
                        (
                            graph.buffers.layer_input[i].device_ptr_u64().unwrap_or(0),
                            graph.buffers.layer_input[i].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_IN,
                        ),
                        (
                            graph.buffers.k_arena[i].device_ptr_u64().unwrap_or(0),
                            graph.buffers.k_arena[i].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::SCRATCH,
                        ),
                        (
                            graph.buffers.v_arena[i].device_ptr_u64().unwrap_or(0),
                            graph.buffers.v_arena[i].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::SCRATCH,
                        ),
                        (
                            graph.buffers.layer_output[i].device_ptr_u64().unwrap_or(0),
                            graph.buffers.layer_output[i].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                        ),
                    ],
                    &[emit_last],
                    ord,
                );
                emit_last = match self.moe_blocks.get(i) {
                    // An MoE layer's FFN is the dispatch itself: routing triple
                    // plus the per-layer output staging.
                    Some(Some(moe_block)) => graph.emit_node(
                        grim_backend_rocm::task_graph::op::MOE_DISPATCH,
                        // params[0] = the expert banks' QuantFormat (the
                        // coverage axis), params[5] = num_experts,
                        // params[6] = top_k — the slots the ring's MOE
                        // binding reads. The GEOMETRY slots stay 0: the node
                        // is descriptive, and the ring refuses a node it
                        // cannot bind (the same contract the FFN node
                        // follows).
                        {
                            let mut p = [0u32; 16];
                            p[0] = moe_block
                                .moe
                                .experts
                                .gate
                                .first()
                                .map(|g| gemm_quant_param(g.weight()))
                                .unwrap_or(0);
                            p[5] = moe_block.moe.router.num_experts as u32;
                            p[6] = moe_block.moe.router.top_k as u32;
                            p
                        },
                        &[
                            (
                                graph.buffers.norm_buf[i].device_ptr_u64().unwrap_or(0),
                                graph.buffers.norm_buf[i].bytes() as u64,
                                grim_backend_rocm::task_graph::arg_role::ACT_IN,
                            ),
                            (
                                graph.buffers.moe_gate_logits[i]
                                    .device_ptr_u64()
                                    .unwrap_or(0),
                                graph.buffers.moe_gate_logits[i].bytes() as u64,
                                grim_backend_rocm::task_graph::arg_role::SCRATCH,
                            ),
                            (
                                graph
                                    .buffers
                                    .moe_route_weights
                                    .device_ptr_u64()
                                    .unwrap_or(0),
                                graph.buffers.moe_route_weights.bytes() as u64,
                                grim_backend_rocm::task_graph::arg_role::SCRATCH,
                            ),
                            (
                                graph.buffers.moe_out[i].device_ptr_u64().unwrap_or(0),
                                graph.buffers.moe_out[i].bytes() as u64,
                                grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                            ),
                        ],
                        &[blk],
                        ord,
                    ),
                    // No FFN at all (embedding-only / ffn_disabled layers) —
                    // nothing launched, so nothing to emit.
                    _ if layer.ffn_disabled => blk,
                    _ => {
                        // The coverage table's QuantFormat axis: the FFN
                        // node's GEMMs share the block's down-projection
                        // weight format (gate/up/down are one checkpoint
                        // quantization for every in-tree Llama).
                        //
                        // M4: this node also carries EXECUTABLE geometry —
                        // the three operands the ring binds by role, plus
                        // N/K/M in params[1..4]. `gemm_params_geom`'s N/K/M
                        // are what make the node runnable rather than
                        // descriptive; a node with no down projection stays
                        // descriptive (N = 0), and the ring's plan builder
                        // refuses any node it cannot bind.
                        let ffn_geom = layer.w_down.as_ref().and_then(|d| {
                            let weight = d.weight();
                            let k = graph.buffers.activated_buf[i]
                                .shape()
                                .dims()
                                .last()
                                .copied()
                                .unwrap_or(0) as u32;
                            let n = weight.shape().dim(0).unwrap_or(0) as u32;
                            let m = graph.buffers.batch.max(1) as u32;
                            let ws = rocm_storage(weight).ok()?;
                            Some((
                                gemm_params_geom(gemm_quant_param(weight), n, k, m),
                                (
                                    ws.device_ptr_u64().unwrap_or(0),
                                    ws.bytes() as u64,
                                    grim_backend_rocm::task_graph::arg_role::WEIGHT,
                                ),
                            ))
                        });
                        let (ffn_params, ffn_weight_arg) = ffn_geom.unwrap_or((
                            gemm_params(0, 0),
                            (0u64, 0u64, grim_backend_rocm::task_graph::arg_role::SCRATCH),
                        ));
                        graph.emit_node(
                            grim_backend_rocm::task_graph::op::GEMM,
                            ffn_params,
                            &[
                                (
                                    graph.buffers.activated_buf[i].device_ptr_u64().unwrap_or(0),
                                    graph.buffers.activated_buf[i].bytes() as u64,
                                    grim_backend_rocm::task_graph::arg_role::ACT_IN,
                                ),
                                ffn_weight_arg,
                                (
                                    graph.buffers.norm_buf[i].device_ptr_u64().unwrap_or(0),
                                    graph.buffers.norm_buf[i].bytes() as u64,
                                    grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                                ),
                            ],
                            &[blk],
                            ord,
                        )
                    }
                };
            }

            if self.moe_blocks.get(i).map_or(false, |m| m.is_some()) {
                self.moe_graph_arm(i, graph, &dev)?;
            }
        }

        self.head_graph(graph, &dev)?;
        if graph.emitter.is_some() && graph.capturing {
            let ord = dev.ordinal() as u8;
            emit_last = graph.emit_node(
                grim_backend_rocm::task_graph::op::NORM,
                [
                    self.cfg.hidden_size as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                &[(
                    graph.buffers.head_input.device_ptr_u64().unwrap_or(0),
                    graph.buffers.head_input.bytes() as u64,
                    grim_backend_rocm::task_graph::arg_role::ACT_IN,
                )],
                &[emit_last],
                ord,
            );
            let _ = graph.emit_node(
                grim_backend_rocm::task_graph::op::GEMM,
                gemm_params(
                    gemm_quant_param(self.output.weight()),
                    self.cfg.vocab_size as u32,
                ),
                &[(
                    graph.buffers.head_output.device_ptr_u64().unwrap_or(0),
                    graph.buffers.head_output.bytes() as u64,
                    grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                )],
                &[emit_last],
                ord,
            );
        }

        Ok(())
    }

    /// M2 extraction: the MoE FFN arm of `forward_capture`, so the interpreter
    /// can dispatch a layer's block identically to what capture records.
    /// No-op for a non-MoE layer.

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_llama(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        // M5 Step 4: If ring_context is present or GRIM_TASK_RING is enabled and the model
        // has a published task graph, dispatch via the persistent task ring executor.
        if (std::env::var_os("GRIM_TASK_RING").is_some() || graph.ring_context.is_some())
            && graph.buffers.emitted_task_graph.is_some()
        {
            if let Some(mut ring) = graph.ring_context.take() {
                let res = self.forward_interpret_ir_ring(graph, token_id, &mut ring);
                graph.ring_context = Some(ring);
                res?;
                return Ok(());
            } else {
                let rocm_dev = grim_backend_rocm::RocmDevice::shared(dev.ordinal());
                if let Some(ir) = &graph.buffers.emitted_task_graph {
                    if let Ok(Some(mut ring)) =
                        grim_backend_rocm::kernels::task_ring::TaskRingContext::from_graph(
                            &rocm_dev, ir,
                        )
                    {
                        self.forward_interpret_ir_ring(graph, token_id, &mut ring)?;
                        graph.ring_context = Some(ring);
                        return Ok(());
                    }
                }
            }
        }

        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        // The replay runs on the graph's POOL stream. The caller's first D2H is
        // a synchronous `hipMemcpy`, stream-ordered on the NULL stream, which
        // does NOT wait for that pool stream — so a logits readback raced
        // kernels still in flight. Qwen35's `forward_replay` has synced every
        // participating device since its split landed; Llama's never did,
        // which is why its readbacks only stopped faulting under
        // `AMD_SERIALIZE_KERNEL=3` — serialization was supplying the missing
        // ordering. Sync the same device set Qwen35 syncs.
        if graph.segments.len() <= 1 && !graph.stream.is_null() {
            let active = dev.active_stream();
            if active != graph.stream {
                unsafe {
                    thread_local! {
                        static QWEN_REPLAY_EV: std::cell::Cell<*mut std::ffi::c_void> = const { std::cell::Cell::new(std::ptr::null_mut()) };
                    }
                    let ev = QWEN_REPLAY_EV.with(|c| {
                        let mut p = c.get();
                        if p.is_null() {
                            let _ = grim_backend_rocm::hipEventCreate(&mut p);
                            c.set(p);
                        }
                        p
                    });
                    if !ev.is_null() {
                        let _ = grim_backend_rocm::hipEventRecord(ev, graph.stream);
                        let _ = grim_backend_rocm::hipStreamWaitEvent(active, ev, 0);
                    } else {
                        let _ = grim_backend_rocm::hipStreamSynchronize(graph.stream);
                    }
                }
            }
        } else {
            for ord in dedup_ords(&graph.buffers.layer_devices, Some(dev.ordinal())) {
                grim_backend_rocm::RocmDevice::shared(ord).synchronize();
            }
        }
        Ok(())
    }

    /// M2 interpreter (Llama): per-node dispatch through the same launchers
    /// capture records. ELEMENTWISE -> embedding gather; ATTENTION -> the
    /// layer's block launcher + its MoE arm; GEMM / MOE_DISPATCH / NORM nodes
    /// are SERVED by those block/head launchers (the emitter emits one node
    /// per logical stage, and Llama's launchers are block-granular — per-op
    /// splitting of `forward_graph` is follow-on refinement, and the ledger
    /// here is explicit about which nodes a launcher serves). A FALLBACK node
    /// in the IR invokes the fallback contract: the whole step runs through
    /// the ordinary launcher path (this walk with capture off).
    fn forward_interpret_ir(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        self.interpret_ir(graph, token_id, None)
    }

    /// M4: the same walk with the GEMM nodes routed to the task ring.
    fn forward_interpret_ir_ring(
        &self,
        graph: &mut DecodeGraph,
        token_id: u32,
        ring: &mut grim_backend_rocm::kernels::task_ring::TaskRingContext,
    ) -> Result<()> {
        self.interpret_ir(graph, token_id, Some(ring))
    }

    /// The shared IR walk. `ring = None` is the M2 route (GEMM nodes are served
    /// by the block launchers and the head stage); `Some` routes each GEMM node
    /// to the persistent wave instead — ONE launch for the whole set, with every
    /// other node still on its launcher.
    fn interpret_ir(
        &self,
        graph: &mut DecodeGraph,
        token_id: u32,
        mut ring: Option<&mut grim_backend_rocm::kernels::task_ring::TaskRingContext>,
    ) -> Result<()> {
        let Some(ir) = graph.buffers.emitted_task_graph.clone() else {
            return Err(grim_core::error::Error::Backend(
                "interpret: no published task graph; capture first".into(),
            ));
        };
        let dev = dev_for_llama(self)?;
        if ir
            .caps
            .opcodes
            .contains(&grim_backend_rocm::task_graph::op::FALLBACK)
        {
            return self.forward_capture(graph, token_id);
        }
        let pos = graph.buffers.current_pos;
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        let mut next_layer = 0usize;
        let n_layers = self.layers.len();
        // M4: which entry of the ring plan the next GEMM node takes. The plan is
        // derived from THIS IR in node order, so the two counters walk together;
        // a GEMM node the plan did not take simply has no plan slot.
        let mut ring_idx = 0usize;
        let mut ring_norm_idx = 0usize;
        // M6: the cross-device handoff counter, same identity-match discipline.
        let mut ring_peer_idx = 0usize;
        // PM-6: the Q8_0 dot4 counter, same identity-match discipline.
        let mut ring_dot4_idx = 0usize;
        let trace = std::env::var_os("GRIM_IR_TRACE").is_some();
        grim_backend_rocm::task_graph_exec::execute(&ir, |idx, node| {
            match node.opcode {
                grim_backend_rocm::task_graph::op::ELEMENTWISE => {
                    // Feed THIS step's token, exactly as `forward_replay` does:
                    // the gather reads `token_ids_dev` and capture is the only
                    // thing that had ever written it. Without this the
                    // interpreter re-embedded whatever token the last capture
                    // recorded — bit-exact on step 0, wrong on every step
                    // after it. Kept HERE (inside the ELEMENTWISE arm) rather
                    // than hoisted above the walk: hoisting it moves this
                    // write ahead of `write_pos_all_segments` and the oracle
                    // then faults in the interpret arm (recorded in the plan).
                    crate::lfm2_graph::write_embedding_to_buffer(
                        &dev,
                        &graph.buffers.token_ids_dev,
                        token_id,
                    )?;
                    let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
                    let hidden = self.cfg.hidden_size;
                    let batch = graph.buffers.batch.max(1);
                    dev.launch_embedding_gather_dev_idx(
                        w,
                        &graph.buffers.layer_input[0],
                        &graph.buffers.token_ids_dev,
                        hidden,
                        batch * hidden,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("interpret embed: {e}"))
                    })?;
                    Ok(())
                }
                grim_backend_rocm::task_graph::op::ATTENTION => {
                    let i = next_layer;
                    next_layer += 1;
                    if i >= n_layers {
                        return Err(grim_core::error::Error::Backend(format!(
                            "interpret: IR has more ATTENTION nodes ({}) than layers ({n_layers})",
                            i + 1
                        )));
                    }
                    self.layers[i].forward_graph(i, &mut graph.buffers, &dev)?;
                    if self.moe_blocks.get(i).map_or(false, |m| m.is_some()) {
                        self.moe_graph_arm(i, graph, &dev)?;
                    }
                    Ok(())
                }
                // M4: with a ring context, the GEMM nodes go to the wave
                // (ONE launch for the whole set); without one they are served
                // by the block launcher (ATTENTION's dispatch) or by
                // `head_graph` after the walk. MOE_DISPATCH and NORM have no
                // per-node launcher here either way.
                grim_backend_rocm::task_graph::op::GEMM => {
                    if let Some(ring) = ring.as_mut() {
                        // Match the node against the plan BY IDENTITY (its
                        // emitter index), not by a count of GEMM nodes seen: a
                        // GEMM the plan could not bind (the Q6_K head, say)
                        // occupies no slot, so counting desyncs on the very first
                        // skipped node.
                        //
                        // A node that is not the plan's next entry was SKIPPED
                        // by the plan and stays on its launcher — skipping is the
                        // plan's job, so it is not an error here. What would be
                        // an error is the walk finishing without consuming the
                        // plan exactly; that check runs after the walk.
                        if let Some(g) = ring.plan().gemms.get(ring_idx) {
                            if g.ir_node == idx {
                                ring_idx += 1;
                                ring.enqueue_gemm(&dev, g).map_err(|e| {
                                    grim_core::error::Error::Backend(format!("interpret ring: {e}"))
                                })?;
                            }
                        }
                    }
                    Ok(())
                }
                grim_backend_rocm::task_graph::op::NORM => {
                    // Same identity match as the GEMM arm. A NORM the plan could
                    // not bind stays on the launcher — which for the head means
                    // the norm still runs in `head_graph` below.
                    if let Some(ring) = ring.as_mut() {
                        match ring.norms().get(ring_norm_idx).copied() {
                            Some(nrm) if nrm.ir_node == idx => {
                                ring_norm_idx += 1;
                                ring.enqueue_norm(&dev, &nrm).map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "interpret ring norm: {e}"
                                    ))
                                })?;
                            }
                            Some(nrm) => {
                                return Err(grim_core::error::Error::Backend(format!(
                                    "interpret ring: NORM node {idx} is not the plan's next \
                                     entry ({}) — the IR and the ring plan disagree",
                                    nrm.ir_node
                                )));
                            }
                            // `None` means the plan has no further entries, so
                            // THIS node was skipped by it. Skipping is the plan's
                            // job, not an error; the after-walk check below is
                            // what catches a plan entry that no node claimed.
                            None => {}
                        }
                    }
                    Ok(())
                }
                grim_backend_rocm::task_graph::op::MOE_DISPATCH => Ok(()),
                // M6: the cross-device handoff. Identity-matched against the
                // plan's `peers` exactly like the GEMM and NORM arms, so a node
                // the plan could not bind (no PEER operand) stays on its
                // launcher instead of being silently counted.
                grim_backend_rocm::task_graph::op::PEER_COPY => {
                    if let Some(ring) = ring.as_mut() {
                        match ring.plan().peers().get(ring_peer_idx).copied() {
                            Some(p) if p.ir_node == idx => {
                                ring_peer_idx += 1;
                                ring.enqueue_peer_copy(&dev, &p).map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "interpret ring peer copy: {e}"
                                    ))
                                })?;
                            }
                            Some(p) => {
                                return Err(grim_core::error::Error::Backend(format!(
                                    "interpret ring: PEER_COPY node {idx} is not the plan's next \
                                     entry ({}) — the IR and the ring plan disagree",
                                    p.ir_node
                                )));
                            }
                            None => {}
                        }
                    }
                    Ok(())
                }
                // PM-6: the Q8_0 dot4 GEMV. Identity-matched against the plan's
                // `q8_dot4s` exactly like the GEMM and PEER_COPY arms, so a node
                // the plan could not bind (a weight that is not Q8_0, a K that
                // is not a whole number of 32-element blocks) stays on its
                // launcher instead of being silently counted.
                grim_backend_rocm::task_graph::op::Q8_0_DOT4 => {
                    if let Some(ring) = ring.as_mut() {
                        match ring.plan().q8_dot4s().get(ring_dot4_idx).copied() {
                            Some(g) if g.ir_node == idx => {
                                ring_dot4_idx += 1;
                                ring.enqueue_q8_dot4(&dev, &g).map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "interpret ring q8_0 dot4: {e}"
                                    ))
                                })?;
                            }
                            Some(g) => {
                                return Err(grim_core::error::Error::Backend(format!(
                                    "interpret ring: Q8_0_DOT4 node {idx} is not the plan's next \
                                     entry ({}) — the IR and the ring plan disagree",
                                    g.ir_node
                                )));
                            }
                            None => {}
                        }
                    }
                    Ok(())
                }
                other => Err(grim_core::error::Error::Backend(format!(
                    "interpret: Llama cannot dispatch opcode {other} per node"
                ))),
            }?;
            // A device fault is reported asynchronously, so a node boundary is
            // only a location if the queue is drained at it. Opt-in (trace
            // mode): without this, a fault inside node k's kernels is reported
            // during node k+n's launches and the trace names the wrong node.
            if trace {
                dev.synchronize();
            }
            Ok(())
        })?;
        if next_layer != n_layers {
            return Err(grim_core::error::Error::Backend(format!(
                "interpret: dispatched {next_layer} layers but the model has {n_layers}                  — the IR does not describe this model's walk"
            )));
        }
        // M4: the walk must have consumed the ring plan EXACTLY. Skipped nodes
        // are fine; a plan entry no GEMM node claimed means the IR the plan was
        // built from is not the IR that was walked.
        if let Some(ring) = ring {
            let want = ring.plan().len();
            if ring_idx != want {
                return Err(grim_core::error::Error::Backend(format!(
                    "interpret ring: the walk claimed {ring_idx} of {want} plan entries —                      the IR and the ring plan disagree"
                )));
            }
            let want_n = ring.norms().len();
            if ring_norm_idx != want_n {
                return Err(grim_core::error::Error::Backend(format!(
                    "interpret ring: the walk claimed {ring_norm_idx} of {want_n} NORM plan \
                     entries — the IR and the ring plan disagree"
                )));
            }
            let want_p = ring.plan().peers().len();
            if ring_peer_idx != want_p {
                return Err(grim_core::error::Error::Backend(format!(
                    "interpret ring: the walk claimed {ring_peer_idx} of {want_p} PEER_COPY \
                     plan entries — the IR and the ring plan disagree"
                )));
            }
            let want_d = ring.plan().q8_dot4s().len();
            if ring_dot4_idx != want_d {
                return Err(grim_core::error::Error::Backend(format!(
                    "interpret ring: the walk claimed {ring_dot4_idx} of {want_d} Q8_0_DOT4 \
                     plan entries — the IR and the ring plan disagree"
                )));
            }
        }
        self.head_graph(graph, &dev)?;
        // Same seam `forward_replay` closes: the caller's first D2H is
        // NULL-stream ordered and must not race these launches.
        if graph.segments.len() <= 1 && !graph.stream.is_null() {
            let active = dev.active_stream();
            if active != graph.stream {
                unsafe {
                    thread_local! {
                        static QWEN_REPLAY_EV: std::cell::Cell<*mut std::ffi::c_void> = const { std::cell::Cell::new(std::ptr::null_mut()) };
                    }
                    let ev = QWEN_REPLAY_EV.with(|c| {
                        let mut p = c.get();
                        if p.is_null() {
                            let _ = grim_backend_rocm::hipEventCreate(&mut p);
                            c.set(p);
                        }
                        p
                    });
                    if !ev.is_null() {
                        let _ = grim_backend_rocm::hipEventRecord(ev, graph.stream);
                        let _ = grim_backend_rocm::hipStreamWaitEvent(active, ev, 0);
                    } else {
                        let _ = grim_backend_rocm::hipStreamSynchronize(graph.stream);
                    }
                }
            }
        } else {
            for ord in dedup_ords(&graph.buffers.layer_devices, Some(dev.ordinal())) {
                grim_backend_rocm::RocmDevice::shared(ord).synchronize();
            }
        }
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
        valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        let caches = session
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<Option<crate::block::LlamaLayerCache>>>())
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid LlamaLayerCache in session".into(),
                )
            })?;

        if caches.len() != self.layers.len() {
            return Err(grim_core::error::Error::Session(format!(
                "eager_kv_seed_sources: {} caches != {} layers",
                caches.len(),
                self.layers.len()
            )));
        }

        let mut out = Vec::with_capacity(self.layers.len());
        for cache in caches.iter() {
            let (k_dev, v_dev) = match cache {
                Some(c) => (&c.k_device, &c.v_device),
                None => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: missing layer cache".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let (k_st, v_st) = match (k_dev.as_deref(), v_dev.as_deref()) {
                (Some(k), Some(v)) => (k, v),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: missing device KV arenas".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let (k_rocm, v_rocm) = match (as_rocm(k_st), as_rocm(v_st)) {
                (Ok(k), Ok(v)) => (k, v),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV arenas not ROCm-resident".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let kv_stride = k_rocm.shape().dims().last().copied().unwrap_or(0);
            if kv_stride == 0 {
                if valid_rows > 0 {
                    return Err(grim_core::error::Error::Session(
                        "eager_kv_seed_sources: zero-width KV arena".into(),
                    ));
                }
                out.push(None);
                continue;
            }

            let (k_ptr, v_ptr) = match (k_rocm.device_ptr_u64(), v_rocm.device_ptr_u64()) {
                (Some(k), Some(v)) if k != 0 && v != 0 => (k as *const f32, v as *const f32),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV arenas have no device pointer".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            out.push(Some(EagerKvSource {
                k_dev: k_ptr,
                v_dev: v_ptr,
                prefill_len: valid_rows,
                kv_stride,
                src_elem_bytes: if k_rocm.dtype().arith == grim_tensor::ArithType::F16 {
                    2
                } else {
                    4
                },
                k_scales_dev: None,
                v_scales_dev: None,
                gdl_state: None,
                device_ordinal: 0,
                _anchor: std::marker::PhantomData,
            }));
        }

        Ok(out)
    }
}

// ─── DecodeGraphModel implementation for LFM2 ──────────────────────────────

impl DecodeGraphModel for crate::lfm2::Lfm2 {
    /// Convert every K-quant linear to u4 lanes now (see the Qwen35 impl and
    /// prewarm_lane_weights_for): the first decode step would otherwise pay
    /// the conversions on the critical path.
    fn prewarm_lane_weights(&self) -> Result<()> {
        let ordinal = match &self.device {
            grim_tensor::Device::Rocm(o) => *o,
            _ => return Ok(()),
        };
        let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
        let mut weights: Vec<&grim_tensor::Tensor> = Vec::new();
        for b in &self.layers {
            for l in [
                b.wq.as_ref(),
                b.wk.as_ref(),
                b.wv.as_ref(),
                b.wo.as_ref(),
                b.shortconv_in_proj.as_ref(),
                b.shortconv_out_proj.as_ref(),
                b.gdl_b_proj.as_ref(),
                b.gdl_w_proj.as_ref(),
                b.gdl_f_proj.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                weights.push(l.weight());
            }
            weights.push(&b.ffn_gate.weight());
            weights.push(&b.ffn_up.weight());
            weights.push(&b.ffn_down.weight());
        }
        prewarm_lane_weights_for(&dev, weights)
    }

    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        self.get_or_create_decode_graph(max_ctx, batch)
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        self.forward_capture(graph, token_id)
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        self.forward_replay(graph, token_id)
    }

    /// M5 (PM-5 gap): the LFM2's IR walk. The LFM2 used to publish NO task
    /// graph at all — `lfm2_graph.rs`'s capture walk made no `emit_node`
    /// calls — so the coverage table had no LFM2 row and the ring had nothing
    /// to bind. The emitter and this walk land together.
    fn forward_interpret_ir(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        self.lfm2_interpret_ir(graph, token_id)
    }

    fn attach_decode_graph_arenas(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        buffers: &grim_backend_rocm::DecodeGraphBuffers,
    ) -> Result<()> {
        let caches = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<Option<crate::lfm2::Lfm2LayerCache>>>())
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid Lfm2LayerCache in session".into(),
                )
            })?;

        let mut kv_idx = 0;
        for (i, cache_opt) in caches.iter_mut().enumerate() {
            let Some(cache) = cache_opt.as_mut() else { continue };
            if let crate::lfm2::Lfm2LayerCache::Attention { k_dev, v_dev, .. } = cache {
                if kv_idx < buffers.k_arena.len() {
                    let k_rocm = &buffers.k_arena[kv_idx];
                    let v_rocm = &buffers.v_arena[kv_idx];
                    if let (Some(k_ptr), Some(v_ptr)) = (k_rocm.device_ptr(), v_rocm.device_ptr()) {
                        let ord = buffers
                            .layer_devices
                            .get(i)
                            .copied()
                            .unwrap_or_else(|| k_rocm.device_ordinal() as usize);
                        unsafe {
                            let k_view = grim_backend_rocm::RocmStorageView::from_raw_unowned(
                                k_ptr,
                                k_rocm.bytes(),
                                k_rocm.shape().clone(),
                                k_rocm.dtype(),
                                k_rocm.provenance(),
                                ord,
                            );
                            let v_view = grim_backend_rocm::RocmStorageView::from_raw_unowned(
                                v_ptr,
                                v_rocm.bytes(),
                                v_rocm.shape().clone(),
                                v_rocm.dtype(),
                                v_rocm.provenance(),
                                ord,
                            );
                            *k_dev = Some(Box::new(grim_tensor::Tensor::new(
                                std::sync::Arc::new(k_view),
                                k_rocm.shape().clone(),
                                k_rocm.dtype(),
                                k_rocm.provenance(),
                                grim_tensor::Device::Rocm(ord),
                            )));
                            *v_dev = Some(Box::new(grim_tensor::Tensor::new(
                                std::sync::Arc::new(v_view),
                                v_rocm.shape().clone(),
                                v_rocm.dtype(),
                                v_rocm.provenance(),
                                grim_tensor::Device::Rocm(ord),
                            )));
                        }
                    }
                    kv_idx += 1;
                }
            }
        }
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
        valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        let caches = session
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<Option<crate::lfm2::Lfm2LayerCache>>>())
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid Lfm2LayerCache in session".into(),
                )
            })?;
        self.eager_kv_seed_sources(caches, valid_rows)
    }

    fn eager_conv_seed_rings<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
    ) -> Result<Vec<Option<ConvRingSeed<'a>>>> {
        let caches = session
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<Option<crate::lfm2::Lfm2LayerCache>>>())
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid Lfm2LayerCache in session".into(),
                )
            })?;
        let mut out = Vec::with_capacity(self.layers.len());
        for (layer, cache) in self.layers.iter().zip(caches.iter()) {
            let Some(crate::lfm2::Lfm2LayerCache::ShortConv { host, .. }) = cache else {
                out.push(None);
                continue;
            };
            // in_proj outputs 3*h_dim (b, c, x); conv kernel taps l_cache with
            // ring depth kc = l_cache - 1.
            let out_dim = layer
                .shortconv_in_proj
                .as_ref()
                .and_then(|l| l.weight.shape().dim(0).ok())
                .ok_or_else(|| {
                    grim_core::error::Error::Session(
                        "conv cache on layer without shortconv_in_proj".into(),
                    )
                })?;
            if out_dim % 3 != 0 {
                return Err(grim_core::error::Error::Session(
                    "shortconv_in_proj out_dim not divisible by 3".into(),
                ));
            }
            let h_dim = out_dim / 3;
            let l_cache = layer
                .shortconv_conv
                .as_ref()
                .and_then(|c| c.shape().dims().last().copied())
                .ok_or_else(|| {
                    grim_core::error::Error::Session(
                        "conv cache on layer without shortconv_conv".into(),
                    )
                })?;
            let kc = l_cache.saturating_sub(1);
            if host.len() != h_dim * kc {
                return Err(grim_core::error::Error::Session(format!(
                    "conv ring {} != h_dim*kc {}",
                    host.len(),
                    h_dim * kc
                )));
            }
            out.push(Some(ConvRingSeed {
                host,
                h_dim,
                kc,
                _anchor: std::marker::PhantomData,
            }));
        }
        Ok(out)
    }
}

// ─── Qwen3.5 Block Graph Forward ──────────────────────────────────────────

fn dev_for_qwen35(qwen: &Qwen35) -> Result<Arc<Dev>> {
    match &qwen.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

/// The ring dispatch for a recurrent (KDA) layer's KDA STEP.
///
/// The ring's `OP_RECURRENT` arm runs exactly what
/// [`Qwen35Block::forward_graph_recurrent_kda`] runs — the short conv causal
/// step, the batched gated delta rule and the head-norm gate — so the IR walk
/// can dispatch the step to the ring INSTEAD of calling that method. Never
/// both: the step is either the ring's or the block's.
pub struct KdaRingDispatch<'a> {
    /// The ring the step is dispatched to.
    pub ring: &'a mut grim_backend_rocm::kernels::task_ring::TaskRingContext,
    /// The plan's entry for this layer's RECURRENT node.
    pub entry: grim_backend_rocm::kernels::task_ring::TaskRingRecurrent,
}

/// Records each launch a block performs as its own IR node (M7.1).
///
/// The block's launches are named where they HAPPEN — at the call site,
/// immediately after the launch — so the IR cannot drift from the walk: a
/// launch that is not named is a launch the IR does not describe, and the
/// node-count gate catches it.
///
/// The opcodes are the ones the RING can actually execute, and FALLBACK for
/// the rest. A node the ring would run differently is a FALLBACK node, not a
/// node wearing the wrong opcode: the ring's `OP_ATTENTION` arm is NOT the
/// block's arena attention, and its `OP_NORM` arm fixes eps at 1e-5, so
/// naming either for a launch that is not that arm would tell the ring to
/// compute a DIFFERENT answer.
///
/// `deps` chains the nodes in launch order, so the IR is a total chain and
/// the walk's dependency order is the launch order.
pub struct LaunchEmitter<'a> {
    emitter: &'a mut Option<grim_backend_rocm::task_graph::TaskGraphBuilder>,
    /// The node the next launch depends on.
    prev: u32,
    /// The device ordinal the launches run on.
    dev_ord: u8,
    /// How many launches have been named.
    pub count: usize,
}

impl<'a> LaunchEmitter<'a> {
    /// A recorder over the graph's emitter, or `None` when emission is off.
    pub fn new(
        emitter: &'a mut Option<grim_backend_rocm::task_graph::TaskGraphBuilder>,
        prev: u32,
        dev_ord: u8,
    ) -> Option<Self> {
        if emitter.is_none() {
            return None;
        }
        Some(Self {
            emitter,
            prev,
            dev_ord,
            count: 0,
        })
    }

    /// Name one launch as its own node, chained to the previous one.
    pub fn launch(
        &mut self,
        opcode: grim_backend_rocm::task_graph::OpCode,
        params: [u32; 16],
        args: &[(u64, u64, u8)],
    ) {
        // The FIRST node in a chain has no dependency. `u32::MAX` is the
        // "no node" sentinel the emitter uses, and passing it as a
        // dependency would index the node table out of bounds.
        let deps: &[u32] = if self.prev == u32::MAX {
            &[]
        } else {
            &[self.prev]
        };
        let node = grim_backend_rocm::decode_graph_buffers::emit_node_into(
            self.emitter,
            opcode,
            params,
            args,
            deps,
            self.dev_ord,
        );
        if node != u32::MAX {
            self.prev = node;
            self.count += 1;
        }
    }

    /// The node the last launch produced — what the NEXT node depends on.
    pub fn last(&self) -> u32 {
        self.prev
    }
}

impl Qwen35Block {
    /// Enqueue all kernels for this Qwen35 block into the decode graph bracket.
    ///
    /// M7.1: `emit` names each launch the block performs as its own IR
    /// node, so the IR describes the walk EXACTLY rather than summarising a
    /// whole block with one node. `None` is the production path (no
    /// emission), and the launches are identical either way — the emitter
    /// only RECORDS what the block already does.
    pub fn forward_graph(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
        ring: Option<&mut KdaRingDispatch<'_>>,
        emit: Option<&mut LaunchEmitter<'_>>,
        next_norm: Option<(&grim_tensor::Tensor, f32)>,
        norm_already_fused: bool,
    ) -> Result<bool> {
        self.forward_graph_with_hadamard(
            layer_idx,
            buffers,
            dev,
            ring,
            emit,
            next_norm,
            norm_already_fused,
            None,
        )
    }

    /// Task 4: the same walk with an optional Hadamard plan threaded through.
    /// `None` is bit-identical to `forward_graph` for plain models.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_graph_with_hadamard(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
        ring: Option<&mut KdaRingDispatch<'_>>,
        emit: Option<&mut LaunchEmitter<'_>>,
        next_norm: Option<(&grim_tensor::Tensor, f32)>,
        norm_already_fused: bool,
        hadamard: Option<&HadamardPlan>,
    ) -> Result<bool> {
        self.forward_graph_with_hadamard_and_loras(
            layer_idx,
            buffers,
            dev,
            ring,
            emit,
            next_norm,
            norm_already_fused,
            hadamard,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_graph_with_hadamard_and_loras(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
        ring: Option<&mut KdaRingDispatch<'_>>,
        mut emit: Option<&mut LaunchEmitter<'_>>,
        next_norm: Option<(&grim_tensor::Tensor, f32)>,
        norm_already_fused: bool,
        _hadamard: Option<&HadamardPlan>,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
        loop_scratch: Option<&crate::decode_graph_loop::LoopGraphScratch>,
    ) -> Result<bool> {
        let batch = buffers.batch.max(1);
        let act = &buffers.act_q81_buf[layer_idx];

        // Task 2.6: fuse the q8_1 quantize into the attention-norm launch
        // when any qkv consumer needs q8_1 — one dual-output kernel
        // (grim_rms_norm_quant_q81_dual) replaces rms_norm + first quantize.
        // Byte-identity to the split path is pinned by
        // rmsnorm_quant_parity::rmsnorm_quant_q81_dual_parity.
        // Under graph capture (emit.is_some()) the dual launch is captured
        // into the HIP graph AND the ring IR is emitted as the SPLIT NORM
        // node (see the fused branch): the ring replays its own split norm
        // (FALLBACK nodes are skipped there), while the captured graph runs
        // the dual — identical results, one fewer launch in the capture.
        // m == 1 only (decode-shaped kernel); impossible when the norm was
        // already fused into the previous Residual 2 add.
        let fuse_norm_quant = self.is_full_attention
            && batch >= 1
            && batch <= 16
            && !norm_already_fused
            && current_hadamard_plan().is_none()
            && _hadamard.is_none()
            && !matches!(
                std::env::var("GRIM_FUSE_NORM_QUANT").as_deref(),
                Ok("0" | "false" | "off")
            )
            && (|| {
                // Exact same predicate the linears will apply later: fuse
                // iff ANY of q/k/v consumes q8_1 (non-q81 consumers ignore
                // the ready flag, so over-fusing is safe).
                for w_opt in [&self.wq, &self.wk, &self.wv] {
                    let t = match w_opt.as_ref() {
                        Some(t) => t,
                        None => return false,
                    };
                    let w = match rocm_storage(t.weight()) {
                        Ok(w) => w,
                        Err(_) => return false,
                    };
                    let n = t.weight().shape().dims().first().copied().unwrap_or(0);
                    if dev.linear_decode_quant_kind(w, batch, n, self.hidden_size).0 {
                        return true;
                    }
                }
                false
            })();

        // 1. RMSNorm into norm_buf (skipped when fused into the preceding layer's Residual 2 add)
        if fuse_norm_quant {
            let norm_w = dst_downcast(self.attn_norm.weight.storage().as_ref())?;
            dev.launch_rms_norm_quant_q81_dual(
                dst_downcast(&buffers.layer_input[layer_idx])?,
                norm_w,
                &buffers.norm_buf[layer_idx],
                act,
                self.hidden_size,
                self.attn_norm.eps,
            )
            .map_err(|e| {
                grim_core::error::Error::Backend(format!("qwen35 fused norm+q81: {e}"))
            })?;
            // Ring IR (M7.1): emit the SPLIT-path NORM node for the ring —
            // the dual launch is a single launch the ring has no arm for,
            // and the ring replays its own split norm, so its IR must keep
            // the NORM node (FALLBACK nodes are skipped there). The
            // captured HIP graph runs the dual instead; the two are
            // byte-identical (rmsnorm_quant_q81_dual_parity).
            if let Some(e) = emit.as_deref_mut() {
                let in_rocm = dst_downcast(&buffers.layer_input[layer_idx])?;
                e.launch(
                    grim_backend_rocm::task_graph::op::NORM,
                    [0, self.hidden_size as u32, batch as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    &[
                        (
                            in_rocm.device_ptr_u64().unwrap_or(0),
                            in_rocm.bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_IN,
                        ),
                        (
                            buffers.norm_buf[layer_idx]
                                .device_ptr_u64()
                                .unwrap_or(0),
                            buffers.norm_buf[layer_idx].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                        ),
                    ],
                );
            }
        } else if !norm_already_fused {
            // Task 5B.5: Attention norm emission through RocmGraphEmitter
            let mut graph_emitter = RocmGraphEmitter {
                dev,
                emit: emit.as_deref_mut(),
            };
            let _ = grim_graph::emit_norm(
                &mut graph_emitter,
                &buffers.layer_input[layer_idx],
                &self.attn_norm.weight,
                &buffers.norm_buf[layer_idx],
                self.attn_norm.eps,
                batch,
                self.hidden_size,
            )?;
        }
        let normed: &Storage = &buffers.norm_buf[layer_idx];

        // M=2 bisect snapshots: under GRIM_M2_LAYER_DUMP, layer 3 copies each
        // full-attention intermediate into its own per-layer slot right after
        // the op that produces it. Shared scratch (norm_buf, q_head_buf,
        // k_buf, v_buf, attn_out_buf) is otherwise only readable for the LAST
        // layer after replay; these copies make layer 3's values readable.
        // Copies are exact D2D, so they cannot change the numbers.
        let m2_dump_layer: usize = std::env::var("GRIM_M2_DUMP_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let m2_dump = std::env::var_os("GRIM_M2_LAYER_DUMP").is_some()
            && layer_idx == m2_dump_layer;
        let m2_dump_slot =
            |slot: usize, src: &grim_backend_rocm::RocmStorage, len: usize| -> Result<()> {
                if !m2_dump {
                    return Ok(());
                }
                let stride = grim_backend_rocm::decode_graph_buffers::M2_DUMP_SLOTS;
                dev.copy_slice_range(&buffers.m2_dump[layer_idx * stride + slot], 0, src, 0, len)
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("m2 dump slot {slot}: {e}"))
                    })
            };
        m2_dump_slot(0, &buffers.norm_buf[layer_idx], batch * self.hidden_size)?;

        let hd = self.head_dim;
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;

        if self.is_full_attention {
            // 2. Full Attention Path: Q, K, V projections
            let fused_qkv = self
                .wqkv_q80_fused
                .as_ref()
                .filter(|_| dot_fused_ok(dev, self.hidden_size) && current_hadamard_plan().is_none() && _hadamard.is_none());

            // T2.2: when the fused GEMV writes q/gate/k/v directly there is no
            // staging row, no slice copies and no Q|gate split for this layer.
            // The AttnQ loop-LoRA reads `q_buf` after the projection, so its
            // presence keeps the staged path.
            let attnq_lora = pass_loras
                .and_then(|bank| bank.get(grim_loops::LoopLoraTarget::AttnQ))
                .is_some();
            let mut qkv_direct = false;

            if let Some(fused) = fused_qkv {
                let norm_rocm = dst_downcast(normed)?;
                let m = buffers.batch.max(1);
                // Task 2.6: when the dual norm kernel already filled `act`,
                // this quantize is redundant — skip it.
                if !fuse_norm_quant {
                    dev.launch_quantize_q8_1(norm_rocm, act, m, self.hidden_size)
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!("qwen35 qkv quant: {e}"))
                        })?;
                }
                // M7.1: the quantize is its own node. The ring has no
                // QUANTIZE arm, so it is a FALLBACK node — a node that
                // names a launch the ring cannot run, which is exactly what
                // the fallback contract says to emit.
                if let Some(e) = emit.as_deref_mut() {
                    e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
                }
                // WI-2 rowwise fused QKV (env-gated): per-row M=1 (re-quantize the
                // normed row, fused GEMV, copy to the output row). Fixed offsets.
                let rowwise_qkv = buffers.batch.max(1) >= 2
                    && matches!(
                        std::env::var("GRIM_KDA_ROWWISE_ATTN").as_deref(),
                        Ok("1" | "on" | "true")
                    );
                if rowwise_qkv {
                    let batch = buffers.batch.max(1);
                    let base = layer_idx * batch;
                    let n_out = fused.n_q + fused.n_k + fused.n_v;
                    let hidden = self.hidden_size;
                    let norm_src = normed;
                    let mut launches = 0u32;
                    for t in 0..batch {
                        dev.copy_slice_range(
                            &buffers.fused_qkv_normed_scratch[base + t],
                            0,
                            norm_src,
                            t * hidden,
                            hidden,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("fused qkv rowwise norm copy: {e}")))?;
                        let nr = as_rocm(&buffers.fused_qkv_normed_scratch[base + t]).unwrap();
                        let ar = as_rocm(&buffers.fused_qkv_act_scratch[base + t]).unwrap();
                        dev.launch_quantize_q8_1(nr, ar, 1, hidden)
                            .map_err(|e| grim_core::error::Error::Backend(format!("fused qkv rowwise quant: {e}")))?;
                        if attnq_lora {
                            dev.launch_fused_qkv_dot4_into(
                                ar,
                                &fused.storage,
                                &buffers.fused_qkv_out_scratch[base + t],
                                fused.n_q,
                                fused.n_k,
                                hidden,
                            )
                            .map_err(|e| grim_core::error::Error::Backend(format!("qwen35 fused qkv rowwise: {e}")))?;
                            dev.copy_slice_range(
                                &buffers.fused_qkv_out[layer_idx],
                                t * n_out,
                                &buffers.fused_qkv_out_scratch[base + t],
                                0,
                                n_out,
                            )
                            .map_err(|e| grim_core::error::Error::Backend(format!("fused qkv rowwise out copy: {e}")))?;
                        } else {
                            grim_backend_rocm::kernels::qkv_attention::launch_dot4_q80_q81_gemv_qkv4(
                                dev,
                                ar,
                                &fused.storage,
                                &buffers.q_head_buf[layer_idx],
                                &buffers.q_gate_buf[layer_idx],
                                &buffers.k_buf[layer_idx],
                                &buffers.v_buf[layer_idx],
                                1,
                                n_out,
                                hidden,
                                fused.n_q,
                                fused.n_k,
                                t,
                            )
                            .map_err(|e| grim_core::error::Error::Backend(format!("qwen35 fused qkv rowwise direct: {e}")))?;
                        }
                        launches += 1;
                    }
                    qkv_direct = !attnq_lora;
                    eprintln!("[rowwise-graph] fused_qkv layer {layer_idx} rows={batch} launches={launches} direct={qkv_direct}");
                } else if attnq_lora {
                dev.launch_fused_qkv_dot4_into(
                    act,
                    &fused.storage,
                    &buffers.fused_qkv_out[layer_idx],
                    fused.n_q,
                    fused.n_k,
                    self.hidden_size,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("qwen35 fused qkv: {e}")))?;
                } else {
                    // T2.2: one GEMV writes q/gate/k/v straight into their
                    // buffers (the epilogue scatter replaces 3 slice copies
                    // per row and the Q|gate split).
                    let n_out = fused.n_q + fused.n_k + fused.n_v;
                    grim_backend_rocm::kernels::qkv_attention::launch_dot4_q80_q81_gemv_qkv4(
                        dev,
                        act,
                        &fused.storage,
                        &buffers.q_head_buf[layer_idx],
                        &buffers.q_gate_buf[layer_idx],
                        &buffers.k_buf[layer_idx],
                        &buffers.v_buf[layer_idx],
                        m,
                        n_out,
                        self.hidden_size,
                        fused.n_q,
                        fused.n_k,
                        0,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("qwen35 fused qkv direct: {e}")))?;
                    qkv_direct = true;
                }
                // M7.1: the fused QKV dot4 is a Q8_0_DOT4_F32ACT node — the
                // ring's arm for the f32-activation Q8_0 GEMV, which is the
                // variant this launch is (the activation is f32 and the arm
                // quantizes it in registers).
                //
                // The geometry the arm needs is m rows of the activation, n
                // output columns, k the reduction width — and the fused
                // projection's n is `n_q + n_k + n_v` (the whole fused
                // output), which is what the launch computes.
                if qkv_direct {
                    // T2.2: the four-output epilogue is not the ring's
                    // single-output Q8_0_DOT4_F32ACT arm, so the captured
                    // launch is the fallback for this node.
                    if let Some(e) = emit.as_deref_mut() {
                        e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
                    }
                } else if let Some(e) = emit.as_deref_mut() {
                    let n_out = (fused.n_q + fused.n_k + fused.n_v) as u32;
                    // M7.4: the node carries the Q8_0 PATH CONTRACT — the
                    // decision made ONCE (by the device) and read from the
                    // SAME place the launcher reads it, so the IR and the
                    // launcher cannot disagree about which path this
                    // projection takes.
                    let path = dev.q8_0_path_contract(self.hidden_size);
                    let mut p = [0u32; 16];
                    p[1] = n_out;
                    p[2] = self.hidden_size as u32;
                    p[3] = m as u32;
                    p[grim_backend_rocm::task_graph::q8_0_path::PARAM_SLOT] = path;
                    e.launch(
                        grim_backend_rocm::task_graph::op::Q8_0_DOT4_F32ACT,
                        p,
                        &[
                            (
                                act.device_ptr_u64().unwrap_or(0),
                                act.bytes() as u64,
                                grim_backend_rocm::task_graph::arg_role::ACT_IN,
                            ),
                            (
                                fused.storage.device_ptr_u64().unwrap_or(0),
                                fused.storage.bytes() as u64,
                                grim_backend_rocm::task_graph::arg_role::WEIGHT,
                            ),
                            (
                                buffers.fused_qkv_out[layer_idx]
                                    .device_ptr_u64()
                                    .unwrap_or(0),
                                buffers.fused_qkv_out[layer_idx].bytes() as u64,
                                grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                            ),
                        ],
                    );
                }

                if !qkv_direct {
                    let staged: &Storage = &buffers.fused_qkv_out[layer_idx];
                    let row_stride = fused.n_q + fused.n_k + fused.n_v;
                    for t in 0..batch {
                        let src_base = t * row_stride;
                        dev.copy_slice_range(
                            &buffers.q_buf[layer_idx],
                            t * fused.n_q,
                            staged,
                            src_base,
                            fused.n_q,
                        )
                        .map_err(grim_core::error::Error::Tensor)?;
                        dev.copy_slice_range(
                            &buffers.k_buf[layer_idx],
                            t * fused.n_k,
                            staged,
                            src_base + fused.n_q,
                            fused.n_k,
                        )
                        .map_err(grim_core::error::Error::Tensor)?;
                        dev.copy_slice_range(
                            &buffers.v_buf[layer_idx],
                            t * fused.n_v,
                            staged,
                            src_base + fused.n_q + fused.n_k,
                            fused.n_v,
                        )
                        .map_err(grim_core::error::Error::Tensor)?;
                    }
                    // M7.1: the three slices are three FALLBACK nodes (the ring
                    // has no COPY arm; its OP_ADD is `out = a + b`, not a copy).
                    if let Some(e) = emit.as_deref_mut() {
                        for _ in 0..(3 * batch) {
                            e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
                        }
                    }
                }
            } else {
                let wq = self.wq.as_ref().ok_or_else(|| {
                    grim_core::error::Error::Backend("missing wq in full attention block".into())
                })?;
                let wk = self.wk.as_ref().ok_or_else(|| {
                    grim_core::error::Error::Backend("missing wk in full attention block".into())
                })?;
                let wv = self.wv.as_ref().ok_or_else(|| {
                    grim_core::error::Error::Backend("missing wv in full attention block".into())
                })?;
                let mut graph_emitter = RocmGraphEmitter {
                    dev,
                    emit: emit.as_deref_mut(),
                };
                // Task 5B.5 Attention block migration: initialize flags from fuse_norm_quant
                // and pass through emit_linear_dedup which returns updated QuantFlags post-launch.
                let flags = grim_graph::QuantFlags {
                    q81_ready: fuse_norm_quant,
                    u4_ready: false,
                };
                // Per-row wq/wk/wv (same env as the other rowwise arms): the
                // batched M-row GEMMs sum in a different order than the M=1
                // GEMVs, which is the first in-window difference at the first
                // window (layer 4 input, rel 7.9e-5).
                let nq = buffers.q_buf[layer_idx].shape().dims().last().copied().unwrap_or(0);
                let nk = buffers.k_buf[layer_idx].shape().dims().last().copied().unwrap_or(0);
                let nv = buffers.v_buf[layer_idx].shape().dims().last().copied().unwrap_or(0);
                let rowwise_qkv_attn = buffers.batch.max(1) >= 2
                    && nk == nv
                    && matches!(
                        std::env::var("GRIM_KDA_ROWWISE_ATTN").as_deref(),
                        Ok("1" | "on" | "true")
                    );
                if rowwise_qkv_attn {
                    let hid = self.hidden_size;
                    for t in 0..batch.max(1) {
                        for (w, dst, n_dim, out) in [
                            (wq.weight(), &buffers.q_buf[layer_idx], nq, &buffers.attn_q_row[layer_idx]),
                            (wk.weight(), &buffers.k_buf[layer_idx], nk, &buffers.attn_kv_row[layer_idx]),
                            (wv.weight(), &buffers.v_buf[layer_idx], nv, &buffers.attn_kv_row[layer_idx]),
                        ] {
                            dev.copy_slice_range(&buffers.ffn_row[layer_idx].in_h, 0, normed, t * hid, hid)
                                .map_err(|e| grim_core::error::Error::Backend(format!("attn qkv rowwise in copy: {e}")))?;
                            let _ = grim_graph::emit_linear_dedup(
                                &mut graph_emitter,
                                &buffers.ffn_row[layer_idx].in_h,
                                w,
                                out,
                                act,
                                "attn.qkv",
                                layer_idx,
                                grim_graph::QuantFlags::default(),
                                false,
                            )?;
                            dev.copy_slice_range(dst, t * n_dim, out, 0, n_dim)
                                .map_err(|e| grim_core::error::Error::Backend(format!("attn qkv rowwise out copy: {e}")))?;
                        }
                    }
                    eprintln!("[rowwise-graph] attn_qkv layer {layer_idx} rows={}", batch.max(1));
                } else {
                let flags = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    normed,
                    wq.weight(),
                    &buffers.q_buf[layer_idx],
                    act,
                    "attn.q",
                    layer_idx,
                    flags,
                    true,
                )?;
                let flags = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    normed,
                    wk.weight(),
                    &buffers.k_buf[layer_idx],
                    act,
                    "attn.k",
                    layer_idx,
                    flags,
                    true,
                )?;
                let _ = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    normed,
                    wv.weight(),
                    &buffers.v_buf[layer_idx],
                    act,
                    "attn.v",
                    layer_idx,
                    flags,
                    true,
                )?;
                }
            }
            if let Some(scratch) = loop_scratch {
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::AttnQ,
                    normed,
                    &buffers.q_buf[layer_idx],
                    scratch,
                )?;
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::AttnK,
                    normed,
                    &buffers.k_buf[layer_idx],
                    scratch,
                )?;
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::AttnV,
                    normed,
                    &buffers.v_buf[layer_idx],
                    scratch,
                )?;
            }
            m2_dump_slot(6, &buffers.v_buf[layer_idx], batch * nkv * hd)?;

            // 3. Split the fused Q|gate. `q_buf` holds [batch, 2*q_dim] where each
            // row `t` is `[Q_t (q_dim) | gate_t (q_dim)]`; the norm and RoPE below
            // apply to Q alone, and the gate is needed later to scale the attention
            // output. Split row-by-row for `batch >= 1`.
            // T2.2: skipped when the fused GEMV already wrote q_head/q_gate.
            let q_dim = nh * hd;
            if !qkv_direct {
                dev.launch_split_2d_halves(
                    &buffers.q_buf[layer_idx],
                    &buffers.q_head_buf[layer_idx],
                    &buffers.q_gate_buf[layer_idx],
                    batch,
                    q_dim,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("qwen35 split Q|gate: {e}")))?;
                // M7.1: the two halves are two FALLBACK nodes per row (no COPY arm).
                if let Some(e) = emit.as_deref_mut() {
                    for _ in 0..(2 * batch) {
                        e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
                    }
                }
            }
            m2_dump_slot(1, &buffers.q_head_buf[layer_idx], batch * q_dim)?;

            // 3b. Optional per-head Q/K norm
            if let Some(qn) = &self.attn_q_norm {
                let qn_shape = Shape::new(vec![batch * nh, hd]);
                dev.rms_norm_into(
                    &buffers.q_head_buf[layer_idx],
                    &**qn.weight.storage(),
                    qn.eps,
                    &buffers.q_head_buf[layer_idx],
                    &qn_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;
                // M7.1: the per-head Q norm is its own node — a NORM node
                // only when the ring's fixed 1e-5 epsilon is this model's.
                if let Some(e) = emit.as_deref_mut() {
                    let eps_ok = (qn.eps - 1e-5).abs() < f32::EPSILON;
                    e.launch(
                        if eps_ok {
                            grim_backend_rocm::task_graph::op::NORM
                        } else {
                            grim_backend_rocm::task_graph::op::FALLBACK
                        },
                        [
                            0,
                            hd as u32,
                            (batch * nh) as u32,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ],
                        &[],
                    );
                }
            }
            m2_dump_slot(2, &buffers.q_head_buf[layer_idx], batch * q_dim)?;
            if let Some(kn) = &self.attn_k_norm {
                let kn_shape = Shape::new(vec![batch * nkv, hd]);
                dev.rms_norm_into(
                    &buffers.k_buf[layer_idx],
                    &**kn.weight.storage(),
                    kn.eps,
                    &buffers.k_buf[layer_idx],
                    &kn_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;
                // M7.1: the per-head K norm is its own node.
                if let Some(e) = emit.as_deref_mut() {
                    let eps_ok = (kn.eps - 1e-5).abs() < f32::EPSILON;
                    e.launch(
                        if eps_ok {
                            grim_backend_rocm::task_graph::op::NORM
                        } else {
                            grim_backend_rocm::task_graph::op::FALLBACK
                        },
                        [
                            0,
                            hd as u32,
                            (batch * nkv) as u32,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ],
                        &[],
                    );
                }
            }
            m2_dump_slot(4, &buffers.k_buf[layer_idx], batch * nkv * hd)?;

            // 4. RoPE. Partial rotary + NeoX half-split pairing, matching
            // the eager path exactly (qwen35.rs builds the same RopeConfig):
            // the base kernel rotates only the first `rotary_dim` dims and
            // passes the rest through.
            // WhiteCrow arenas fuse the K rope into the append (see
            // grim_rope_append_whitecrow_k): determine the arena format HERE
            // so the K rope can be skipped for this layer.
            let arena_whitecrow_early =
                buffers.kv_arena_packed_width() == Some(grim_backend_rocm::KV_ARENA_BITS_WHITECROW);
            // Multi-token verification (`batch > 1`) executes `steps = batch`
            // sequential causal tokens in slot 0 (`eff_batch = 1`), reading this
            // layer's per-layer position (`layer_totals[layer_idx]`) so earlier
            // attention layers on the same device do not shift later layers' RoPE.
            let steps = batch.max(1);
            let eff_batch = 1usize;
            let mut rope_cfg = RopeConfig::new(hd, self.rope_theta);
            rope_cfg.rotary_dim = self.rotary_dim;
            rope_cfg.interleaved = false;
            let q3 = Shape::new(vec![eff_batch, nh * steps, hd]);
            dev.rope_dev_base_into(
                &buffers.q_head_buf[layer_idx],
                &buffers.layer_totals[layer_idx],
                &buffers.q_head_buf[layer_idx],
                &rope_cfg,
                &q3,
                nh,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            // M7.1: the Q RoPE is its own node. The ring has no ROPE arm, so
            // it is a FALLBACK node.
            if let Some(e) = emit.as_deref_mut() {
                e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
            }
            m2_dump_slot(3, &buffers.q_head_buf[layer_idx], batch * q_dim)?;

            // WhiteCrow arenas: the K rope is FUSED into the append
            // (grim_rope_append_whitecrow_k reads PRE-rope K from k_buf,
            // rotates in-register, quantizes into the arena). Skip the
            // standalone K rope node; the append site below takes the fused
            // launcher. Q keeps its own rope (feeds attention); V has no
            // rope. rope_cfg stays in scope for the fused append call.
            let k_rope_fused = arena_whitecrow_early;
            if !k_rope_fused {
                let k3 = Shape::new(vec![eff_batch, nkv * steps, hd]);
                dev.rope_dev_base_into(
                    &buffers.k_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    &buffers.k_buf[layer_idx],
                    &rope_cfg,
                    &k3,
                    nkv,
                    steps,
                )
                .map_err(grim_core::error::Error::Tensor)?;
                // M7.1: the K RoPE is its own node.
                if let Some(e) = emit.as_deref_mut() {
                    e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
                }
            }
            m2_dump_slot(5, &buffers.k_buf[layer_idx], batch * nkv * hd)?;

            // 5. KV append to arenas
            let kv_stride = nkv * hd;
            // Packed arenas address codes in BYTES (the i4 kernel packs two
            // codes per byte, so its row stride is `kv_stride / 2`). int8 is
            // 1 byte/elem so bytes == elements and the value is unchanged;
            // int4 must pass the PACKED byte stride or every slot/row lands 2x
            // too far. f32/f16 keep the element stride for the plain copy.
            let arena_slot_stride = match buffers.kv_arena_packed_width() {
                Some(4) => buffers.max_ctx * (nkv * (hd / 2)),
                // WhiteCrow: a slot's row-major block region in BYTES —
                // `max_ctx * nkv * groups_per_head * 67`, the same geometry
                // `kv_arena_head_extent` derives (div_ceil so a ragged head
                // still covers its last partial group).
                Some(grim_backend_rocm::KV_ARENA_BITS_WHITECROW) => {
                    buffers.max_ctx * nkv * hd.div_ceil(128) * 67
                }
                // Q8_1 Dot4: 36 bytes per 32 elements (K8V4 also uses 36 B/32 for K).
                Some(grim_backend_rocm::KV_ARENA_BITS_Q8_1)
                | Some(grim_backend_rocm::KV_ARENA_BITS_K8V4) => {
                    buffers.max_ctx * nkv * (hd / 32) * 36
                }
                // K6V4: K is 28 B per 32 values (the wider side, matching
                // `kv_arena_head_extent`).
                Some(grim_backend_rocm::KV_ARENA_BITS_K6V4) => {
                    buffers.max_ctx * nkv * (hd / 32) * 28
                }
                _ => buffers.max_ctx * kv_stride,
            };
            let max_ctx = buffers.max_ctx;
            // Phase 3: bounds-check the RING row, not the absolute pos. With a
            // capped arena `current_pos` outgrows `max_ctx` by design once the
            // ring wraps; rejecting it would drop capture to eager exactly when
            // eviction is carrying the load.
            grim_backend_rocm::launch_qkv_gemv_ring(
                &buffers.k_arena[layer_idx],
                buffers.current_pos,
                max_ctx,
                buffers.kv_ring,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
            grim_backend_rocm::launch_attention_ring(
                &buffers.k_arena[layer_idx],
                buffers.current_pos,
                max_ctx,
                buffers.kv_ring,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

            // Packed arenas take the quantizing append (codes + one f32 scale
            // per (row, kv_head)); f32/f16 take the plain copy. The WIDTH comes
            // from the arena, so the captured graph always matches what the
            // arenas actually hold — and a width with no capturable pair is an
            // error here rather than a silent fallthrough to the 8-bit kernels.
            let packed_bits = buffers.kv_arena_packed_width();
            match packed_bits {
                None
                | Some(8)
                | Some(4)
                | Some(grim_backend_rocm::KV_ARENA_BITS_WHITECROW)
                | Some(grim_backend_rocm::KV_ARENA_BITS_Q8_1)
                | Some(grim_backend_rocm::KV_ARENA_BITS_K8V4)
                | Some(grim_backend_rocm::KV_ARENA_BITS_K6V4) => {}
                Some(bits) => {
                    return Err(grim_core::error::Error::Backend(format!(
                        "graph KV append: no device-total kernel pair for {bits}-bit KV codes (eager fallback)"
                    )));
                }
            }
            let arena_i8 = packed_bits == Some(8);
            let arena_i4 = packed_bits == Some(4);
            let arena_whitecrow = packed_bits == Some(grim_backend_rocm::KV_ARENA_BITS_WHITECROW);
            let arena_q81 = packed_bits == Some(grim_backend_rocm::KV_ARENA_BITS_Q8_1);
            let arena_k8v4 = packed_bits == Some(grim_backend_rocm::KV_ARENA_BITS_K8V4);
            let arena_k6v4 = packed_bits == Some(grim_backend_rocm::KV_ARENA_BITS_K6V4);
            // The i4 kernels' per-row and per-head code terms are PACKED BYTES
            // (`kv_stride/2`, `head_dim/2`), so the slot stride they receive
            // must be the arena's BYTE extent. `arena_slot_stride` is ALREADY
            // that byte extent for int4 (see the `Some(4)` arm above), so it is
            // passed through unchanged — dividing by 2 here would halve it a
            // second time and mis-place every non-zero batch slot.
            let arena_slot_stride_packed = arena_slot_stride;
            // T2.3: set when the attention kernel folded the output gate.
            let mut gate_fused = false;
            if arena_i8 {
                let scale_slot_stride = buffers.max_ctx * nkv;
                for (src, dst, scales, tag) in [
                    (
                        &buffers.k_buf[layer_idx],
                        &buffers.k_arena[layer_idx],
                        &buffers.k_scale_arena,
                        "k",
                    ),
                    (
                        &buffers.v_buf[layer_idx],
                        &buffers.v_arena[layer_idx],
                        &buffers.v_scale_arena,
                        "v",
                    ),
                ] {
                    let sc = scales.get(layer_idx).ok_or_else(|| {
                        grim_core::error::Error::Backend(format!(
                            "graph kv_append_i8 {tag}: no scale sidecar for layer {layer_idx}"
                        ))
                    })?;
                    grim_backend_rocm::launch_kv_append_i8(
                        dev,
                        src,
                        &buffers.layer_totals[layer_idx],
                        dst,
                        sc,
                        kv_stride,
                        nkv,
                        hd,
                        steps,
                        eff_batch,
                        arena_slot_stride,
                        scale_slot_stride,
                        buffers.kv_ring,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("kv_append_i8 {tag}: {e}"))
                    })?;
                }
            } else if arena_i4 {
                let scale_slot_stride = buffers.max_ctx * nkv;
                for (src, dst, scales, tag) in [
                    (
                        &buffers.k_buf[layer_idx],
                        &buffers.k_arena[layer_idx],
                        &buffers.k_scale_arena,
                        "k",
                    ),
                    (
                        &buffers.v_buf[layer_idx],
                        &buffers.v_arena[layer_idx],
                        &buffers.v_scale_arena,
                        "v",
                    ),
                ] {
                    let sc = scales.get(layer_idx).ok_or_else(|| {
                        grim_core::error::Error::Backend(format!(
                            "graph kv_append_i4 {tag}: no scale sidecar for layer {layer_idx}"
                        ))
                    })?;
                    grim_backend_rocm::launch_kv_append_i4(
                        dev,
                        src,
                        &buffers.layer_totals[layer_idx],
                        dst,
                        sc,
                        kv_stride,
                        nkv,
                        hd,
                        steps,
                        eff_batch,
                        arena_slot_stride_packed,
                        scale_slot_stride,
                        buffers.kv_ring,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("kv_append_i4 {tag}: {e}"))
                    })?;
                }
            } else if arena_whitecrow {
                // WhiteCrow: append + quantize in one node — the bf16 scale
                // and u8 zero ride INLINE in each 67-byte block, so unlike
                // i8/i4 there is no sidecar to fetch. `arena_slot_stride` is
                // BYTES (the `KV_ARENA_BITS_WHITECROW` arm above); `kv_stride`
                // stays in ELEMENTS — it is the f32 source row the quantizer
                // reads, not the packed destination row.
                // K arm: FUSED rope+append when the K rope was skipped
                // (k_rope_fused) — one launch reads PRE-rope K, rotates
                // in-register, quantizes into the arena. V arm: plain append
                // (no rope).
                if k_rope_fused {
                    let mut rope_cfg_f = RopeConfig::new(hd, self.rope_theta);
                    rope_cfg_f.rotary_dim = self.rotary_dim;
                    rope_cfg_f.interleaved = false;
                    grim_backend_rocm::launch_rope_append_whitecrow_k(
                        dev,
                        &buffers.k_buf[layer_idx],
                        &buffers.layer_totals[layer_idx],
                        &buffers.k_arena[layer_idx],
                        kv_stride,
                        nkv,
                        hd,
                        steps,
                        eff_batch,
                        arena_slot_stride,
                        buffers.kv_ring,
                        rope_cfg_f.base,
                        rope_cfg_f.interleaved,
                        rope_cfg_f.rotary_dim,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!(
                            "rope_append_whitecrow_k: {e}"
                        ))
                    })?;
                    grim_backend_rocm::launch_kv_append_whitecrow(
                        dev,
                        &buffers.v_buf[layer_idx],
                        &buffers.layer_totals[layer_idx],
                        &buffers.v_arena[layer_idx],
                        kv_stride,
                        nkv,
                        hd,
                        steps,
                        eff_batch,
                        arena_slot_stride,
                        buffers.kv_ring,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!(
                            "kv_append_whitecrow v: {e}"
                        ))
                    })?;
                } else {
                    for (src, dst, tag) in [
                        (&buffers.k_buf[layer_idx], &buffers.k_arena[layer_idx], "k"),
                        (&buffers.v_buf[layer_idx], &buffers.v_arena[layer_idx], "v"),
                    ] {
                        grim_backend_rocm::launch_kv_append_whitecrow(
                            dev,
                            src,
                            &buffers.layer_totals[layer_idx],
                            dst,
                            kv_stride,
                            nkv,
                            hd,
                            steps,
                            eff_batch,
                            arena_slot_stride,
                            buffers.kv_ring,
                        )
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!(
                                "kv_append_whitecrow {tag}: {e}"
                            ))
                        })?;
                    }
                }
            } else if arena_k6v4 {
                // K6V4 (2026-12-16): 6-bit K append + Q4_1 V append.
                grim_backend_rocm::launch_kv_append_k6(
                    dev,
                    &buffers.k_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    &buffers.k_arena[layer_idx],
                    kv_stride,
                    nkv,
                    hd,
                    steps,
                    eff_batch,
                    arena_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("kv_append_k6 k: {e}")))?;
                let v_slot_stride = buffers.max_ctx * nkv * (hd / 32) * 20;
                grim_backend_rocm::launch_kv_append_q41(
                    dev,
                    &buffers.v_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    &buffers.v_arena[layer_idx],
                    kv_stride,
                    nkv,
                    hd,
                    steps,
                    eff_batch,
                    v_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("kv_append_q41 v: {e}")))?;
            } else if arena_k8v4 {
                grim_backend_rocm::launch_kv_append_q81(                    dev,
                    &buffers.k_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    &buffers.k_arena[layer_idx],
                    kv_stride,
                    nkv,
                    hd,
                    steps,
                    eff_batch,
                    arena_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("kv_append_q81 k: {e}")))?;
                let v_slot_stride = buffers.max_ctx * nkv * (hd / 32) * 20;
                grim_backend_rocm::launch_kv_append_q41(
                    dev,
                    &buffers.v_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    &buffers.v_arena[layer_idx],
                    kv_stride,
                    nkv,
                    hd,
                    steps,
                    eff_batch,
                    v_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("kv_append_q41 v: {e}")))?;
            } else if arena_q81 {
                for (src, dst, tag) in [
                    (&buffers.k_buf[layer_idx], &buffers.k_arena[layer_idx], "k"),
                    (&buffers.v_buf[layer_idx], &buffers.v_arena[layer_idx], "v"),
                ] {
                    grim_backend_rocm::launch_kv_append_q81(
                        dev,
                        src,
                        &buffers.layer_totals[layer_idx],
                        dst,
                        kv_stride,
                        nkv,
                        hd,
                        steps,
                        eff_batch,
                        arena_slot_stride,
                        buffers.kv_ring,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!(
                            "kv_append_q81 {tag}: {e}"
                        ))
                    })?;
                }
            } else {
                grim_backend_rocm::launch_kv_append_batch(
                    dev,
                    &buffers.k_arena[layer_idx],
                    &buffers.k_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    kv_stride,
                    steps,
                    eff_batch,
                    arena_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

                grim_backend_rocm::launch_kv_append_batch(
                    dev,
                    &buffers.v_arena[layer_idx],
                    &buffers.v_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    kv_stride,
                    steps,
                    eff_batch,
                    arena_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;
            }
            // M7.1: the KV appends are their own nodes. There is ONE append
            // launch per tensor (K and V), and the ring has no KV_APPEND arm,
            // so they are FALLBACK nodes.
            if let Some(e) = emit.as_deref_mut() {
                for _ in 0..2 {
                    e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
                }
            }

            // 6. Attention kernel
            if arena_i8 {
                let scale_slot_stride = buffers.max_ctx * nkv;
                let k_scales = buffers.k_scale_arena.get(layer_idx).ok_or_else(|| {
                    grim_core::error::Error::Backend(format!(
                        "graph attention_i8: no k scale sidecar for layer {layer_idx}"
                    ))
                })?;
                let v_scales = buffers.v_scale_arena.get(layer_idx).ok_or_else(|| {
                    grim_core::error::Error::Backend(format!(
                        "graph attention_i8: no v scale sidecar for layer {layer_idx}"
                    ))
                })?;
                grim_backend_rocm::launch_qkv_attention_dev_batch_i8(
                    dev,
                    &buffers.q_head_buf[layer_idx],
                    &buffers.k_arena[layer_idx],
                    k_scales,
                    &buffers.v_arena[layer_idx],
                    v_scales,
                    &buffers.attn_out_buf[layer_idx],
                    &buffers.attn_max_buf[layer_idx],
                    &buffers.attn_sum_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    steps as u32,
                    steps as u32,
                    1.0 / (hd as f32).sqrt(),
                    0,
                    0.0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    eff_batch,
                    arena_slot_stride,
                    scale_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| {
                    grim_core::error::Error::Backend(format!("qkv_attention_dev_i8: {e}"))
                })?;
            } else if arena_i4 {
                let scale_slot_stride = buffers.max_ctx * nkv;
                let k_scales = buffers.k_scale_arena.get(layer_idx).ok_or_else(|| {
                    grim_core::error::Error::Backend(format!(
                        "graph attention_i4: no k scale sidecar for layer {layer_idx}"
                    ))
                })?;
                let v_scales = buffers.v_scale_arena.get(layer_idx).ok_or_else(|| {
                    grim_core::error::Error::Backend(format!(
                        "graph attention_i4: no v scale sidecar for layer {layer_idx}"
                    ))
                })?;
                grim_backend_rocm::launch_qkv_attention_dev_batch_i4(
                    dev,
                    &buffers.q_head_buf[layer_idx],
                    &buffers.k_arena[layer_idx],
                    k_scales,
                    &buffers.v_arena[layer_idx],
                    v_scales,
                    &buffers.attn_out_buf[layer_idx],
                    &buffers.attn_max_buf[layer_idx],
                    &buffers.attn_sum_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    steps as u32,
                    steps as u32,
                    1.0 / (hd as f32).sqrt(),
                    0,
                    0.0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    eff_batch,
                    arena_slot_stride_packed,
                    scale_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| {
                    grim_core::error::Error::Backend(format!("qkv_attention_dev_i4: {e}"))
                })?;
            } else if arena_whitecrow {
                // Token-parallel split when the build allocated partial
                // scratch (graph-capturable: fixed grids, device-derived live
                // chunk count — see grim_qkv_attention_dev_whitecrow_split).
                // Falls back to the serial kernel when the context couldn't
                // fill two chunks (no scratch allocated).
                if buffers.wc_split_chunk_len.is_some() {
                    grim_backend_rocm::launch_qkv_attention_dev_batch_whitecrow_split(
                        dev,
                        &buffers.q_head_buf[layer_idx],
                        &buffers.k_arena[layer_idx],
                        &buffers.v_arena[layer_idx],
                        &buffers.wc_split_pm[layer_idx],
                        &buffers.wc_split_pl[layer_idx],
                        &buffers.wc_split_po[layer_idx],
                        &buffers.attn_out_buf[layer_idx],
                        &buffers.layer_totals[layer_idx],
                        nh as u32,
                        nkv as u32,
                        hd as u32,
                        steps as u32,
                        steps as u32,
                        1.0 / (hd as f32).sqrt(),
                        0,
                        0.0,
                        buffers.attn_dummy_for(dev.ordinal()),
                        0,
                        0,
                        buffers.attn_dummy_for(dev.ordinal()),
                        0,
                        eff_batch,
                        arena_slot_stride,
                        buffers.kv_ring,
                        buffers.wc_split_chunk_len.unwrap(),
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!(
                            "qkv_attention_dev_whitecrow_split: {e}"
                        ))
                    })?;
                } else {
                    // WhiteCrow: the i4 argument list minus BOTH scale sidecars
                    // (inline in each block) —24 params, `arena_slot_stride` in
                    // BYTES. Same `steps`/`0`/`0.0` decode contract as the f32/i4
                    // arms: one query at the last live row, no window, no softcap.
                    grim_backend_rocm::launch_qkv_attention_dev_batch_whitecrow(
                        dev,
                        &buffers.q_head_buf[layer_idx],
                        &buffers.k_arena[layer_idx],
                        &buffers.v_arena[layer_idx],
                        &buffers.attn_out_buf[layer_idx],
                        &buffers.attn_max_buf[layer_idx],
                        &buffers.attn_sum_buf[layer_idx],
                        &buffers.layer_totals[layer_idx],
                        nh as u32,
                        nkv as u32,
                        hd as u32,
                        steps as u32,
                        steps as u32,
                        1.0 / (hd as f32).sqrt(),
                        0,
                        0.0,
                        buffers.attn_dummy_for(dev.ordinal()),
                        0,
                        0,
                        buffers.attn_dummy_for(dev.ordinal()),
                        0,
                        eff_batch,
                        arena_slot_stride,
                        buffers.kv_ring,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!(
                            "qkv_attention_dev_whitecrow: {e}"
                        ))
                    })?;
                }
            } else if arena_k6v4 {
                grim_backend_rocm::launch_qkv_attention_dev_batch_k6v4(
                    dev,
                    &buffers.q_head_buf[layer_idx],
                    &buffers.k_arena[layer_idx],
                    &buffers.v_arena[layer_idx],
                    &buffers.attn_out_buf[layer_idx],
                    &buffers.attn_max_buf[layer_idx],
                    &buffers.attn_sum_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    steps as u32,
                    steps as u32,
                    1.0 / (hd as f32).sqrt(),
                )
                .map_err(|e| {
                    grim_core::error::Error::Backend(format!("qkv_attention_dev_k6v4: {e}"))
                })?;
            } else if arena_k8v4 {
                grim_backend_rocm::launch_qkv_attention_dev_batch_k8v4(
                    dev,
                    &buffers.q_head_buf[layer_idx],
                    &buffers.k_arena[layer_idx],
                    &buffers.v_arena[layer_idx],
                    &buffers.attn_out_buf[layer_idx],
                    &buffers.attn_max_buf[layer_idx],
                    &buffers.attn_sum_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    steps as u32,
                    steps as u32,
                    1.0 / (hd as f32).sqrt(),
                )
                .map_err(|e| {
                    grim_core::error::Error::Backend(format!("qkv_attention_dev_k8v4: {e}"))
                })?;
            } else if arena_q81 {
                // WI-2 rowwise attention (env-gated): TWO steps=1 launches (per-row
                // kv_len) so the graph M=2 verify reproduces the eager 2x M=1 bits.
                // Exactly TWO rows: the launch pair only carries two kv lengths
                // (`layer_totals` and `attn_kvlen_step0` = base+1). At batch 4 the
                // rows 2/3 were silently left with the previous launch's output
                // (measured 2e-3 vs eager), so wider verify batches use the
                // batched launch instead.
                let rowwise_attn2 = buffers.batch == 2
                    && matches!(
                        std::env::var("GRIM_KDA_ROWWISE_ATTN").as_deref(),
                        Ok("1" | "on" | "true")
                    )
                    // Per-op switch for the bisect: disable ONLY this launch
                    // while the other rowwise ops (o_proj etc.) stay on.
                    && !matches!(
                        std::env::var("GRIM_KDA_ROWWISE_ATTN_LAUNCH").as_deref(),
                        Ok("0" | "off" | "false")
                    );
                if rowwise_attn2 {
                    let base = layer_idx * 2;
                    let n_q = nh as usize * hd as usize;
                    let scale = 1.0 / (hd as f32).sqrt();
                    let mut launches = 0u32;
                    for t in 0..2usize {
                        dev.copy_slice_range(
                            &buffers.attn_q_row_scratch[base + t],
                            0,
                            &buffers.q_head_buf[layer_idx],
                            t * n_q,
                            n_q,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("attn rowwise q copy: {e}")))?;
                        if t == 0 {
                            m2_dump_slot(9, &buffers.attn_q_row_scratch[base + t], n_q)?;
                        }
                        // The kernel computes total = *total_dev + steps. With
                        // steps=1 each launch must supply one less: row0 base
                        // (layer_totals, pre-bump) and row1 base+1
                        // (attn_kvlen_step0).
                        let kv_src: &RocmStorage = if t == 0 {
                            &buffers.layer_totals[layer_idx]
                        } else {
                            &buffers.attn_kvlen_step0[layer_idx]
                        };
                        grim_backend_rocm::launch_qkv_attention_dev_batch_q81(
                            dev,
                            &buffers.attn_q_row_scratch[base + t],
                            &buffers.k_arena[layer_idx],
                            &buffers.v_arena[layer_idx],
                            &buffers.attn_out_row_scratch[base + t],
                            &buffers.attn_max_buf[layer_idx],
                            &buffers.attn_sum_buf[layer_idx],
                            kv_src,
                            nh as u32,
                            nkv as u32,
                            hd as u32,
                            1,
                            1,
                            scale,
                            0,
                            0.0,
                            buffers.attn_dummy_for(dev.ordinal()),
                            0,
                            0,
                            buffers.attn_dummy_for(dev.ordinal()),
                            0,
                            eff_batch,
                            arena_slot_stride,
                            buffers.kv_ring,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention_dev_q81 rowwise: {e}")))?;
                        dev.copy_slice_range(
                            &buffers.attn_out_buf[layer_idx],
                            t * n_q,
                            &buffers.attn_out_row_scratch[base + t],
                            0,
                            n_q,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("attn rowwise out copy: {e}")))?;
                        if t == 0 {
                            m2_dump_slot(10, &buffers.attn_out_row_scratch[base + t], n_q)?;
                        }
                        if t == 0 {
                            m2_dump_slot(12, &buffers.attn_max_buf[layer_idx], nh)?;
                            m2_dump_slot(13, &buffers.attn_sum_buf[layer_idx], nh)?;
                        }
                        launches += 1;
                    }
                    eprintln!("[rowwise-graph] attn2 layer {layer_idx} rows=2 launches={launches}");
                } else {
                // The kernel adds `steps` to this value, so layer_totals
                // (pre-bump base) yields exactly base+steps live rows.
                let kv_src: &RocmStorage = &buffers.layer_totals[layer_idx];
                grim_backend_rocm::launch_qkv_attention_dev_batch_q81(
                    dev,
                    &buffers.q_head_buf[layer_idx],
                    &buffers.k_arena[layer_idx],
                    &buffers.v_arena[layer_idx],
                    &buffers.attn_out_buf[layer_idx],
                    &buffers.attn_max_buf[layer_idx],
                    &buffers.attn_sum_buf[layer_idx],
                    kv_src,
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    steps as u32,
                    steps as u32,
                    1.0 / (hd as f32).sqrt(),
                    0,
                    0.0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    eff_batch,
                    arena_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| {
                    grim_core::error::Error::Backend(format!(
                        "qkv_attention_dev_q81: {e}"
                    ))
                })?;
                m2_dump_slot(12, &buffers.attn_max_buf[layer_idx], nh)?;
                m2_dump_slot(13, &buffers.attn_sum_buf[layer_idx], nh)?;
                }
            } else {
                gate_fused = grim_backend_rocm::launch_qkv_attention_dev_batch_gated(
                    dev,
                    &buffers.q_head_buf[layer_idx],
                    &buffers.k_arena[layer_idx],
                    &buffers.v_arena[layer_idx],
                    &buffers.attn_out_buf[layer_idx],
                    &buffers.attn_max_buf[layer_idx],
                    &buffers.attn_sum_buf[layer_idx],
                    &buffers.layer_totals[layer_idx],
                    &buffers.q_gate_buf[layer_idx],
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    steps as u32,
                    steps as u32,
                    1.0 / (hd as f32).sqrt(),
                    0,
                    0.0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    0,
                    buffers.attn_dummy_for(dev.ordinal()),
                    0,
                    eff_batch,
                    arena_slot_stride,
                    buffers.kv_ring,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention: {e}")))?;
            }
            // M7.1: the attention is its own node — and a FALLBACK node, NOT
            // an ATTENTION node. The ring's OP_ATTN arm is the flash-
            // attention over (q, k, v, out) with a 256 head_dim limit; the
            // block's attention is the ARENA attention (packed KV codes, per-
            // head scales, a ring-bounded live row count). They are different
            // computations, so a node naming this launch with the ring's
            // ATTENTION opcode would tell the ring to compute a DIFFERENT
            // answer — which is the failure mode the LFM2's FALLBACK nodes
            // exist to avoid.
            if let Some(e) = emit.as_deref_mut() {
                e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
            }
            m2_dump_slot(7, &buffers.attn_out_buf[layer_idx], batch * nh * hd)?;

            // T2.1: one node advances pos_dev, this layer's OWN KV total, and
            // the ring clamp (formerly two grim_bump_i32 launches plus
            // grim_kv_clamp_total). D1-2a: the layer total is separate from the
            // shared rope position so a per-layer CurDKV compaction can reset
            // it without touching pos_dev; D1: the clamp reproduces the eager
            // path reset of current_pos at the eviction boundary (identity
            // when the ring is unlimited).
            grim_backend_rocm::kernels::qkv_attention::launch_advance_pos_kv(
                dev,
                buffers.pos_dev_for(dev.ordinal()),
                &buffers.layer_totals[layer_idx],
                steps,
                buffers.kv_ring.cap_rows,
                eff_batch,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("advance pos/kv: {e}")))?;

            // 6b. Attention OUTPUT GATE — `out = out * sigmoid(gate)`.
            // T2.3: skipped when the attention kernel already folded it.
            if !gate_fused {
                dev.sigmoid_mul_into(
                    &buffers.q_gate_buf[layer_idx],
                    &buffers.attn_out_buf[layer_idx],
                )
                .map_err(|e| {
                    grim_core::error::Error::Backend(format!("qwen35 attn gate sigmoid_mul: {e}"))
                })?;
                // M7.1: the output gate is its own node — a FALLBACK node, since
                // the ring's OP_ADD is `out = a + b` and this is
                // `out = out * sigmoid(gate)`.
                if let Some(e) = emit.as_deref_mut() {
                    e.launch(grim_backend_rocm::task_graph::op::FALLBACK, [0u32; 16], &[]);
                }
            }

            // 7. Output projection (wo)
            let wo = self.wo.as_ref().ok_or_else(|| {
                grim_core::error::Error::Backend("missing wo in full attention block".into())
            })?;
            let mut graph_emitter = RocmGraphEmitter {
                dev,
                emit: emit.as_deref_mut(),
            };
            // WI-2 rowwise (env-gated): run wo as `batch` M=1 GEMMs so the graph
            // M=2 verify reproduces M=1 bits. Captured copies, fixed row offsets.
            let rowwise = batch >= 2
                && matches!(
                    std::env::var("GRIM_KDA_ROWWISE_ATTN").as_deref(),
                    Ok("1" | "on" | "true")
                );
            if rowwise {
                let n_q = buffers.attn_out_buf[layer_idx].shape().dims().get(1).copied().unwrap_or(0);
                let hidden = buffers.norm_buf[layer_idx].shape().dims().get(1).copied().unwrap_or(0);
                let base = layer_idx * batch;
                let mut launches = 0u32;
                for t in 0..batch {
                    dev.copy_slice_range(
                        &buffers.attn_in_scratch[base + t],
                        0,
                        &buffers.attn_out_buf[layer_idx],
                        t * n_q,
                        n_q,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("attn_out rowwise in copy: {e}")))?;
                    let _ = grim_graph::emit_linear_dedup(
                        &mut graph_emitter,
                        &buffers.attn_in_scratch[base + t],
                        wo.weight(),
                        &buffers.attn_out_scratch[base + t],
                        act,
                        "attn_output",
                        layer_idx,
                        grim_graph::QuantFlags::default(),
                        true,
                    )?;
                    dev.copy_slice_range(
                        &buffers.norm_buf[layer_idx],
                        t * hidden,
                        &buffers.attn_out_scratch[base + t],
                        0,
                        hidden,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("attn_out rowwise out copy: {e}")))?;
                    launches += 1;
                }
                eprintln!("[rowwise-graph] attn_out layer {layer_idx} rows={batch} launches={launches}");
            } else {
                let _ = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    &buffers.attn_out_buf[layer_idx],
                    wo.weight(),
                    &buffers.norm_buf[layer_idx],
                    act,
                    "attn_output",
                    layer_idx,
                    grim_graph::QuantFlags::default(),
                    true,
                )?;
            }
            if let Some(scratch) = loop_scratch {
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::AttnO,
                    &buffers.attn_out_buf[layer_idx],
                    &buffers.norm_buf[layer_idx],
                    scratch,
                )?;
            }
            m2_dump_slot(8, &buffers.norm_buf[layer_idx], batch * self.hidden_size)?;
        } else {
            // KDA Recurrent layer forward pass inside captured HIP graph
            // 1. Projections: QKV -> q_buf, alpha -> kda_alpha, beta -> kda_beta, gate (z) -> gate_buf
            self.forward_graph_recurrent_projections(layer_idx, buffers, dev, normed, act)?;
            if let (Some(scratch), Some(kda_buf)) = (
                loop_scratch,
                buffers.kda.get(layer_idx).and_then(|o| o.as_ref()),
            ) {
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::GdnInQkv,
                    normed,
                    &buffers.q_buf[layer_idx],
                    scratch,
                )?;
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::GdnInA,
                    normed,
                    &kda_buf.alpha,
                    scratch,
                )?;
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::GdnInB,
                    normed,
                    &kda_buf.beta,
                    scratch,
                )?;
            }

            // 2+3. The KDA STEP: the short conv causal step and the batched
            // gated delta rule + head norm. This is EXACTLY what the ring's
            // OP_RECURRENT arm does (the wave runs the same three device
            // functions inline), so the IR walk dispatches EITHER this method
            // OR the ring's node — never both.
            match ring {
                Some(dispatch) => {
                    // The ring's wave does the step, on the RING's stream.
                    dispatch
                        .ring
                        .enqueue_recurrent(dev, &dispatch.entry)
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!(
                                "qwen35 ring recurrent step: {e}"
                            ))
                        })?;
                    // The DEVICE waits for the step to land, before the output
                    // projection reads the branch the step wrote. The wait is a
                    // kernel on THIS stream that spins on the ring
                    // descriptor's status — device-side, so the producer and
                    // the consumer overlap instead of alternating.
                    //
                    // M7.1b: the wait's VERIFICATION (did the producer
                    // actually run?) is DEFERRED to the end of the step. The
                    // M7.0 A/B measured 2 blocking D2H/step here — one per
                    // recurrent layer — and the megakernel arm came out 2.4x
                    // SLOWER than the per-kernel path with bit-identical
                    // output. A blocking D2H cannot complete until the device
                    // has finished everything queued before it, so each one
                    // drained the pipeline mid-step, with a whole layer of
                    // work still to enqueue. This is the corpus's §9c
                    // finding measured on grim's own hardware: "any
                    // device-side chaining scheme that waits on completion at
                    // fine granularity serialises, and the drains multiply
                    // with the number of transfers per step."
                    //
                    // The ORDERING is unchanged: the wait kernel is still
                    // launched on this stream, so the output projection
                    // cannot read the branch before the recurrent step wrote
                    // it. What moves is only the host read-back, which
                    // becomes ONE per step instead of one per node.
                    let slot = dispatch.ring.last_slot() as u32;
                    let slots_ptr = dispatch.ring.slots_ptr().map_err(|e| {
                        grim_core::error::Error::Backend(format!("qwen35 ring slots: {e}"))
                    })?;
                    dispatch
                        .ring
                        .wait_device_slot_deferred(
                            dev,
                            slots_ptr,
                            slot,
                            dispatch.ring.ring_wait_spins(),
                        )
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!("qwen35 ring wait: {e}"))
                        })?;
                }
                None => self.forward_graph_recurrent_kda(layer_idx, buffers, dev, true, true)?,
            }

            // 4. Output projection (ssm_out)
            self.forward_graph_recurrent_out(layer_idx, buffers, dev, act)?;
            if let (Some(scratch), Some(kda_buf)) = (
                loop_scratch,
                buffers.kda.get(layer_idx).and_then(|o| o.as_ref()),
            ) {
                crate::decode_graph_loop::record_loop_lora_if(
                    dev,
                    pass_loras,
                    grim_loops::LoopLoraTarget::GdnOut,
                    &kda_buf.branch,
                    &buffers.norm_buf[layer_idx],
                    scratch,
                )?;
            }
        }

        // Destination for final block output (residual add writes directly into next layer or head_input)
        // Crossing a device boundary: write DEVICE-LOCAL into `boundary_out`
        // (task A3). The old behaviour copied straight into the next layer's
        // buffer via p2p_memcpy_async INSIDE the capture — a cross-device op
        // in one graph, which faults on replay. The replay driver (A4)
        // performs the ordered copy OUTSIDE the graphs.
        let n_layers = buffers.layer_input.len();
        let crossing = layer_idx + 1 < n_layers
            && buffers.layer_devices.get(layer_idx).copied()
                != buffers.layer_devices.get(layer_idx + 1).copied();
        let boundary_slot = if crossing {
            Some(
                buffers
                    .boundary_index(layer_idx)
                    .expect("device differs, so a boundary must exist"),
            )
        } else {
            None
        };
        let residual_dst: &Storage = if crossing {
            &buffers.boundary_out[boundary_slot.unwrap()]
        } else if layer_idx + 1 < n_layers {
            &buffers.layer_input[layer_idx + 1]
        } else {
            &buffers.head_input
        };

        let ffn_shape = buffers.layer_output[layer_idx].shape().clone();
        let ffn_w = &self.post_attention_norm.weight;

        let wg = &self.ffn_gate;
        let wu = &self.ffn_up;
        // Per-row FFN. The batched gate/up/down GEMVs do not reproduce the
        // M=1 kernels' reduction order, but enabling these arms currently
        // makes the M=2 graph decline to capture (commit then fails), so it
        // stays behind its own switch until that is fixed.
        let rowwise_ffn = matches!(
            std::env::var("GRIM_FFN_ROWWISE").as_deref(),
            Ok("1" | "on" | "true")
        ) && buffers.batch.max(1) >= 2;
        let fused_residual_ffn =
            dot_fused_ok(dev, self.hidden_size) && is_q80(wg.weight()) && is_q80(wu.weight())
            && current_hadamard_plan().is_none();

        if std::env::var_os("GRIM_FFN_TRACE").is_some() {
            eprintln!(
                "[ffn-trace] Qwen35Block layer {layer_idx} batch={} rowwise={rowwise_ffn} fused_residual={fused_residual_ffn}",
                buffers.batch
            );
        }
        let mut silu_q81_fused = false;
        if fused_residual_ffn {
            dev.fused_add_rms_norm_gate_up_silu_dot4_into(
                &buffers.layer_input[layer_idx],
                &buffers.norm_buf[layer_idx],
                rocm_storage(&ffn_w)?,
                self.post_attention_norm.eps,
                rocm_storage(wg.weight())?,
                rocm_storage(wu.weight())?,
                &buffers.layer_output[layer_idx],
                &buffers.activated_buf[layer_idx],
                batch.max(1),
                wg.weight().shape().dim(0).unwrap_or(0),
                self.hidden_size,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("fused residual+gateup: {e}")))?;
        } else {
            // Residual 1 add + FFN norm: ONE fused node when post_attention_norm is RMS
            // (grim_add_rms_norm; eliminates 64 separate add nodes on 64-layer models).
            let ffn_weight = ffn_w.storage();
            let fused_ok = !matches!(
                std::env::var("GRIM_FUSED_RESIDUAL1").as_deref(),
                Ok("0" | "false" | "off")
            ) && ffn_weight
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .is_some();
            let mut ffn_q81_fused = false;
            if fused_ok {
                let fuse_res1_q81 = batch >= 1
                    && batch <= 16
                    && self.hidden_size >= 1024
                    && current_hadamard_plan().is_none()
                    && _hadamard.is_none()
                    && !matches!(
                        std::env::var("GRIM_FUSE_NORM_QUANT").as_deref(),
                        Ok("0" | "false" | "off")
                    )
                    && (|| {
                        for w_lin in [&self.ffn_gate, &self.ffn_up] {
                            let Ok(w) = rocm_storage(w_lin.weight()) else {
                                return false;
                            };
                            let n = w_lin.weight().shape().dims().first().copied().unwrap_or(0);
                            if dev.linear_decode_quant_kind(w, batch, n, self.hidden_size).0 {
                                return true;
                            }
                        }
                        false
                    })();
                if fuse_res1_q81 {
                    let ffn_w_rocm = dst_downcast(ffn_weight.as_ref())?;
                    dev.launch_add_rms_norm_quant_q81_dual(
                        dst_downcast(&buffers.layer_input[layer_idx])?,
                        &buffers.norm_buf[layer_idx],
                        ffn_w_rocm,
                        &buffers.layer_output[layer_idx],
                        &buffers.norm_buf[layer_idx],
                        act,
                        self.hidden_size,
                        self.post_attention_norm.eps,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("qwen35 res1+norm+q81: {e}")))?;
                    ffn_q81_fused = true;
                } else {
                    dev.fused_add_rms_norm_into(
                        &buffers.layer_input[layer_idx],
                        &buffers.norm_buf[layer_idx],
                        &**ffn_weight,
                        self.post_attention_norm.eps,
                        &buffers.layer_output[layer_idx],
                        &buffers.norm_buf[layer_idx],
                        &ffn_shape,
                    )
                    .map_err(grim_core::error::Error::Tensor)?;
                }
            } else {
                // Residual 1 add: layer_input + branch_proj -> layer_output
                add_graph(
                    &buffers.layer_input[layer_idx],
                    &buffers.norm_buf[layer_idx],
                    &buffers.layer_output[layer_idx],
                    dev,
                )?;

                // 8. FFN sublayer
                let mut graph_emitter = RocmGraphEmitter {
                    dev,
                    emit: emit.as_deref_mut(),
                };
                let _ = grim_graph::emit_norm(
                    &mut graph_emitter,
                    &buffers.layer_output[layer_idx],
                    &ffn_w,
                    &buffers.norm_buf[layer_idx],
                    self.post_attention_norm.eps,
                    batch,
                    self.hidden_size,
                )?;
            }
            let normed_ffn: &Storage = &buffers.norm_buf[layer_idx];

            let use_fused_silu =
                dot_fused_ok(dev, self.hidden_size) && is_q80(wg.weight()) && is_q80(wu.weight())
                && current_hadamard_plan().is_none();

            if use_fused_silu {
                if std::env::var_os("GRIM_FFN_TRACE").is_some() { eprintln!("[ffn-flow] T-arm-fused-silu layer {layer_idx} batch={}", batch.max(1)); }
                dev.fused_gate_up_silu_dot4_into(
                    normed_ffn,
                    rocm_storage(wg.weight())?,
                    rocm_storage(wu.weight())?,
                    &buffers.activated_buf[layer_idx],
                    wg.weight().shape().dim(0).unwrap_or(0),
                    self.hidden_size,
                    act,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("fused gateup silu: {e}")))?;
            } else if rowwise_ffn {
                if std::env::var_os("GRIM_FFN_TRACE").is_some() { eprintln!("[ffn-flow] T-arm-rowwise layer {layer_idx} batch={}", batch.max(1)); }
                let n_g = self.ffn_gate.weight().shape().dim(0).unwrap_or(0);
                let n_u = self.ffn_up.weight().shape().dim(0).unwrap_or(0);
                let hid = self.hidden_size;
                let mut graph_emitter = RocmGraphEmitter {
                    dev,
                    emit: emit.as_deref_mut(),
                };
                for t in 0..batch.max(1) {
                    let rs = &buffers.ffn_row[layer_idx];
                    for (w, dst, n_dim, tag) in [
                        (self.ffn_gate.weight(), &buffers.gate_buf[layer_idx], n_g, "ffn.gate"),
                        (self.ffn_up.weight(), &buffers.up_buf[layer_idx], n_u, "ffn.up"),
                    ] {
                        dev.copy_slice_range(&rs.in_h, 0, normed_ffn, t * hid, hid)
                            .map_err(|e| grim_core::error::Error::Backend(format!("{tag} rowwise in copy: {e}")))?;
                        let _ = grim_graph::emit_linear_dedup(
                            &mut graph_emitter,
                            &rs.in_h,
                            w,
                            &rs.out_i,
                            &rs.act_h,
                            tag,
                            layer_idx,
                            grim_graph::QuantFlags::default(),
                            false,
                        )?;
                        dev.copy_slice_range(dst, t * n_dim, &rs.out_i, 0, n_dim)
                            .map_err(|e| grim_core::error::Error::Backend(format!("{tag} rowwise out copy: {e}")))?;
                    }
                }
                // The silu-mul below lives INSIDE the plain arm, so the rowwise
                // arm must apply it itself - otherwise activated_buf keeps the
                // previous step's values and the down projection consumes them
                // (measured: first-window token flips with GRIM_FFN_ROWWISE=1).
                dev.silu_mul_into(
                    &buffers.gate_buf[layer_idx],
                    &buffers.up_buf[layer_idx],
                    &buffers.activated_buf[layer_idx],
                )
                .map_err(grim_core::error::Error::Tensor)?;
                if std::env::var_os("GRIM_FFN_TRACE").is_some() {
                    eprintln!("[ffn-flow] T-rowwise-silu-mul layer {layer_idx} batch={}", batch.max(1));
                }
            } else {
                if std::env::var_os("GRIM_FFN_TRACE").is_some() { eprintln!("[ffn-flow] {} layer {layer_idx} batch={} rw={}", "T-plain-gateup", batch.max(1), rowwise_ffn); }
                let mut graph_emitter = RocmGraphEmitter {
                    dev,
                    emit: emit.as_deref_mut(),
                };
                let mut flags = grim_graph::QuantFlags::default();
                flags.q81_ready = ffn_q81_fused;
                // Task 5B.5 FFN migration: in baseline contract (d3c77e6e), FFN gate & up
                // launches were not named as IR nodes (only ffn_down and residual add were).
                // Pass record_ir: false to preserve the 37-node census baseline node-for-node.
                let flags = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    normed_ffn,
                    self.ffn_gate.weight(),
                    &buffers.gate_buf[layer_idx],
                    act,
                    "ffn.gate",
                    layer_idx,
                    flags,
                    false,
                )?;
                let _ = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    normed_ffn,
                    self.ffn_up.weight(),
                    &buffers.up_buf[layer_idx],
                    act,
                    "ffn.up",
                    layer_idx,
                    flags,
                    false,
                )?;
                if let Some(scratch) = loop_scratch {
                    crate::decode_graph_loop::record_loop_lora_if(
                        dev,
                        pass_loras,
                        grim_loops::LoopLoraTarget::MlpUp,
                        normed_ffn,
                        &buffers.up_buf[layer_idx],
                        scratch,
                    )?;
                }

        let ffn_k_pre = buffers.activated_buf[layer_idx]
            .shape()
            .dims()
            .last()
            .copied()
            .unwrap_or(0);
        let down_needs_q81 = ffn_k_pre > 0
            && ffn_k_pre % 32 == 0
            && current_hadamard_plan().is_none()
            && !matches!(
                std::env::var("GRIM_FUSE_SILU_QUANT").as_deref(),
                Ok("0" | "false" | "off")
            )
            && rocm_storage(self.ffn_down.weight())
                .ok()
                .map(|w| {
                    let n = self.ffn_down.weight().shape().dims().first().copied().unwrap_or(0);
                    dev.linear_decode_quant_kind(w, batch.max(1), n, ffn_k_pre).0
                })
                .unwrap_or(false);
if std::env::var_os("GRIM_FFN_TRACE").is_some() { eprintln!("[ffn-flow] {} layer {layer_idx} batch={} rw={}", "T-silu-chain", batch.max(1), rowwise_ffn); }
        if !use_fused_silu && down_needs_q81 && !is_q80(self.ffn_down.weight()) && !rowwise_ffn {
            dev.launch_silu_mul_quant_q81(
                &buffers.gate_buf[layer_idx],
                &buffers.up_buf[layer_idx],
                act,
                ffn_k_pre,
                batch.max(1),
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("silu_mul_quant_q81: {e}")))?;
            silu_q81_fused = true;
        } else if !use_fused_silu {
            dev.silu_mul_into(
                &buffers.gate_buf[layer_idx],
                &buffers.up_buf[layer_idx],
                &buffers.activated_buf[layer_idx],
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }
        // Slot 19: the FFN activation (only written when the plain silu path ran).
if std::env::var_os("GRIM_FFN_TRACE").is_some() { eprintln!("[ffn-flow] {} layer {layer_idx} batch={} rw={}", "T-dump-gate", batch.max(1), rowwise_ffn); }
        if rowwise_ffn && !silu_q81_fused {
            if std::env::var_os("GRIM_FFN_TRACE").is_some() {
                let fk = buffers.activated_buf[layer_idx].shape().dims().last().copied().unwrap_or(0);
                eprintln!(
                    "[ffn-trace] slot19 layer {layer_idx} fk={fk} batch={} dump_exists={}",
                    batch.max(1),
                    buffers.m2_dump.get(layer_idx * grim_backend_rocm::decode_graph_buffers::M2_DUMP_SLOTS + 19).is_some()
                );
            }
            m2_dump_slot(
                19,
                &buffers.activated_buf[layer_idx],
                batch.max(1)
                    * buffers.activated_buf[layer_idx]
                        .shape()
                        .dims()
                        .last()
                        .copied()
                        .unwrap_or(0),
            )?;
        }
            }
        }

        let wd = &self.ffn_down;
        let ffn_k = buffers.activated_buf[layer_idx]
            .shape()
            .dims()
            .last()
            .copied()
            .unwrap_or(0);
        let use_fused_down = dot_fused_ok(dev, ffn_k) && is_q80(wd.weight())
            && current_hadamard_plan().is_none();

        let dst_storage = dst_downcast(residual_dst)?;
        let _ = dst_storage.device_ordinal();
        // A3: residual_dst is always device-local now (boundary writes land in
        // `boundary_out` on THIS block's device), so the fused-down/add path
        // can target it directly — no local staging detour.
        let local_dst: &Storage = residual_dst;

        if use_fused_down {
            // M7.3: the launcher STOPS FUSING. The fused launch did the
            // integer dot and the residual add in one kernel; the IR has to
            // name the dot4 as its own node (a Q8_0_DOT4_F32ACT node, which
            // the ring CAN execute) and the add as its own (an ELEMENTWISE
            // node, which it also can) — and a node's opcode must name the
            // computation the ring would actually run.
            //
            // The decomposition is SAFE, and measured: the fused kernel's
            // `C[out_idx] = res + facc[j]` and the split path's
            // `dot4` then `grim_add` (`c[i] = a[i] + b[i]`) are the same f32
            // add of the same values, and the gate
            // `fused_decomposition_bit_exact` measures 0/4096 elements
            // differing, under the default tiling AND both the TILE16 and
            // TILE8 switches. The cost is 1.08x (46.8 -> 50.5 us on the
            // 9B's down-projection shape) — one extra launch.
            //
            // The dot4 writes to the block's norm_buf (the same place the
            // unfused path wrote it), and the add then folds the residual
            // into it, exactly as the unfused path did.
            dev.launch_dot4_q80_f32act_gemv(
                &buffers.activated_buf[layer_idx],
                rocm_storage(wd.weight())?,
                dst_downcast(&buffers.norm_buf[layer_idx])?,
                batch.max(1),
                wd.weight().shape().dim(0).unwrap_or(0),
                ffn_k,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("down dot4: {e}")))?;
            if let Some(e) = emit.as_deref_mut() {
                let n = wd.weight().shape().dim(0).unwrap_or(0) as u32;
                // M7.4: the node carries the Q8_0 PATH CONTRACT.
                let path = dev.q8_0_path_contract(ffn_k);
                let mut p = [0u32; 16];
                p[1] = n;
                p[2] = ffn_k as u32;
                p[3] = batch.max(1) as u32;
                p[grim_backend_rocm::task_graph::q8_0_path::PARAM_SLOT] = path;
                e.launch(
                    grim_backend_rocm::task_graph::op::Q8_0_DOT4_F32ACT,
                    p,
                    &[
                        (
                            buffers.activated_buf[layer_idx]
                                .device_ptr_u64()
                                .unwrap_or(0),
                            buffers.activated_buf[layer_idx].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_IN,
                        ),
                        (
                            rocm_storage(wd.weight())?.device_ptr_u64().unwrap_or(0),
                            rocm_storage(wd.weight())?.bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::WEIGHT,
                        ),
                        (
                            buffers.norm_buf[layer_idx].device_ptr_u64().unwrap_or(0),
                            buffers.norm_buf[layer_idx].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                        ),
                    ],
                );
            }
        } else {
            if rowwise_ffn {
                let n_d = self.ffn_down.weight().shape().dim(0).unwrap_or(0);
                for t in 0..batch.max(1) {
                    // Same ENTRY as eager decode (`Linear::forward`), not the
                    // graph emitter's: measured 7.0e-4 rel between the two at
                    // layer 6 pos 14 while the front-end was bitwise.
                    let ord = buffers.activated_buf[layer_idx].device_ordinal();
                    let (row, _row_h) = dev.narrow_rows(
                        &buffers.activated_buf[layer_idx],
                        t,
                        1,
                        ffn_k,
                        &Shape::new(vec![1, ffn_k]),
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("ffn.down row narrow: {e}")))?;
                    let row_t = grim_tensor::Tensor::new(
                        std::sync::Arc::from(row),
                        Shape::new(vec![1, ffn_k]),
                        grim_tensor::dtype::DType::F32,
                        grim_tensor::dtype::QuantProvenance::default(),
                        grim_tensor::Device::Rocm(ord),
                    );
                    let y = self.ffn_down.forward(&row_t)?;
                    dev.copy_slice_range(&buffers.norm_buf[layer_idx], t * n_d, y.storage().as_ref(), 0, n_d)
                        .map_err(|e| grim_core::error::Error::Backend(format!("ffn.down rowwise out copy: {e}")))?;
                }
            } else if silu_q81_fused {
                dev.linear_decode_into_prequant(
                    &buffers.activated_buf[layer_idx],
                    rocm_storage(self.ffn_down.weight())?,
                    &buffers.norm_buf[layer_idx],
                    act,
                    true,
                    false,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("ffn.down prequant: {e}")))?;
            } else {
                linear_into_named(
                    dev,
                    &buffers.activated_buf[layer_idx],
                    self.ffn_down.weight(),
                    &buffers.norm_buf[layer_idx],
                    act,
                    "ffn.down",
                    layer_idx,
                )?;
            }
            // M7.1: the FFN's down projection is its own node.
            if let Some(e) = emit.as_deref_mut() {
                if std::env::var_os("GRIM_FFN_TRACE").is_some() {
                    let w = self.ffn_down.weight();
                    eprintln!(
                        "[ffn-flow] T-down-emit layer {layer_idx} batch={} m={} n={} k={}",
                        batch.max(1),
                        batch as u32,
                        w.shape().dim(0).unwrap_or(0),
                        w.shape().dim(1).unwrap_or(0)
                    );
                }
                let weight = self.ffn_down.weight();
                let native = crate::decode_graph::rocm_storage(weight)
                    .map(|s| s.dtype().storage == grim_tensor::Storage::Native)
                    .unwrap_or(false);
                let n = weight.shape().dim(0).unwrap_or(0) as u32;
                let k = weight.shape().dim(1).unwrap_or(0) as u32;
                e.launch(
                    if native {
                        grim_backend_rocm::task_graph::op::GEMM
                    } else {
                        grim_backend_rocm::task_graph::op::FALLBACK
                    },
                    [0, n, k, batch as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    &[],
                );
            }
        }
        m2_dump_slot(21, &buffers.norm_buf[layer_idx], batch.max(1) * self.hidden_size)?;
        if let Some(scratch) = loop_scratch {
            crate::decode_graph_loop::record_loop_lora_if(
                dev,
                pass_loras,
                grim_loops::LoopLoraTarget::MlpDown,
                &buffers.activated_buf[layer_idx],
                &buffers.norm_buf[layer_idx],
                scratch,
            )?;
        }

        // Residual 2 add: fuse with next layer's attn_norm (or output_norm on the last layer)
        // when on the same device and not emitting per-launch IR nodes.
        let fused_res2_ok = !crossing
            && emit.is_none()
            && !matches!(
                std::env::var("GRIM_FUSED_RESIDUAL2").as_deref(),
                Ok("0" | "false" | "off")
            )
            && next_norm
                .map(|(nw, _)| {
                    nw.storage()
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .is_some()
                })
                .unwrap_or(false);
        if fused_res2_ok {
            let (next_w, next_eps) = next_norm.unwrap();
            let next_norm_dst: &grim_backend_rocm::RocmStorage = if layer_idx + 1 < n_layers {
                &buffers.norm_buf[layer_idx + 1]
            } else {
                &buffers.head_input
            };
            // On the final layer, preserve the pre-output_norm residual sum in `layer_input[layer_idx]`
            // (which is dead after this point) so MTP `nextn` can A/B test pre- vs post-output_norm.
            let sum_dst: &grim_backend_rocm::RocmStorage = if layer_idx + 1 == n_layers
                && mtp_pre_norm_h_enabled()
            {
                &buffers.layer_input[layer_idx]
            } else {
                dst_downcast(local_dst)?
            };
            dev.fused_add_rms_norm_into(
                &buffers.layer_output[layer_idx],
                &buffers.norm_buf[layer_idx],
                &**next_w.storage(),
                next_eps,
                sum_dst,
                next_norm_dst,
                &ffn_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            return Ok(true);
        }

        // Residual 2 add: layer_output + ffn_out -> local_dst
        add_graph(
            &buffers.layer_output[layer_idx],
            &buffers.norm_buf[layer_idx],
            dst_downcast(local_dst)?,
            dev,
        )?;
        // M7.1: the residual add is its own node — an ELEMENTWISE node,
        // which IS the ring's OP_ADD (`out = a + b`).
        if let Some(e) = emit.as_deref_mut() {
            let elems = buffers.layer_output[layer_idx].shape().elem_count() as u32;
            e.launch(
                grim_backend_rocm::task_graph::op::ELEMENTWISE,
                [elems, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                &[
                    (
                        buffers.layer_output[layer_idx]
                            .device_ptr_u64()
                            .unwrap_or(0),
                        buffers.layer_output[layer_idx].bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_IN,
                    ),
                    (
                        buffers.norm_buf[layer_idx].device_ptr_u64().unwrap_or(0),
                        buffers.norm_buf[layer_idx].bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_IN,
                    ),
                    (
                        dst_downcast(local_dst)?.device_ptr_u64().unwrap_or(0),
                        dst_downcast(local_dst)?.bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                    ),
                ],
            );
        }

        // A3: on a device boundary the residual already went into
        // `boundary_out` (device-local, same device as this block's kernels)
        // via `residual_dst`, so the write is single-device and the graph
        // stays clean. The ordered peer copy into the next segment's
        // `layer_input` happens OUTSIDE the graphs in the replay driver (A4).
        // The old in-capture `p2p_memcpy_async` handoff is gone.

        Ok(false)
    }

    /// The recurrent (KDA) layer's PROJECTIONS — step 1 of the block's path.
    ///
    /// Split out so the IR walk can dispatch the KDA STEP to the ring between
    /// these projections and the output projection. The capture path calls the
    /// SAME method, so there is one implementation of the block's sequence —
    /// duplicating it is how two entry points drift apart.
    pub fn forward_graph_recurrent_projections(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
        normed: &Storage,
        act: &RocmStorage,
    ) -> Result<()> {
        let qkv_lin = self.attn_qkv.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing attn_qkv".into())
        })?;
        let alpha_lin = self.ssm_alpha.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing ssm_alpha".into())
        })?;
        let beta_lin = self.ssm_beta.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing ssm_beta".into())
        })?;
        let gate_lin = self.attn_gate.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing attn_gate (z)".into())
        })?;
        let kda_buf = buffers
            .kda
            .get(layer_idx)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| {
                grim_core::error::Error::Backend(format!(
                    "missing KDA graph buffers for layer {layer_idx}"
                ))
            })?;
        let mut graph_emitter = RocmGraphEmitter {
            dev,
            emit: None,
        };
        // Task 5B.5 KDA migration: flags start false and are passed through emit_linear_dedup
        // which updates QuantFlags strictly post-launch, guaranteeing exactly 1 quantize kernel.
        let flags = grim_graph::QuantFlags::default();
        let flags = grim_graph::emit_linear_dedup(
            &mut graph_emitter,
            normed,
            qkv_lin.weight(),
            &buffers.q_buf[layer_idx],
            act,
            "kda.attn_qkv",
            layer_idx,
            flags,
            false,
        )?;
        // WI-2 rowwise alpha (env-gated): per-row M=1 GEMMs (scratch + captured
        // copies, fixed offsets) so the graph M=2 verify reproduces M=1 bits.
        let rowwise_alpha = buffers.batch.max(1) >= 2
            && matches!(
                std::env::var("GRIM_KDA_ROWWISE_ATTN").as_deref(),
                Ok("1" | "on" | "true")
            );
        let flags = if rowwise_alpha {
            let batch = buffers.batch.max(1);
            let hidden = normed.shape().dims().get(1).copied().unwrap_or(0);
            let n_val = kda_buf.alpha.shape().dims().get(1).copied().unwrap_or(0);
            let mut launches = 0u32;
            for t in 0..batch {
                dev.copy_slice_range(
                    &kda_buf.alpha_in_scratch[t],
                    0,
                    normed,
                    t * hidden,
                    hidden,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("alpha rowwise in copy: {e}")))?;
                let _ = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    &kda_buf.alpha_in_scratch[t],
                    alpha_lin.weight(),
                    &kda_buf.alpha_out_scratch[t],
                    act,
                    "kda.alpha",
                    layer_idx,
                    grim_graph::QuantFlags::default(),
                    false,
                )?;
                dev.copy_slice_range(
                    &kda_buf.alpha,
                    t * n_val,
                    &kda_buf.alpha_out_scratch[t],
                    0,
                    n_val,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("alpha rowwise out copy: {e}")))?;
                launches += 1;
            }
            eprintln!("[rowwise-graph] alpha layer {layer_idx} rows={batch} launches={launches}");
            grim_graph::QuantFlags::default()
        } else {
            grim_graph::emit_linear_dedup(
                &mut graph_emitter,
                normed,
                alpha_lin.weight(),
                &kda_buf.alpha,
                act,
                "kda.alpha",
                layer_idx,
                flags,
                false,
            )?
        };
        // WI-2 rowwise beta / z-gate (same env as alpha): per-row M=1 GEMMs so
        // the graph M-row verify reproduces the M=1 GEMV bits for these two
        // projections as well. They were the remaining M-row projections.
        let flags = if rowwise_alpha {
            let batch = buffers.batch.max(1);
            let hidden = normed.shape().dims().get(1).copied().unwrap_or(0);
            let n_val = kda_buf.beta.shape().dims().get(1).copied().unwrap_or(0);
            let n_gate = kda_buf.gate.shape().dims().get(1).copied().unwrap_or(0);
            for t in 0..batch {
                dev.copy_slice_range(&kda_buf.beta_in_scratch[t], 0, normed, t * hidden, hidden)
                    .map_err(|e| grim_core::error::Error::Backend(format!("beta rowwise in copy: {e}")))?;
                let _ = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    &kda_buf.beta_in_scratch[t],
                    beta_lin.weight(),
                    &kda_buf.beta_out_scratch[t],
                    act,
                    "kda.beta",
                    layer_idx,
                    grim_graph::QuantFlags::default(),
                    false,
                )?;
                dev.copy_slice_range(&kda_buf.beta, t * n_val, &kda_buf.beta_out_scratch[t], 0, n_val)
                    .map_err(|e| grim_core::error::Error::Backend(format!("beta rowwise out copy: {e}")))?;
                dev.copy_slice_range(&kda_buf.gate_in_scratch[t], 0, normed, t * hidden, hidden)
                    .map_err(|e| grim_core::error::Error::Backend(format!("gate rowwise in copy: {e}")))?;
                let _ = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    &kda_buf.gate_in_scratch[t],
                    gate_lin.weight(),
                    &kda_buf.gate_out_scratch[t],
                    act,
                    "kda.attn_gate",
                    layer_idx,
                    grim_graph::QuantFlags::default(),
                    false,
                )?;
                dev.copy_slice_range(&kda_buf.gate, t * n_gate, &kda_buf.gate_out_scratch[t], 0, n_gate)
                    .map_err(|e| grim_core::error::Error::Backend(format!("gate rowwise out copy: {e}")))?;
            }
            eprintln!("[rowwise-graph] beta+gate layer {layer_idx} rows={batch}");
            grim_graph::QuantFlags::default()
        } else {
            let flags = grim_graph::emit_linear_dedup(
                &mut graph_emitter,
                normed,
                beta_lin.weight(),
                &kda_buf.beta,
                act,
                "kda.beta",
                layer_idx,
                flags,
                false,
            )?;
            let _ = grim_graph::emit_linear_dedup(
                &mut graph_emitter,
                normed,
                gate_lin.weight(),
                &kda_buf.gate,
                act,
                "kda.attn_gate",
                layer_idx,
                flags,
                false,
            )?;
            flags
        };
        let _ = flags;
        Ok(())
    }

    /// The recurrent (KDA) layer's KDA STEP — steps 2 and 3 of the block's
    /// path: the short conv causal step and the batched gated delta rule with
    /// its head-norm gate.
    ///
    /// This is EXACTLY what the ring's `OP_RECURRENT` arm does (the wave runs
    /// the same three device functions inline), so the IR walk can dispatch the
    /// step to the ring INSTEAD of calling this — never both.
    pub fn forward_graph_recurrent_kda(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
        save_conv_in: bool,
        // Whether the batch==2 `S_spec` special mode may run. TRUE for the
        // normal capture (it saves the post-row-0 state and writes row 1 to
        // `S_spec`). FALSE for the reject replay: there S must end at the
        // last replayed row, and the special mode leaves it at post-row-0
        // (measured: replay of accepted=2 rows ended KDA one update behind
        // the forced-reject oracle while conv was exact).
        allow_post_row0: bool,
    ) -> Result<()> {
        let conv_w = self.ssm_conv1d.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing ssm_conv1d".into())
        })?;
        if conv_w.storage().device_ptr().is_none() {
            return Err(grim_core::error::Error::Backend(
                "ssm_conv1d weight lacks valid device pointer for graph capture".into(),
            ));
        }
        let dt_bias_d = self.ssm_dt_bias_dev.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing ssm_dt_bias_dev".into())
        })?;
        let ssm_a_d = self.ssm_a_dev.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing ssm_a_dev".into())
        })?;
        let ssm_norm_d = self.ssm_norm_dev.as_ref().ok_or_else(|| {
            grim_core::error::Error::Backend("recurrent block missing ssm_norm_dev".into())
        })?;
        let kda_buf = buffers
            .kda
            .get(layer_idx)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| {
                grim_core::error::Error::Backend(format!(
                    "missing KDA graph buffers for layer {layer_idx}"
                ))
            })?;

        // 2 & 3. Fused Short-conv + Batched KDA gated delta rule + head norm gate
        if layer_idx >= buffers.sc_state.len() {
            return Err(grim_core::error::Error::Backend(format!(
                "layer {layer_idx} >= sc_state {}",
                buffers.sc_state.len()
            )));
        }
        let n_val_heads = self.cfg_ssm_num_value_heads();
        let n_key_heads = self.cfg_ssm_num_key_heads();
        let head_dim = self.cfg_ssm_head_dim();
        let eps = self.attn_norm.eps;
        let batch = buffers.batch.max(1);
        let dims = conv_w.shape().dims();
        let channels = dims.first().copied().unwrap_or(0);
        let kernel_size = dims.get(1).copied().unwrap_or(0);

        // The conv input rows. On the CAPTURE path `q_buf` still holds them, so
        // they are copied into `conv_x_win` as a graph node; later stages of the
        // same captured sequence overwrite `q_buf` in place, so on the REJECT
        // REPLAY it no longer holds this window's inputs - the replay must read
        // the saved rows. (Measured before this: restore alone exact, first
        // replayed row off by 7e-2 in the conv ring.)
        let conv_in: &RocmStorage = if buffers.conv_x_win.is_empty() {
            &buffers.q_buf[layer_idx]
        } else {
            if save_conv_in {
                let src = &buffers.q_buf[layer_idx];
                let dst = &buffers.conv_x_win[layer_idx];
                if let (Some(sp), Some(dp)) = (src.device_ptr_u64(), dst.device_ptr_u64()) {
                    let bytes = (batch * channels * 4).min(src.bytes()).min(dst.bytes());
                    let res: grim_backend_rocm::HipErrorT = unsafe {
                        grim_backend_rocm::hipMemcpyAsync(
                            dp as *mut std::ffi::c_void,
                            sp as *const std::ffi::c_void,
                            bytes,
                            grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                            dev.active_stream(),
                        )
                    };
                    if res != grim_backend_rocm::hipSuccess {
                        return Err(grim_core::error::Error::Backend(format!(
                            "conv_x_win save failed: {res}"
                        )));
                    }
                }
            }
            &buffers.conv_x_win[layer_idx]
        };

        const USE_FUSED_KDA: bool = true;
        let use_fused_kda = USE_FUSED_KDA;

        if use_fused_kda {
            let post_row0_ckpt = if batch == 2 && allow_post_row0 {
                buffers.recurrent_ckpt.as_ref().and_then(|c| {
                    let sc_ptr = buffers.sc_state[layer_idx].device_ptr().unwrap_or(0);
                    let kd_ptr = kda_buf.state.device_ptr().unwrap_or(0);
                    let sc = c.slots.iter().find(|(p, _, _, _)| *p == sc_ptr).map(|(_, s, _, _)| s)?;
                    let kd = c.slots.iter().find(|(p, _, _, _)| *p == kd_ptr).map(|(_, s, _, _)| s)?;
                    Some((sc, kd))
                })
            } else {
                None
            };
            dev.kda_fused_step_into_with_ckpt(
                conv_in,
                conv_w.storage().as_ref(),
                None,
                &buffers.sc_state[layer_idx],
                &kda_buf.conv_out,
                &kda_buf.alpha,
                &kda_buf.beta,
                dt_bias_d.as_ref(),
                ssm_a_d.as_ref(),
                ssm_norm_d.as_ref(),
                Some(&kda_buf.gate),
                &kda_buf.state,
                &kda_buf.acc_scratch,
                &kda_buf.branch,
                batch,
                channels,
                kernel_size,
                n_val_heads,
                n_key_heads,
                head_dim,
                eps,
                post_row0_ckpt,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kda fused step: {e}")))?;
        } else {
            dev.short_conv1d_causal_step_into(
                conv_in,
                conv_w.storage().as_ref(),
                None,
                &buffers.sc_state[layer_idx],
                &kda_buf.conv_out,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("qwen35 sc conv: {e}")))?;

            dev.kda_gated_delta_rule_batched_into(
                &kda_buf.conv_out,
                &kda_buf.alpha,
                &kda_buf.beta,
                dt_bias_d.as_ref(),
                ssm_a_d.as_ref(),
                ssm_norm_d.as_ref(),
                Some(&kda_buf.gate),
                &kda_buf.state,
                &kda_buf.acc_scratch,
                &kda_buf.branch,
                n_val_heads,
                n_key_heads,
                head_dim,
                eps,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kda gated delta rule: {e}")))?;
        }
        // Per-op GDN snapshots for the M-row bisect (slots 14..19): the
        // attention-section slots never run on a GDN layer, so the recurrent
        // step's own buffers are the only per-layer copies available.
        {
            let dump_layer: usize = std::env::var("GRIM_M2_DUMP_LAYER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            if std::env::var_os("GRIM_M2_LAYER_DUMP").is_some() && layer_idx == dump_layer {
                let stride = grim_backend_rocm::decode_graph_buffers::M2_DUMP_SLOTS;
                for (slot, src) in [
                    (14usize, &kda_buf.conv_out),
                    (15usize, &kda_buf.alpha),
                    (16usize, &kda_buf.beta),
                    (17usize, &kda_buf.gate),
                    (18usize, &kda_buf.branch),
                ] {
                    if let Some(buf) = buffers.m2_dump.get(layer_idx * stride + slot) {
                        let len = src.shape().elem_count().min(buf.shape().elem_count());
                        dev.copy_slice_range(buf, 0, src, 0, len)
                            .map_err(|e| grim_core::error::Error::Backend(format!("m2 gdn dump {slot}: {e}")))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The recurrent (KDA) layer's OUTPUT PROJECTION — step 4 of the block's
    /// path: `ssm_out` applied to the branch the KDA step produced.
    ///
    /// Split out because it is the step that must run AFTER the ring's
    /// RECURRENT node: the branch it reads is written by the KDA step.
    pub fn forward_graph_recurrent_out(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
        act: &RocmStorage,
    ) -> Result<()> {
        let kda_buf = buffers
            .kda
            .get(layer_idx)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| {
                grim_core::error::Error::Backend(format!(
                    "missing KDA graph buffers for layer {layer_idx}"
                ))
            })?;
        let out_proj =
            self.ssm_out.as_ref().or(self.wo.as_ref()).ok_or_else(|| {
                grim_core::error::Error::Backend("missing ssm_out projection".into())
            })?;
        // 5B.5 deletion: routed through the grim-graph emitter (this fn has no
        // IR emitter in scope — today's behaviour records no node here, and
        // record_ir=false preserves that exactly).
        let mut graph_emitter = RocmGraphEmitter {
            dev,
            emit: None,
        };
        // WI-2 rowwise (env-gated): run ssm_out as `batch` M=1 GEMMs (one per row)
        // so the graph M=2 verify reproduces the M=1 decode bits. Captured copies
        // with FIXED row offsets (no alloc inside capture); Q4_K is already bit-exact
        // but Q6_K ssm_out is the residual seed. Launch counter fails loud if 0.
        let rowwise = kda_buf.branch.shape().dims().first().copied().unwrap_or(1) >= 2
            && matches!(
                std::env::var("GRIM_KDA_ROWWISE_ATTN").as_deref(),
                Ok("1" | "on" | "true")
            );
        if rowwise {
            let rows = kda_buf.branch.shape().dims().first().copied().unwrap_or(1);
            let value_dim = kda_buf.branch.shape().dims().get(1).copied().unwrap_or(0);
            let hidden = buffers.norm_buf[layer_idx].shape().dims().get(1).copied().unwrap_or(0);
            let mut launches = 0u32;
            for t in 0..rows {
                dev.copy_slice_range(
                    &kda_buf.ssm_in_scratch[t],
                    0,
                    &kda_buf.branch,
                    t * value_dim,
                    value_dim,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("ssm_out rowwise in copy: {e}")))?;
                let _ = grim_graph::emit_linear_dedup(
                    &mut graph_emitter,
                    &kda_buf.ssm_in_scratch[t],
                    out_proj.weight(),
                    &kda_buf.ssm_out_scratch[t],
                    act,
                    "ssm_out",
                    layer_idx,
                    grim_graph::QuantFlags::default(),
                    false,
                )?;
                dev.copy_slice_range(
                    &buffers.norm_buf[layer_idx],
                    t * hidden,
                    &kda_buf.ssm_out_scratch[t],
                    0,
                    hidden,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("ssm_out rowwise out copy: {e}")))?;
                launches += 1;
            }
            eprintln!("[rowwise-graph] ssm_out layer {layer_idx} rows={rows} launches={launches}");
        } else {
            let _ = grim_graph::emit_linear_dedup(
                &mut graph_emitter,
                &kda_buf.branch,
                out_proj.weight(),
                &buffers.norm_buf[layer_idx],
                act,
                "ssm_out",
                layer_idx,
                grim_graph::QuantFlags::default(),
                false,
            )?;
        }
        // Slot 20: the ssm_out projection result (norm_buf), for the graph-vs-eager
        // stage bisect.
        if std::env::var_os("GRIM_M2_LAYER_DUMP").is_some()
            && layer_idx
                == std::env::var("GRIM_M2_DUMP_LAYER")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(3)
        {
            let stride = grim_backend_rocm::decode_graph_buffers::M2_DUMP_SLOTS;
            if let Some(buf) = buffers.m2_dump.get(layer_idx * stride + 20) {
                let len = buffers.norm_buf[layer_idx]
                    .shape()
                    .elem_count()
                    .min(buf.shape().elem_count());
                dev.copy_slice_range(buf, 0, &buffers.norm_buf[layer_idx], 0, len)
                    .map_err(|e| grim_core::error::Error::Backend(format!("m2 ssm_out dump: {e}")))?;
            }
        }
        Ok(())
    }
}

// ─── DecodeGraphModel implementation for Qwen3.5 ───────────────────────────

impl Qwen35 {
    /// M6: the Qwen3.5 IR walk.
    ///
    /// The IR's RECURRENT nodes are dispatched to the task ring — the ring's
    /// `OP_RECURRENT` arm runs the same three device functions the block's KDA
    /// step runs (the short conv causal step, the batched gated delta rule and
    /// the head-norm gate), so the step goes to the ring INSTEAD of the
    /// block's method, never both.
    ///
    /// Every OTHER node goes through the model's ordinary launcher path for
    /// that stage — the fallback contract the IR conversion relies on. The
    /// ring's `OP_ATTENTION` arm is NOT the block's fused attention, and the
    /// ring's `OP_NORM` fixes an epsilon the model does not, so dispatching
    /// those would be a wrong answer, not a fast one.
    fn qwen35_interpret_ir(
        &self,
        graph: &mut DecodeGraph,
        token_id: u32,
        mut ring: Option<&mut grim_backend_rocm::kernels::task_ring::TaskRingContext>,
    ) -> Result<()> {
        let dev = dev_for_qwen35(self)?;
        set_current_hadamard_plan(self.hadamard_plan.as_ref());
        // Every segment's pos scalar starts at this step's position.
        let pos = graph.buffers.current_pos;
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        // This step's token, exactly as `forward_replay` does it: the gather
        // reads `token_ids_dev`, and only the capture ever wrote it. The pos
        // write comes FIRST — that order is load-bearing on the interpret
        // path (see the plan's M2 note on the interpreters' write order).
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;
        // The EMBEDDING GATHER. The walk runs the launchers instead of
        // replaying a captured graph, so the gather that `forward_capture`
        // RECORDS in the graph has to be LAUNCHED here. Without it the walk
        // reads whatever the capture left in `layer_input[0]`: the same token
        // at step 0 (so step 0 looks right) and a stale embedding from step 1
        // on (so step 1 diverges by an order of magnitude). This is the same
        // class of defect the M2 oracle found in Xing40 — a missing INPUT,
        // not an IR-fidelity failure.
        let emb_w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            emb_w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        // Prism inverse side (models/qwen35.cpp:750-754): FWHT then signs.
        if std::env::var_os("GRIM_HADAMARD_NO_INVERSE").is_none() {
            if let Some(plan) = current_hadamard_plan() {
                if plan.inverse.contains("token_embd.weight") {
                    let signs = plan.signs_for(&dev, hidden)
                        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                        .ok_or_else(|| grim_core::error::Error::Backend(
                            "prism.hadamard has no sign vector for width ".to_string() + &hidden.to_string(),
                        ))?;
                    let n_blk = (hidden / plan.block_size as usize) as u32;
                    let need = batch * hidden;
                    let scratch = hadamard_scratch_ensure(&dev, need)?;
                    if std::env::var_os("GRIM_HADAMARD_INVERSE_FWD").is_some() {
                        // experimental: signs then FWHT
                        dev.mul_into(&graph.buffers.layer_input[0], &*signs, scratch)
                            .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse signs: {e}")))?;
                        grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                            &dev,
                            scratch,
                            &graph.buffers.layer_input[0],
                            None,
                            1024,
                            n_blk,
                            batch,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse fwht: {e}")))?;
                    } else {
                        grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                            &dev,
                            &graph.buffers.layer_input[0],
                            scratch,
                            None,
                            1024,
                            n_blk,
                            batch,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse fwht: {e}")))?;
                        dev.mul_into(
                            scratch,
                            &*signs,
                            &graph.buffers.layer_input[0],
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse signs: {e}")))?;
                    }
                }
            }
        }

        // The ring's plan is derived from THIS IR, so its RECURRENT entries are
        // in the IR's node order — the same order the recurrent layers appear
        // in below.
        //
        // M7.1b: the step's deferred waits start from a ZEROED observation
        // buffer, so a wait that never runs cannot inherit the previous
        // step's "complete" and pass a step that never happened.
        if let Some(r) = ring.as_ref() {
            r.begin_step_waits(&dev).map_err(|e| {
                grim_core::error::Error::Backend(format!("qwen35 ring begin waits: {e}"))
            })?;
        }
        let mut recurrent_idx = 0usize;
        let has_emitter = graph.buffers.emitted_task_graph.is_some();
        let mut norm_already_fused = false;
        for (i, block) in self.blocks.iter().enumerate() {
            let blk_ord = match block.device {
                grim_tensor::Device::Rocm(ord) => ord,
                _ => dev.ordinal(),
            };
            let blk_dev = grim_backend_rocm::RocmDevice::shared(blk_ord);
            let _guard = grim_backend_rocm::DeviceGuard::set(blk_ord as i32);
            let mut dispatch = match ring.as_deref_mut() {
                Some(r) if !block.is_full_attention => {
                    let entry = r
                        .plan()
                        .recurrences()
                        .get(recurrent_idx)
                        .cloned()
                        .ok_or_else(|| {
                            grim_core::error::Error::Backend(format!(
                                "qwen35 interpret: the ring bound no RECURRENT entry for layer {i}"
                            ))
                        })?;
                    recurrent_idx += 1;
                    Some(KdaRingDispatch { ring: r, entry })
                }
                _ => None,
            };
            let next_norm = if has_emitter {
                None
            } else if i + 1 < self.blocks.len() {
                Some((
                    &self.blocks[i + 1].attn_norm.weight,
                    self.blocks[i + 1].attn_norm.eps,
                ))
            } else {
                Some((&self.output_norm.weight, self.output_norm.eps))
            };
            norm_already_fused = block.forward_graph_with_hadamard(
                i,
                &graph.buffers,
                &blk_dev,
                dispatch.as_mut(),
                None,
                next_norm,
                norm_already_fused,
                self.hadamard_plan.as_ref(),
            )?;
            if i + 1 < self.blocks.len() {
                let next_ord = match self.blocks[i + 1].device {
                    grim_tensor::Device::Rocm(ord) => ord,
                    _ => dev.ordinal(),
                };
                if blk_ord != next_ord {
                    if let Some(si) = graph.segments.iter().position(|s| s.layers.contains(&i)) {
                        if si + 1 < graph.segments.len() {
                            let s = &graph.segments[si];
                            let n = &graph.segments[si + 1];
                            let ev = graph
                                .boundary_evs
                                .get(si)
                                .copied()
                                .unwrap_or(std::ptr::null_mut());
                            if !ev.is_null() {
                                let src = &graph.buffers.boundary_out[si];
                                let dst = &graph.buffers.layer_input[n.layers.start];
                                let staging_ptr = graph
                                    .boundary_staging
                                    .get(si)
                                    .and_then(|st| st.as_ref())
                                    .map(|st| st.as_device_ptr());
                                grim_backend_rocm::peer_access::copy_boundary_ordered_with_staging(
                                    src,
                                    dst,
                                    s.stream,
                                    n.stream,
                                    ev,
                                    staging_ptr,
                                )
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "interpret boundary copy {si}: {e}"
                                    ))
                                })?;
                            }
                        }
                    }
                }
            }
        }
        if ring.is_some() && recurrent_idx == 0 {
            return Err(grim_core::error::Error::Backend(
                "qwen35 interpret: the ring took no RECURRENT node — the IR has no recurrent layer"
                    .into(),
            ));
        }

        // The head: the final norm and the output projection, on the LAST
        // segment's device (the head must live in the last segment's graph).
        let last_ord = match self.output.weight().device() {
            grim_tensor::Device::Rocm(o) => *o,
            _ => dev.ordinal(),
        };
        let last_dev = grim_backend_rocm::RocmDevice::shared(last_ord);
        {
            let _guard = grim_backend_rocm::DeviceGuard::set(last_ord as i32);
            self.forward_graph_head(graph, &last_dev, norm_already_fused)?;
        }

        // The devices the step touched.
        let mut ords = graph.buffers.layer_devices.clone();
        if !ords.contains(&dev.ordinal()) {
            ords.push(dev.ordinal());
        }
        if !ords.contains(&last_ord) {
            ords.push(last_ord);
        }
        for ord in ords {
            grim_backend_rocm::RocmDevice::shared(ord).synchronize();
        }

        // M7.1b: the deferred wait's VERIFICATION, read back ONCE for the
        // whole step — after the synchronise above, so the copy finds the
        // device idle rather than draining a live pipeline. The status is 2
        // (ST_COMPLETE) when the wait saw the descriptor finish, and 0
        // (ST_PENDING) when the spin ran out, which means the producer never
        // ran and the step read stale data.
        //
        // The verification is per-STEP rather than per-node, and the trade is
        // deliberate: a timeout is now reported at the end of the step
        // rather than at the layer that caused it. A decode step either
        // produces usable logits or it does not, so the step is the right
        // granularity — and it is the granularity that removes the drain the
        // M7.0 A/B measured.
        if let Some(r) = ring.as_ref() {
            let observed = r.verify_waits().map_err(|e| {
                grim_core::error::Error::Backend(format!("qwen35 ring wait verify: {e}"))
            })?;
            if observed != 2 {
                return Err(grim_core::error::Error::Backend(format!(
                    "qwen35 ring recurrent step did not complete (status {observed})"
                )));
            }
        }
        Ok(())
    }

    /// The final norm and the output projection (the head).
    ///
    /// Split out of `forward_capture` so the IR walk and the capture path run
    /// the SAME two launches — the head is where a duplicated entry point
    /// would show up first, because its output is the logits.
    fn forward_graph_head(
        &self,
        graph: &DecodeGraph,
        last_dev: &grim_backend_rocm::RocmDevice,
        norm_already_fused: bool,
    ) -> Result<()> {
        if !norm_already_fused {
            let h_shape = graph.buffers.head_input.shape().clone();
            last_dev
                .rms_norm_into(
                    &graph.buffers.head_input,
                    &**self.output_norm.weight.storage(),
                    self.output_norm.eps,
                    &graph.buffers.head_input,
                    &h_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;
        }
        // 5B.5 deletion: routed through the grim-graph emitter (the head path
        // records no IR node today; record_ir=false preserves that exactly).
        let mut graph_emitter = RocmGraphEmitter {
            dev: last_dev,
            emit: None,
        };
        let _ = grim_graph::emit_linear_dedup(
            &mut graph_emitter,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[self.blocks.len().saturating_sub(1)],
            "output",
            usize::MAX,
            grim_graph::QuantFlags::default(),
            false,
        )?;
        Ok(())
    }
}

/// Nextn draft-step decode graph + chained-draft plumbing (pinned staging
/// slot and event for the GRIM_MTP_DRAFT_CHAIN token handoff).
struct NextnDecodeGraph {
    dev_ord: usize,
    buffers: DecodeGraphBuffers,
    embed_in: RocmStorage,
    h_prev_in: RocmStorage,
    _eh_cat: RocmStorage,
    _eh_q81: RocmStorage,
    _normed_out: RocmStorage,
    graph_key: String,
    draft_tok_dev: RocmStorage,
    logits_clone_dev: RocmStorage,
    /// Persistent output ring (8 slots) eliminating per-step `alloc_gpu` for
    /// `[1, vocab]` logits and `[1, hidden]` block hidden in `draft_nextn_one_graph`.
    logits_ring: Vec<std::sync::Arc<RocmStorage>>,
    hidden_ring: Vec<std::sync::Arc<RocmStorage>>,
    ring_cursor: usize,
    pinned_tok: SendPtr,
    ev_tok: SendPtr,
}

impl Drop for NextnDecodeGraph {
    fn drop(&mut self) {
        // Teardown safety for GRIM_MTP_DRAFT_CHAIN (2026-11-27 defect): the
        // last enqueue leaves an async chain in flight (replay -> D2D clone ->
        // argmax -> pinned D2H -> event). The 6193448e lesson: freeing pinned
        // memory or destroying event/graph state under an in-flight copy is
        // the fault class that masquerades as a silent teardown failure.
        // Order: event sync -> device sync -> graph evict -> event destroy ->
        // pinned free, with LOUD breadcrumbs on any nonzero HIP rc so a
        // teardown failure can never again exit silently.
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(self.dev_ord as i32);
        unsafe {
            if !self.ev_tok.0.is_null() {
                let r = grim_backend_rocm::hipEventSynchronize(self.ev_tok.0);
                if r != 0 {
                    eprintln!("[chain-teardown] hipEventSynchronize rc={r}");
                }
            }
            let r = grim_backend_rocm::hipDeviceSynchronize();
            if r != 0 {
                eprintln!("[chain-teardown] hipDeviceSynchronize rc={r}");
            }
        }
        let dev = grim_backend_rocm::RocmDevice::shared(self.dev_ord);
        if dev.has_captured_graph(&self.graph_key) {
            if let Err(e) = dev.drop_captured_graph(&self.graph_key) {
                eprintln!("[chain-teardown] drop_captured_graph({}): {e}", self.graph_key);
            }
        }
        unsafe {
            if !self.ev_tok.0.is_null() {
                let r = grim_backend_rocm::hipEventDestroy(self.ev_tok.0);
                if r != 0 {
                    eprintln!("[chain-teardown] hipEventDestroy rc={r}");
                }
            }
            if !self.pinned_tok.0.is_null() {
                let r = grim_backend_rocm::hipHostFree(self.pinned_tok.0);
                if r != 0 {
                    eprintln!("[chain-teardown] hipHostFree rc={r}");
                }
            }
        }
    }
}

/// Raw-pointer newtype so nextn chain state can live in `Box<dyn Any + Send>`.
struct SendPtr(*mut std::ffi::c_void);
unsafe impl Send for SendPtr {}
impl Qwen35 {
    /// Snapshot recurrent (ShortConv + KDA) state inside `DecodeGraph` before speculative verification.
    /// When `accepted > 0`, first advances the live state by `accepted` tokens from row 0..accepted
    /// before taking the snapshot, or callers can restore the pre-step snapshot and advance `accepted` rows.
    pub fn snapshot_graph_recurrent(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>()) else {
            return Ok(());
        };
        if g.buffers.recurrent_ckpt.is_none() {
            g.buffers.recurrent_ckpt = Some(g.buffers.alloc_recurrent_checkpoint()?);
        }
        if let Some(ref ckpt) = g.buffers.recurrent_ckpt {
            g.buffers.snapshot_recurrent_state(ckpt, std::ptr::null_mut())?;
        }
        Ok(())
    }

    /// Commit M=2 speculative KDA state (`S_spec -> S`) when the draft token is accepted.
    pub fn commit_graph_spec_state(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        let g = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>());
        // Fail loud. A fully-accepted verify window MUST hand its recurrent
        // (KDA) state forward; a silent no-op here means the next window starts
        // from the PRE-verify state and surfaces one step later as a wrong
        // argmax (WI-2). Any unmet precondition is therefore an error, not a
        // quiet Ok — the caller (speculative verify) propagates it and the run
        // stops instead of decoding lossily.
        let g = g.ok_or_else(|| {
            grim_core::error::Error::Config(
                "commit_graph_spec_state: graph slot is not a captured DecodeGraph; \
                 a fully-accepted M=2 verify window cannot commit recurrent state"
                    .into(),
            )
        })?;
        const FUSE_NORM_GATE: bool = true;
        let fuse_norm_gate = FUSE_NORM_GATE;
        if g.buffers.batch < 2 {
            return Err(grim_core::error::Error::Config(format!(
                "commit_graph_spec_state: expected M>=2 verify batch, got batch={}; \
                 recurrent state would not be committed",
                g.buffers.batch
            )));
        }
        if !fuse_norm_gate {
            return Err(grim_core::error::Error::Config(
                "commit_graph_spec_state: GRIM_KDA_FUSED_NORM_GATE is off; the M=2 \
                 verify graph requires the fused norm gate to commit recurrent state"
                    .into(),
            ));
        }
        let ckpt = g.buffers.recurrent_ckpt.as_ref().ok_or_else(|| {
            grim_core::error::Error::Config(
                "commit_graph_spec_state: recurrent checkpoint missing; cannot commit \
                 KDA state for a fully-accepted verify window"
                    .into(),
            )
        })?;
        if g.buffers.batch == 2 {
            g.buffers.commit_kda_spec_state(ckpt, std::ptr::null_mut())?;
        }
        // For batch > 2 (M=3..8, MTP depth=2..4) no copy is needed, and this is
        // PROVEN at the launcher, not assumed: the `S_spec` detour exists only
        // for `t == 1 && batch == 2` (device_recurrent.rs:2405-2411), so for
        // batch > 2 every row writes `S` in place and the last row leaves the
        // final state there. Running the commit kernel here would copy the
        // batch-2 checkpoint over the live M>2 state - a regression, not a fix.
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!(
                "[spec-commit] batch={} fuse_norm_gate={} ckpt_present=true committed=true",
                g.buffers.batch, fuse_norm_gate,
            );
        }
        Ok(())
    }

    /// Append one KDA/GDN replay record to the graph buffer cursor. Host
    /// bookkeeping only; device-state binding is a separate increment.
    pub fn append_graph_replay_record(
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        token: u32,
        pos: u32,
    ) -> Result<()> {
        if let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>()) {
            g.buffers.append_replay_record(token, pos);
        }
        Ok(())
    }

    /// Commit the accepted prefix of graph replay records.
    pub fn commit_graph_replay_records(
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        accepted: usize,
    ) -> Result<()> {
        if let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>()) {
            g.buffers.commit_replay_records(accepted);
        }
        Ok(())
    }

    /// Chained-draft enqueue (GRIM_MTP_DRAFT_CHAIN=1, greedy, depth 1): stage
    /// the nextn draft step, replay its HIP graph, then D2D-snapshot
    /// `head_output` into a PERSISTENT clone buffer (stream-ordered) and
    /// argmax the clone with stage1/stage2 (async, device out), then pinned
    /// D2H + event. The host does NOT wait for the draft token.
    /// Ok(false) = declined (caller drafts serially this step).
    pub fn draft_nextn_enqueue_chained(
        &self,
        nextn: &crate::qwen35::Qwen35Nextn,
        token_id: u32,
        h_prev: &grim_tensor::Tensor,
        position: u32,
        nextn_cache: &mut crate::qwen35::Qwen35LayerCache,
        debug: bool,
    ) -> Result<bool> {
        use grim_backend_rocm::{HipMemcpyKind, RocmDevice};
        use grim_tensor::Device;

        let dev_ord = match nextn.block.device {
            Device::Rocm(o) => o,
            _ => return Ok(false),
        };
        let dev = RocmDevice::shared(dev_ord);
        let _guard = grim_backend_rocm::DeviceGuard::set(dev_ord as i32);

        let mut g_guard = nextn.graph.lock().unwrap_or_else(|e| e.into_inner());
        if g_guard
            .as_ref()
            .and_then(|b| b.downcast_ref::<NextnDecodeGraph>())
            .is_none()
        {
            // The serial draft path never builds this graph — capture it here.
            // Decline this step; the next enqueue finds the captured graph.
            drop(g_guard);
            let _ = self.draft_nextn_one_graph(nextn, token_id, h_prev, position, nextn_cache);
            if debug {
                eprintln!("[chain-debug] cold graph captured, declining this step");
            }
            return Ok(false);
        }
        let ng = g_guard
            .as_mut()
            .and_then(|b| b.downcast_mut::<NextnDecodeGraph>())
            .ok_or_else(|| {
                grim_core::error::Error::Backend("chained draft: nextn graph downcast".into())
            })?;

        // Stage inputs exactly like the graph-path replay entry.
        let embed = self.embed_token(token_id)?;
        let target_dev = Device::Rocm(ng.dev_ord);
        let embed_on_dev = if embed.device() == &target_dev {
            embed
        } else {
            grim_nn::modules::move_to_device(&embed, &target_dev)?
        };
        let h_prev_on_dev = if h_prev.device() == &target_dev {
            h_prev.clone()
        } else {
            grim_nn::modules::move_to_device(h_prev, &target_dev)?
        };

        let stream = dev.active_stream();
        let hidden = self.cfg.hidden_size;
        let h_bytes = hidden * std::mem::size_of::<f32>();
        if let (Some(dst), Some(src)) = (
            ng.embed_in.device_ptr(),
            embed_on_dev
                .storage()
                .as_any()
                .downcast_ref::<RocmStorage>()
                .and_then(|s| s.device_ptr()),
        ) {
            // SAFETY: `dst` is `ng.embed_in`, a [1, hidden] f32 device buffer,
            // and `src` is `embed_on_dev`'s device storage ([hidden] f32); both
            // are non-null and valid for `h_bytes = hidden * 4` on the context
            // pinned by the DeviceGuard at function entry. The copy is
            // stream-ordered before the graph replay that consumes it.
            unsafe {
                let _ = grim_backend_rocm::hipMemcpyAsync(
                    dst as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    h_bytes,
                    HipMemcpyKind::DeviceToDevice,
                    stream,
                );
            }
        }
        if let (Some(dst), Some(src)) = (
            ng.h_prev_in.device_ptr(),
            h_prev_on_dev
                .storage()
                .as_any()
                .downcast_ref::<RocmStorage>()
                .and_then(|s| s.device_ptr()),
        ) {
            // SAFETY: same contract as the embed copy above: `dst` is
            // `ng.h_prev_in` ([1, hidden] f32) and `src` is `h_prev_on_dev`'s
            // device storage; both are valid for `h_bytes` on this context.
            unsafe {
                let _ = grim_backend_rocm::hipMemcpyAsync(
                    dst as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    h_bytes,
                    HipMemcpyKind::DeviceToDevice,
                    stream,
                );
            }
        }

        let pos_u32 = position;
        let tot_u32 = nextn_cache.current_pos as u32;
        // Synchronous 4-byte H2D copies: `pos_u32`/`tot_u32` are stack locals, so
        // an async copy could still be in flight when this frame returns and the
        // locals die. The hazard is LATENT/UNPROVEN (HIP may stage small
        // pageable copies internally) - the chain-vs-serial 100-step gate
        // decides, not this comment.
        if let Some(pos_ptr) = ng.buffers.pos_dev.device_ptr() {
            // SAFETY: `pos_ptr` is `ng.buffers.pos_dev`'s device allocation,
            // valid for 4 bytes on the context pinned above; the source
            // `pos_u32` is a live stack local for the whole blocking copy.
            let res = unsafe {
                grim_backend_rocm::hipMemcpy(
                    pos_ptr as *mut std::ffi::c_void,
                    &pos_u32 as *const u32 as *const std::ffi::c_void,
                    4,
                    HipMemcpyKind::HostToDevice,
                )
            };
            if res != grim_backend_rocm::hipSuccess {
                return Err(grim_core::error::Error::Backend(format!(
                    "chained draft pos H2D: hipMemcpy rc={res}"
                )));
            }
        }
        if let Some(tot_ptr) = ng.buffers.layer_totals[0].device_ptr() {
            // SAFETY: `tot_ptr` is `layer_totals[0]`'s device allocation, valid
            // for 4 bytes on this context; `tot_u32` outlives the blocking copy.
            let res = unsafe {
                grim_backend_rocm::hipMemcpy(
                    tot_ptr as *mut std::ffi::c_void,
                    &tot_u32 as *const u32 as *const std::ffi::c_void,
                    4,
                    HipMemcpyKind::HostToDevice,
                )
            };
            if res != grim_backend_rocm::hipSuccess {
                return Err(grim_core::error::Error::Backend(format!(
                    "chained draft layer_totals H2D: hipMemcpy rc={res}"
                )));
            }
        }

        dev.replay_graph_force(&ng.graph_key)
            .map_err(|e| grim_core::error::Error::Backend(format!("nextn chain replay: {e}")))?;
        nextn_cache.current_pos += 1;

        let head_output_ptr = ng
            .buffers
            .head_output
            .device_ptr()
            .ok_or_else(|| grim_core::error::Error::Backend("chained draft: head_output no ptr".into()))?;
        let clone_ptr = ng
            .logits_clone_dev
            .device_ptr()
            .ok_or_else(|| grim_core::error::Error::Backend("chained draft: clone no ptr".into()))?;
        let draft_tok_ptr = ng
            .draft_tok_dev
            .device_ptr()
            .ok_or_else(|| grim_core::error::Error::Backend("chained draft: draft_tok_dev no ptr".into()))?;
        let pinned = ng.pinned_tok.0;
        let ev = ng.ev_tok.0;
        let vocab = self.cfg.vocab_size;
        drop(g_guard);

        // Snapshot the graph buffer into the persistent clone (stream-ordered
        // after the replay), then argmax over the CLONE — all async.
        // SAFETY: every handle belongs to `ng`/`dev` on the context pinned at
        // function entry and none is null (checked above): `head_output_ptr`
        // and `clone_ptr` are [1, vocab] f32 device buffers, `draft_tok_ptr`
        // points at >= 4 device bytes, `pinned` is the 4-byte pinned host slot
        // and `ev` is a live event created on this device. Both copies and the
        // event record are stream-ordered after the argmax kernel on `dev`'s
        // active stream, so the event observes the D2H copy.
        unsafe {
            grim_backend_rocm::hipMemcpyAsync(
                clone_ptr as *mut std::ffi::c_void,
                head_output_ptr as *const std::ffi::c_void,
                vocab * 4,
                HipMemcpyKind::DeviceToDevice,
                dev.active_stream(),
            );
        }
        dev.gpu_argmax_into_dev(clone_ptr, vocab, draft_tok_ptr)?;
        unsafe {
            grim_backend_rocm::hipMemcpyAsync(
                pinned,
                draft_tok_ptr as *const std::ffi::c_void,
                4,
                HipMemcpyKind::DeviceToHost,
                dev.active_stream(),
            );
            grim_backend_rocm::hipEventRecord(ev, dev.active_stream());
        }
        if debug {
            eprintln!("[chain-debug] enqueue done (async)");
        }
        Ok(true)
    }

    /// Read the chained draft token from the pinned staging slot.
    ///
    /// Contract X3: blocks on the producing event before reading.
    /// `read_volatile` alone only orders the compiler - it does not wait for
    /// the GPU copy - so a bare read can observe the previous window's token.
    pub fn read_chained_draft_token(&self, nextn: &crate::qwen35::Qwen35Nextn) -> u32 {
        let g_guard = nextn.graph.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ng) = g_guard.as_ref().and_then(|b| b.downcast_ref::<NextnDecodeGraph>()) else {
            return 0;
        };
        let (pinned, ev) = (ng.pinned_tok.0, ng.ev_tok.0);
        if pinned.is_null() || ev.is_null() {
            return 0;
        }
        // SAFETY: `ev` is the live event recorded after the pinned D2H copy and
        // `pinned` is the 4-byte pinned host allocation owned by `ng`; the
        // graph lock is held across the read so `ng` (and `pinned`) cannot be
        // freed underneath us. Synchronizing the event publishes the copy's
        // writes; the volatile read then cannot tear (the copy wrote all 4
        // bytes) and cannot be reordered before the sync by the compiler.
        unsafe {
            grim_backend_rocm::hipEventSynchronize(ev);
            std::ptr::read_volatile(pinned as *const u32)
        }
    }

    /// Block until the last chained draft's pinned copy has executed.
    pub fn drain_chained_draft(&self, nextn: &crate::qwen35::Qwen35Nextn) {
        let g_guard = nextn.graph.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ng) = g_guard.as_ref().and_then(|b| b.downcast_ref::<NextnDecodeGraph>()) else {
            return;
        };
        let ev = ng.ev_tok.0;
        drop(g_guard);
        unsafe {
            grim_backend_rocm::hipEventSynchronize(ev);
        }
    }
    /// Lever 3: HIP-Graph captured `Qwen35Nextn::forward_step` on `rocm:1`.
    /// Eliminates ~55 eager kernel launches and ~20 temp allocations per draft step.
    pub fn draft_nextn_one_graph(
        &self,
        nextn: &crate::qwen35::Qwen35Nextn,
        token_id: u32,
        h_prev: &grim_tensor::Tensor,
        position: u32,
        nextn_cache: &mut crate::qwen35::Qwen35LayerCache,
    ) -> Result<Option<(u32, grim_tensor::Tensor, grim_tensor::Tensor)>> {
        use grim_backend_rocm::{DecodeGraphBuffers, RocmDevice, RocmStorage};
        use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

        let dev_ord = match nextn.block.device {
            Device::Rocm(o) => o,
            _ => return Ok(None),
        };
        let ctx = std::env::var("GRIM_MTP_NEXTN_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 64)
            .unwrap_or(4096);
        if nextn_cache.current_pos + 1 >= ctx {
            return Ok(None);
        }

        let dev = RocmDevice::shared(dev_ord);
        let _guard = grim_backend_rocm::DeviceGuard::set(dev_ord as i32);

        let hidden = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let nh = self.cfg.num_heads;
        let n_kv = self.cfg.num_kv_heads;
        let hd = self.cfg.head_dim;
        let n_q = nextn
            .block
            .wq
            .as_ref()
            .map(|l| l.weight().shape().dims()[0])
            .unwrap_or(nh * hd);
        let n_attn_out = nh * hd;
        let n_k = n_kv * hd;
        let n_v = n_kv * hd;
        let inter = self.cfg.intermediate_size;

        let mut g_guard = nextn.graph.lock().unwrap_or_else(|e| e.into_inner());
        if g_guard.is_none() {
            let buffers = DecodeGraphBuffers::allocate_with_layer_devices(
                &dev,
                Some(&[dev_ord]),
                1,
                hidden,
                n_q,
                n_attn_out,
                n_k,
                n_v,
                inter,
                ctx,
                vocab,
                nh,
                1,
                0,
                0,
                0,
                0,
                0,
                        false,   // skip_kv_arenas
        )
            .map_err(|e| grim_core::error::Error::Backend(format!("nextn graph alloc: {e}")))?;

            let embed_in = RocmStorage::alloc_gpu(&Shape::new(vec![1, hidden]), DType::F32, &dev.allocator_handle(), dev_ord)
                .map_err(|e| grim_core::error::Error::Backend(format!("nextn embed_in: {e}")))?;
            let h_prev_in = RocmStorage::alloc_gpu(&Shape::new(vec![1, hidden]), DType::F32, &dev.allocator_handle(), dev_ord)
                .map_err(|e| grim_core::error::Error::Backend(format!("nextn h_prev_in: {e}")))?;
            let eh_cat = RocmStorage::alloc_gpu(&Shape::new(vec![1, 2 * hidden]), DType::F32, &dev.allocator_handle(), dev_ord)
                .map_err(|e| grim_core::error::Error::Backend(format!("nextn eh_cat: {e}")))?;
            let eh_q81_bytes = ((2 * hidden + 31) / 32) * 36;
            let eh_q81 = RocmStorage::alloc_gpu(&Shape::new(vec![eh_q81_bytes]), DType::U8, &dev.allocator_handle(), dev_ord)
                .map_err(|e| grim_core::error::Error::Backend(format!("nextn eh_q81: {e}")))?;
            let normed_out = RocmStorage::alloc_gpu(&Shape::new(vec![1, hidden]), DType::F32, &dev.allocator_handle(), dev_ord)
                .map_err(|e| grim_core::error::Error::Backend(format!("nextn normed_out: {e}")))?;

            // Chained-draft plumbing (GRIM_MTP_DRAFT_CHAIN=1).
            // Same size class as the known-good warm buffer: tiny 4-byte
            // pool blocks faulted as kernel targets on this path.
            let draft_tok_dev = RocmStorage::alloc_gpu(
                &Shape::new(vec![1, 256]),
                DType::F32,
                &dev.allocator_handle(),
                dev_ord,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("nextn draft_tok_dev: {e}")))?;
            // Persistent CLONE of head_output: the chain argmaxes over this
            // snapshot, never the graph buffer directly.
            let logits_clone_dev = RocmStorage::alloc_gpu(
                &Shape::new(vec![1, self.cfg.vocab_size]),
                DType::F32,
                &dev.allocator_handle(),
                dev_ord,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("nextn logits_clone_dev: {e}")))?;
            let mut pinned_raw: *mut std::ffi::c_void = std::ptr::null_mut();
            let hp = unsafe { grim_backend_rocm::hipHostMalloc(&mut pinned_raw, 4, 0) };
            if hp != 0 {
                return Err(grim_core::error::Error::Backend(format!("nextn pinned_tok: hipHostMalloc {hp}")));
            }
            let mut ev_raw: *mut std::ffi::c_void = std::ptr::null_mut();
            let ec = unsafe { grim_backend_rocm::hipEventCreate(&mut ev_raw) };
            if ec != 0 {
                return Err(grim_core::error::Error::Backend(format!("nextn ev_tok: hipEventCreate {ec}")));
            }
            // PRE-RESOLVE the argmax kernels on this device: unresolved JIT
            // during active stream work is the prime fault suspect.
            {
                let warm_n = 256usize;
                let warm = RocmStorage::alloc_gpu(
                    &Shape::new(vec![1, warm_n]),
                    DType::F32,
                    &dev.allocator_handle(),
                    dev_ord,
                )?;
                if let (Some(w), Some(t)) = (warm.device_ptr(), draft_tok_dev.device_ptr()) {
                    let _ = dev.gpu_argmax_into_dev(w, warm_n, t);
                    let _ = dev.synchronize();
                }
            }
            let tag = buffers.head_output.device_ptr().unwrap_or(0);
            // T2: the key carries the active MoE mode. Replay runs no host
            // code, so the arm decisions baked at capture cannot be
            // re-evaluated - a graph captured under Verify (M=1-bitwise arm)
            // must never be replayed under Decode (matrix arm), or vice versa.
            let graph_key = format!(
                "qwen35_nextn_step_{tag:x}_d{dev_ord}{}",
                grim_backend_rocm::device::routing::moe_arm::graph_key_suffix()
            );

            let h_shape = Shape::new(vec![1, hidden]);
            dev.begin_graph_capture_force(&graph_key)
                .map_err(|e| grim_core::error::Error::Backend(format!("nextn capture begin: {e}")))?;
            let capture_res: Result<()> = (|| {
                let stream = dev.active_stream();
                let h_bytes = hidden * std::mem::size_of::<f32>();
                let eh_ptr = eh_cat.device_ptr().ok_or_else(|| {
                    grim_core::error::Error::Backend("nextn eh_cat no ptr".into())
                })?;
                let norm_ptr = normed_out.device_ptr().ok_or_else(|| {
                    grim_core::error::Error::Backend("nextn normed_out no ptr".into())
                })?;

                // 1. enorm(embed_in) -> eh_cat[0..hidden]
                dev.rms_norm_into(
                    &embed_in,
                    &**nextn.enorm.weight.storage(),
                    nextn.enorm.eps,
                    &normed_out,
                    &h_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;
                unsafe {
                    let _ = grim_backend_rocm::hipMemcpyAsync(
                        eh_ptr as *mut std::ffi::c_void,
                        norm_ptr as *const std::ffi::c_void,
                        h_bytes,
                        grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                        stream,
                    );
                }

                // 2. hnorm(h_prev_in) -> eh_cat[hidden..2*hidden]
                dev.rms_norm_into(
                    &h_prev_in,
                    &**nextn.hnorm.weight.storage(),
                    nextn.hnorm.eps,
                    &normed_out,
                    &h_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;
                unsafe {
                    let _ = grim_backend_rocm::hipMemcpyAsync(
                        (eh_ptr + h_bytes as u64) as *mut std::ffi::c_void,
                        norm_ptr as *const std::ffi::c_void,
                        h_bytes,
                        grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                        stream,
                    );
                }

                // 3. eh_proj(eh_cat) -> buffers.layer_input[0]
                linear_into(
                    &dev,
                    &eh_cat,
                    nextn.eh_proj.weight(),
                    &buffers.layer_input[0],
                    &eh_q81,
                )?;

                // 4. blk.64 full-attention + FFN -> buffers.layer_output[0]
                let _ = nextn.block.forward_graph(0, &buffers, &dev, None, None, None, false)?;

                // 5. shared_head_norm(buffers.layer_output[0]) -> normed_out
                dev.rms_norm_into(
                    &buffers.layer_output[0],
                    &**nextn.shared_head_norm.weight.storage(),
                    nextn.shared_head_norm.eps,
                    &normed_out,
                    &h_shape,
                )
                .map_err(grim_core::error::Error::Tensor)?;

                // 6. output_head(normed_out) -> buffers.head_output
                // Use fast Q8_1 dot4 GEMV for Q6_K draft head (~1.8 ms vs ~6 ms f32act).
                let out_w = self.output.weight();
                let mut used_q6k_q81 = false;
                if format!("{:?}", out_w.dtype().storage).contains("Q6K") {
                    if let Some(w_rocm) = out_w.storage().as_any().downcast_ref::<RocmStorage>() {
                        dev.launch_quantize_q8_1(&normed_out, &buffers.act_q81_buf[0], 1, hidden)
                            .map_err(|e| grim_core::error::Error::Backend(format!("nextn head q81: {e}")))?;
                        dev.launch_dot4_q6k_q81_gemv_sub_v3_prefetch_for_ab(
                            &buffers.act_q81_buf[0],
                            w_rocm,
                            &buffers.head_output,
                            1,
                            vocab,
                            hidden,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("nextn head q6k: {e}")))?;
                        used_q6k_q81 = true;
                    }
                }
                if !used_q6k_q81 {
                    linear_into(
                        &dev,
                        &normed_out,
                        out_w,
                        &buffers.head_output,
                        &buffers.act_q81_buf[0],
                    )?;
                }

                Ok(())
            })();
            let end_res = dev.end_graph_capture_force(&graph_key);
            capture_res?;
            end_res.map_err(|e| grim_core::error::Error::Backend(format!("nextn capture end: {e}")))?;

            let mut logits_ring = Vec::with_capacity(8);
            let mut hidden_ring = Vec::with_capacity(8);
            for _ in 0..8 {
                logits_ring.push(std::sync::Arc::new(
                    RocmStorage::alloc_gpu(
                        &Shape::new(vec![1, vocab]),
                        DType::F32,
                        &dev.allocator_handle(),
                        dev_ord,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("nextn logits_ring: {e}")))?,
                ));
                hidden_ring.push(std::sync::Arc::new(
                    RocmStorage::alloc_gpu(
                        &Shape::new(vec![1, hidden]),
                        DType::F32,
                        &dev.allocator_handle(),
                        dev_ord,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("nextn hidden_ring: {e}")))?,
                ));
            }
            *g_guard = Some(Box::new(NextnDecodeGraph {
                dev_ord,
                buffers,
                embed_in,
                h_prev_in,
                _eh_cat: eh_cat,
                _eh_q81: eh_q81,
                _normed_out: normed_out,
                graph_key,
                draft_tok_dev,
                logits_clone_dev,
                logits_ring,
                hidden_ring,
                ring_cursor: 0,
                pinned_tok: SendPtr(pinned_raw),
                ev_tok: SendPtr(ev_raw),
            }));
        }

        let ng = g_guard
            .as_mut()
            .and_then(|b| b.downcast_mut::<NextnDecodeGraph>())
            .ok_or_else(|| grim_core::error::Error::Backend("nextn graph downcast".into()))?;

        // Stage inputs: embed(token_id) and h_prev -> ng.embed_in, ng.h_prev_in on dev_ord
        let embed = self.embed_token(token_id)?;
        let target_dev = Device::Rocm(ng.dev_ord);
        let embed_on_dev = if embed.device() == &target_dev {
            embed
        } else {
            grim_nn::modules::move_to_device(&embed, &target_dev)?
        };
        let h_prev_on_dev = if h_prev.device() == &target_dev {
            h_prev.clone()
        } else {
            grim_nn::modules::move_to_device(h_prev, &target_dev)?
        };

        let stream = dev.active_stream();
        let h_bytes = hidden * std::mem::size_of::<f32>();
        if let (Some(dst), Some(src)) = (
            ng.embed_in.device_ptr(),
            embed_on_dev
                .storage()
                .as_any()
                .downcast_ref::<RocmStorage>()
                .and_then(|s| s.device_ptr()),
        ) {
            unsafe {
                let _ = grim_backend_rocm::hipMemcpyAsync(
                    dst as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    h_bytes,
                    grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                    stream,
                );
            }
        }
        if let (Some(dst), Some(src)) = (
            ng.h_prev_in.device_ptr(),
            h_prev_on_dev
                .storage()
                .as_any()
                .downcast_ref::<RocmStorage>()
                .and_then(|s| s.device_ptr()),
        ) {
            unsafe {
                let _ = grim_backend_rocm::hipMemcpyAsync(
                    dst as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    h_bytes,
                    grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                    stream,
                );
            }
        }

        // Update position and KV cache length (supports rollback cleanly!)
        let pos_u32 = position;
        let tot_u32 = nextn_cache.current_pos as u32;
        // Synchronous 4-byte H2D copies: `pos_u32`/`tot_u32` are stack locals, so
        // an async copy could still be in flight when this frame returns and the
        // locals die. The hazard is LATENT/UNPROVEN (HIP may stage small
        // pageable copies internally) - the chain-vs-serial 100-step gate
        // decides, not this comment.
        if let Some(pos_ptr) = ng.buffers.pos_dev.device_ptr() {
            // SAFETY: `pos_ptr` is `ng.buffers.pos_dev`'s device allocation,
            // valid for 4 bytes on the context pinned by the DeviceGuard at
            // function entry; `pos_u32` is a live stack local for the whole
            // blocking copy.
            let res = unsafe {
                grim_backend_rocm::hipMemcpy(
                    pos_ptr as *mut std::ffi::c_void,
                    &pos_u32 as *const u32 as *const std::ffi::c_void,
                    std::mem::size_of::<u32>(),
                    grim_backend_rocm::HipMemcpyKind::HostToDevice,
                )
            };
            if res != grim_backend_rocm::hipSuccess {
                return Err(grim_core::error::Error::Backend(format!(
                    "nextn draft pos H2D: hipMemcpy rc={res}"
                )));
            }
        }
        if let Some(tot_ptr) = ng.buffers.layer_totals[0].device_ptr() {
            // SAFETY: `tot_ptr` is `layer_totals[0]`'s device allocation, valid
            // for 4 bytes on this context; `tot_u32` outlives the blocking copy.
            let res = unsafe {
                grim_backend_rocm::hipMemcpy(
                    tot_ptr as *mut std::ffi::c_void,
                    &tot_u32 as *const u32 as *const std::ffi::c_void,
                    std::mem::size_of::<u32>(),
                    grim_backend_rocm::HipMemcpyKind::HostToDevice,
                )
            };
            if res != grim_backend_rocm::hipSuccess {
                return Err(grim_core::error::Error::Backend(format!(
                    "nextn draft layer_totals H2D: hipMemcpy rc={res}"
                )));
            }
        }

        // Single HIP graph replay for the entire nextn draft step!
        dev.replay_graph_force(&ng.graph_key)
            .map_err(|e| grim_core::error::Error::Backend(format!("nextn replay: {e}")))?;

        nextn_cache.current_pos += 1;

        // Reuse persistent output ring slots (zero per-step alloc_gpu!)
        let ring_idx = ng.ring_cursor % ng.logits_ring.len();
        ng.ring_cursor = ng.ring_cursor.wrapping_add(1);
        let logits_s = ng.logits_ring[ring_idx].clone();
        if let (Some(dst), Some(src)) = (logits_s.device_ptr(), ng.buffers.head_output.device_ptr()) {
            unsafe {
                let _ = grim_backend_rocm::hipMemcpyAsync(
                    dst as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    vocab * std::mem::size_of::<f32>(),
                    grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                    stream,
                );
            }
        }
        let hidden_s = ng.hidden_ring[ring_idx].clone();
        if let (Some(dst), Some(src)) = (hidden_s.device_ptr(), ng.buffers.layer_output[0].device_ptr()) {
            unsafe {
                let _ = grim_backend_rocm::hipMemcpyAsync(
                    dst as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    h_bytes,
                    grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                    stream,
                );
            }
        }

        let logits = Tensor::new(
            logits_s,
            Shape::new(vec![1, vocab]),
            DType::F32,
            QuantProvenance::GrimNative,
            target_dev.clone(),
        );
        let block_hidden = Tensor::new(
            hidden_s,
            Shape::new(vec![1, hidden]),
            DType::F32,
            QuantProvenance::GrimNative,
            target_dev,
        );
        let tok = Self::argmax_last_logits(&logits, vocab)?;
        Ok(Some((tok, logits, block_hidden)))
    }

    /// Restore recurrent (ShortConv + KDA) state inside `DecodeGraph` on speculative rejection,
    /// then advance only the KDA/ShortConv state (and `layer_totals`/`pos_dev`) for the `accepted`
    /// prefix (`1 <= accepted < batch`) using the projections (`q_buf`, `kda.alpha`, `kda.beta`, `kda.gate`)
    /// already computed during the M-token verify replay! Zero GEMVs, zero full-graph replay (~1 ms total).
    pub fn rollback_graph_to_accepted(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        base_pos: u32,
        accepted: usize,
    ) -> Result<()> {
        let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>()) else {
            return Ok(());
        };
        // 1. Restore recurrent checkpoint:
        //    - For M=2 (`g.buffers.batch == 2`), `recurrent_ckpt` was captured *between* t=0 and t=1
        //      inside the M=2 graph, so it ALREADY holds the exact post-row-0 (`base_pos + 1`) state!
        //      When `accepted == 1` (the common M=2 reject case), restoring it completes rollback
        //      with ZERO KDA kernel replay!
        let post_row0_ready = g.buffers.batch == 2 && accepted == 1 && g.buffers.recurrent_ckpt.is_some();
        if std::env::var_os("GRIM_KDA_REPLAY_LOG").is_some() {
            let kda = g
                .buffers
                .kda
                .get(0)
                .and_then(|o| o.as_ref())
                .and_then(|k| crate::qwen35::probe_state_hash(&k.state))
                .map(|v| format!("{v:016x}"))
                .unwrap_or_else(|| "none".into());
            let conv = g
                .buffers
                .sc_state
                .get(0)
                .and_then(|s| crate::qwen35::probe_state_hash(s))
                .map(|v| format!("{v:016x}"))
                .unwrap_or_else(|| "none".into());
            eprintln!(
                "[kda-replay] pre accepted={accepted} post_row0_ready={post_row0_ready} rows={} kda={kda} conv={conv}",
                g.buffers.batch
            );
        }
        const FUSE_NORM_GATE: bool = true;
        let fuse_norm_gate = FUSE_NORM_GATE;
        if let Some(ref ckpt) = g.buffers.recurrent_ckpt {
            if post_row0_ready && fuse_norm_gate {
                // Lever 4: KDA `S` is already at `S_post_row0` (t=1 wrote to `S_spec`),
                // so only ShortConv state (3.4 MB) needs restoring!
                g.buffers.restore_sc_only_recurrent_state(ckpt, std::ptr::null_mut())?;
            } else {
                g.buffers.restore_recurrent_state(ckpt, std::ptr::null_mut())?;
            }
        }
        // 2. Re-run only the causal state-update kernels (ShortConv + KDA gated delta rule) for
        // the `accepted` prefix when `recurrent_ckpt` was pre-row-0 (e.g. M>2).
        if accepted > 0 && !post_row0_ready {
            let prev_batch = g.buffers.batch;
            // Row count is load-bearing and `accepted` is the measured-correct
            // value: both `accepted + 1` variants regressed the 25-run graph
            // soak from 6 HARD to 19 (2026-12-19), one through the batch==2
            // `S_spec` mode and one through the in-place mode. The probe's
            // one-update lag has another mechanism.
            g.buffers.batch = accepted;
            let pool_tag = g.buffers.head_input.device_ptr().unwrap_or(0);
            let mut seen_ords: Vec<usize> = Vec::new();
            for block in &self.blocks {
                if block.is_full_attention {
                    continue;
                }
                let ord = match block.device {
                    grim_tensor::Device::Rocm(o) => o,
                    _ => 0,
                };
                if !seen_ords.contains(&ord) {
                    seen_ords.push(ord);
                }
            }
            for &blk_ord in &seen_ords {
                let blk_dev = grim_backend_rocm::RocmDevice::shared(blk_ord);
                let _guard = grim_backend_rocm::DeviceGuard::set(blk_ord as i32);
                let key = format!("kda_rb_{pool_tag:x}_d{blk_ord}_a{accepted}");
                if blk_dev.has_captured_graph(&key) {
                    // A replay error must not be laundered into "not captured":
                    // that path would try to re-capture over a live graph and
                    // the caller would continue on un-restored state.
                    if blk_dev.replay_graph_force(&key)? {
                        continue;
                    }
                }
                let captured = if blk_dev.begin_graph_capture_force(&key).is_ok() {
                    let mut ok = true;
                    for (i, block) in self.blocks.iter().enumerate() {
                        if block.is_full_attention {
                            continue;
                        }
                        let ord = match block.device {
                            grim_tensor::Device::Rocm(o) => o,
                            _ => 0,
                        };
                        if ord == blk_ord
                            && block
                                .forward_graph_recurrent_kda(i, &g.buffers, &blk_dev, false, false)
                                .is_err()
                        {
                            ok = false;
                            break;
                        }
                    }
                    ok && blk_dev.end_graph_capture_force(&key).is_ok()
                } else {
                    false
                };
                if captured {
                    let _ = blk_dev.replay_graph_force(&key)?;
                } else {
                    for (i, block) in self.blocks.iter().enumerate() {
                        if block.is_full_attention {
                            continue;
                        }
                        let ord = match block.device {
                            grim_tensor::Device::Rocm(o) => o,
                            _ => 0,
                        };
                        if ord == blk_ord {
                            block.forward_graph_recurrent_kda(i, &g.buffers, &blk_dev, false, false)?;
                        }
                    }
                }
            }
            g.buffers.batch = prev_batch;
            if std::env::var_os("GRIM_KDA_REPLAY_LOG").is_some() {
                let kda = g
                    .buffers
                    .kda
                    .get(0)
                    .and_then(|o| o.as_ref())
                    .and_then(|k| crate::qwen35::probe_state_hash(&k.state))
                    .map(|v| format!("{v:016x}"))
                    .unwrap_or_else(|| "none".into());
                let conv = g
                    .buffers
                    .sc_state
                    .get(0)
                    .and_then(|s| crate::qwen35::probe_state_hash(s))
                    .map(|v| format!("{v:016x}"))
                    .unwrap_or_else(|| "none".into());
                eprintln!(
                    "[kda-replay] post accepted={accepted} post_row0_ready={post_row0_ready} rows={} kda={kda} conv={conv}",
                    g.buffers.batch
                );
            }
        }
        // 3. Set KV `current_pos`, `pos_dev`, and `layer_totals` to `base_pos + accepted`.
        let new_pos = base_pos + accepted as u32;
        g.buffers.current_pos = new_pos;
        g.buffers
            .write_pos_all_segments(new_pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos rollback: {e}")))?;
        g.buffers
            .write_layer_totals(new_pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write layer_totals rollback: {e}")))?;
        Ok(())
    }

    /// Checked form of [`Self::rollback_graph_to_accepted`] (contract X1).
    ///
    /// `Ok(true)` only when a graph was present and the rollback completed: on
    /// success the graph cursor and its device mirrors are at
    /// `base_pos + accepted` (step 3 of the delegate writes them last).
    /// `Ok(false)` for an empty slot or a non-graph payload, so a caller can
    /// tell "restored" from "nothing to restore" and rebuild eagerly. Restore
    /// and replay errors propagate as `Err` - they are never mapped to `false`.
    pub fn rollback_graph_to_accepted_checked(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        base_pos: u32,
        accepted: usize,
    ) -> Result<bool> {
        {
            let Some(g) = graph_slot
                .as_mut()
                .and_then(|a| a.downcast_mut::<DecodeGraph>())
            else {
                return Ok(false);
            };
            // Without a checkpoint only the M=2 / accepted==1 case restores
            // exactly (the graph checkpointed post-row-0); anything else would
            // replay KDA on top of the post-window state and still look like a
            // success.
            let post_row0_ready =
                g.buffers.batch == 2 && accepted == 1 && g.buffers.recurrent_ckpt.is_some();
            if accepted > 0 && !post_row0_ready && g.buffers.recurrent_ckpt.is_none() {
                return Ok(false);
            }
        }
        self.rollback_graph_to_accepted(graph_slot, base_pos, accepted)?;
        Ok(true)
    }

    /// Restore recurrent (ShortConv + KDA) state inside `DecodeGraph` on speculative rejection.
    pub fn restore_graph_recurrent(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>()) else {
            return Ok(());
        };
        if let Some(ref ckpt) = g.buffers.recurrent_ckpt {
            g.buffers.restore_recurrent_state(ckpt, std::ptr::null_mut())?;
        }
        Ok(())
    }

    /// Phase C: D2D-sync live post-decode state (`kda_state`, `conv_state`,
    /// `k_arena`/`v_arena`, and `current_pos`) from `DecodeGraphBuffers` back
    /// into the session's eager `Vec<Qwen35LayerCache>` at turn end so
    /// multi-turn decode outputs can be snapshotted into the radix prefix cache.
    pub fn sync_eager_from_decode_graph(
        &self,
        graph: &DecodeGraph,
        session: &mut dyn grim_core::session::SessionT,
    ) -> Result<usize> {
        let pos = graph.buffers.current_pos as usize;
        let Some(caches) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<crate::qwen35::Qwen35LayerCache>>())
        else {
            return Ok(pos);
        };
        let mut synced = Vec::new();
        for &ord in &graph.buffers.layer_devices {
            if !synced.contains(&ord) {
                grim_backend_rocm::RocmDevice::shared(ord).synchronize();
                synced.push(ord);
            }
        }
        for (i, c) in caches.iter_mut().enumerate() {
            c.current_pos = pos;
            let ord = graph.buffers.layer_devices.get(i).copied().unwrap_or(0);
            let _g = grim_backend_rocm::DeviceGuard::set(ord as i32);
            if let (Some(kda_buf), Some(dst)) = (graph.buffers.kda.get(i).and_then(|o| o.as_ref()), c.ssm_state_dev.as_ref()) {
                if let Some(dst_rocm) = dst.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    if let (Some(sp), Some(dp)) = (kda_buf.state.device_ptr_u64(), dst_rocm.device_ptr_u64()) {
                        let bytes = kda_buf.state.bytes().min(dst_rocm.bytes());
                        unsafe {
                            let _ = grim_backend_rocm::hipMemcpyAsync(
                                dp as *mut std::ffi::c_void,
                                sp as *const std::ffi::c_void,
                                bytes,
                                grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                                std::ptr::null_mut(),
                            );
                        }
                    }
                }
            }
            if let (Some(sc_buf), Some(dst)) = (graph.buffers.sc_state.get(i), c.conv_state_dev.as_ref()) {
                if let Some(dst_rocm) = dst.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    if let (Some(sp), Some(dp)) = (sc_buf.device_ptr_u64(), dst_rocm.device_ptr_u64()) {
                        let bytes = sc_buf.bytes().min(dst_rocm.bytes());
                        unsafe {
                            let _ = grim_backend_rocm::hipMemcpyAsync(
                                dp as *mut std::ffi::c_void,
                                sp as *const std::ffi::c_void,
                                bytes,
                                grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                                std::ptr::null_mut(),
                            );
                        }
                    }
                }
            }
        }
        for &ord in &synced {
            grim_backend_rocm::RocmDevice::shared(ord).synchronize();
        }
        Ok(pos)
    }

    /// Step 0A: Drop eager `k_device`/`v_device` arenas after `DecodeGraph` has
    /// been seeded from them, and flush idle ROCm caching-allocator blocks so
    /// duplicate KV VRAM (`516 MiB/card` @ `28k`, `4.50 GiB/card` @ `262,144`)
    /// is returned immediately. Opt-out via `GRIM_KEEP_EAGER_KV=1`.
    pub fn release_eager_kv_arenas(&self, session: &mut dyn grim_core::session::SessionT) -> usize {
        if matches!(
            std::env::var("GRIM_KEEP_EAGER_KV").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            return 0;
        }
        let Some(caches) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<crate::qwen35::Qwen35LayerCache>>())
        else {
            return 0;
        };
        let mut freed = 0usize;
        let mut ords = Vec::new();
        for c in caches.iter_mut() {
            if let Some(k) = c.k_device.take() {
                if let Some(r) = k.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    freed += r.bytes();
                    if !ords.contains(&r.device_ordinal()) {
                        ords.push(r.device_ordinal());
                    }
                }
            }
            if let Some(v) = c.v_device.take() {
                if let Some(r) = v.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    freed += r.bytes();
                    if !ords.contains(&r.device_ordinal()) {
                        ords.push(r.device_ordinal());
                    }
                }
            }
        }
        for ord in ords {
            let _g = grim_backend_rocm::DeviceGuard::set(ord as i32);
            grim_backend_rocm::RocmDevice::shared(ord)
                .allocator_handle()
                .empty_cache();
        }
        freed
    }

    /// Track 2: Zero-copy adoption of pre-sized eager Q8_1 `k_device`/`v_device`
    /// arenas into `DecodeGraph` BEFORE graph buffer allocation, eliminating the
    /// 2x transient KV VRAM peak at decode step 1 (enables `decode-graph: active`
    /// at 200k/262k on dual 16 GB cards). Opt-out via `GRIM_KEEP_EAGER_KV=1`.
    fn take_eager_kv_for_graph(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        kv_cap: usize,
    ) -> (Vec<Option<(grim_backend_rocm::RocmStorage, grim_backend_rocm::RocmStorage)>>, usize) {
        let mut out: Vec<Option<(grim_backend_rocm::RocmStorage, grim_backend_rocm::RocmStorage)>> =
            (0..self.blocks.len()).map(|_| None).collect();
        if matches!(
            std::env::var("GRIM_KEEP_EAGER_KV").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            return (out, 0);
        }
        let fmt = crate::qwen35::kv_arena_format_qwen(&self.device);
        if !matches!(
            fmt,
            grim_backend_rocm::KvArenaFormat::Q8_1 | grim_backend_rocm::KvArenaFormat::K8V4
        ) {
            return (out, 0);
        }
        let Some(caches) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<crate::qwen35::Qwen35LayerCache>>())
        else {
            return (out, 0);
        };
        let k_row_bytes = self.cfg.num_kv_heads
            * (self.cfg.head_dim / 32)
            * if fmt == grim_backend_rocm::KvArenaFormat::K6V4 { 28 } else { 36 };
        let v_row_bytes = if matches!(
            fmt,
            grim_backend_rocm::KvArenaFormat::K8V4 | grim_backend_rocm::KvArenaFormat::K6V4
        ) {
            self.cfg.num_kv_heads * (self.cfg.head_dim / 32) * 20
        } else {
            k_row_bytes
        };
        let k_expected = kv_cap * k_row_bytes;
        let v_expected = kv_cap * v_row_bytes;
        let mut adopted_bytes = 0usize;
        for (l, c) in caches.iter_mut().enumerate() {
            if !self.blocks.get(l).map_or(false, |b| b.is_full_attention) {
                continue;
            }
            let can_adopt = match (&c.k_device, &c.v_device) {
                (Some(k), Some(v)) => {
                    let kr = k.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                    let vr = v.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                    match (kr, vr) {
                        (Some(kr), Some(vr)) => {
                            kr.bytes() >= k_expected
                                && vr.bytes() >= v_expected
                                && kr.shape().dims().first().copied().unwrap_or(0) >= kv_cap
                        }
                        _ => false,
                    }
                }
                _ => false,
            };
            if can_adopt {
                let kb = c.k_device.take().unwrap();
                let vb = c.v_device.take().unwrap();
                let kr = *kb.into_any().downcast::<grim_backend_rocm::RocmStorage>().unwrap();
                let vr = *vb.into_any().downcast::<grim_backend_rocm::RocmStorage>().unwrap();
                adopted_bytes += kr.bytes() + vr.bytes();
                out[l] = Some((kr, vr));
            }
        }
        // Flush cached prefill scratch slabs back to HIP before DecodeGraph's
        // free-VRAM check so long-context (200k) capture does not see stale 0.00 GB free.
        if adopted_bytes > 0 {
            let mut ords = Vec::new();
            for b in &self.blocks {
                if let grim_tensor::Device::Rocm(ord) = b.device {
                    if !ords.contains(&ord) {
                        ords.push(ord);
                    }
                }
            }
            for ord in ords {
                let _g = grim_backend_rocm::DeviceGuard::set(ord as i32);
                grim_backend_rocm::RocmDevice::shared(ord)
                    .allocator_handle()
                    .empty_cache();
            }
        }
        (out, adopted_bytes)
    }

    fn return_pending_adopted_kv_impl(&self, session: &mut dyn grim_core::session::SessionT) {
        let Some(pending) = QWEN35_PENDING_ADOPTED_KV.with(|cell| cell.borrow_mut().take()) else {
            return;
        };
        let Some(caches) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<crate::qwen35::Qwen35LayerCache>>())
        else {
            return;
        };
        for (l, pair) in pending.into_iter().enumerate() {
            if let Some((k_a, v_a)) = pair {
                if let Some(c) = caches.get_mut(l) {
                    c.k_device = Some(Box::new(k_a));
                    c.v_device = Some(Box::new(v_a));
                }
            }
        }
    }

    /// Snapshot the first `rows` rows of adopted KV arenas before
    /// `forward_capture` warmup runs with `total_tokens_dev == 0` (which
    /// overwrites them). The arena is position-major with a row stride of
    /// exactly `row_bytes` (arena size == kv_cap * row_bytes), so a contiguous
    /// copy of `rows * row_bytes` from the arena start covers rows `0..rows`.
    /// `rows` MUST be the batch the warmup/capture forwards run with: the M=2
    /// verify warms up at batch 2 and writes rows 0 AND 1; saving only row 0
    /// left row 1 holding warmup garbage in every adopted prompt arena.
    /// Probe (`GRIM_M2_ARENA_DUMP`): raw first 64 KiB of layer 3's K/V arena,
    /// tagged so the warmup / restore / pre-replay states can be compared.
    fn dump_l3_arena(dir: &str, tag: &str, buffers: &DecodeGraphBuffers) {
        use grim_tensor::BackendStorage as _;
        let _ = std::fs::create_dir_all(dir);
        let mut arenas: Vec<(&str, &grim_backend_rocm::RocmStorage)> = vec![
            ("k", &buffers.k_arena[3]),
            ("v", &buffers.v_arena[3]),
        ];
        // Q8_1 scale sidecars, one f32 per (row, kv_head).
        if let Some(a) = buffers.k_scale_arena.get(3) {
            arenas.push(("kscale", a));
        }
        if let Some(a) = buffers.v_scale_arena.get(3) {
            arenas.push(("vscale", a));
        }
        for (name, arena) in arenas {
            let _dg = grim_backend_rocm::DeviceGuard::set(arena.device_ordinal() as i32);
            let _ = name;
            if let Some(p) = arena.device_ptr() {
                let n = 64 * 1024;
                let mut host = vec![0u8; n];
                unsafe {
                    let _ = grim_backend_rocm::hipMemcpy(
                        host.as_mut_ptr() as *mut std::ffi::c_void,
                        p as *const std::ffi::c_void,
                        n,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    );
                }
                let _ = std::fs::write(format!("{dir}/{tag}_arena_{name}3.bin"), &host);
            }
        }
    }

    fn snapshot_adopted_row0(
        g: &DecodeGraph,
        adopted_mask: &[bool],
        k_row_bytes: usize,
        v_row_bytes: usize,
        rows: usize,
    ) -> Vec<(usize, Vec<u8>, Vec<u8>)> {
        let rows = rows.max(1);
        let mut saved = Vec::new();
        for (l, &is_adopted) in adopted_mask.iter().enumerate() {
            if !is_adopted {
                continue;
            }
            let k_a = &g.buffers.k_arena[l];
            let v_a = &g.buffers.v_arena[l];
            let mut k_buf = vec![0u8; k_row_bytes * rows];
            let mut v_buf = vec![0u8; v_row_bytes * rows];
            let ord = k_a.device_ordinal();
            let _dg = grim_backend_rocm::DeviceGuard::set(ord as i32);
            if let (Some(kp), Some(vp)) = (k_a.device_ptr_u64(), v_a.device_ptr_u64()) {
                unsafe {
                    let _ = grim_backend_rocm::device::handles::hipMemcpy(
                        k_buf.as_mut_ptr() as *mut std::ffi::c_void,
                        kp as *const std::ffi::c_void,
                        k_row_bytes * rows,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    );
                    let _ = grim_backend_rocm::device::handles::hipMemcpy(
                        v_buf.as_mut_ptr() as *mut std::ffi::c_void,
                        vp as *const std::ffi::c_void,
                        v_row_bytes * rows,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    );
                }
                saved.push((l, k_buf, v_buf));
            }
        }
        saved
    }

    /// Restore the rows saved by [`Self::snapshot_adopted_row0`] (buffer length
    /// carries the row count) after `end_capture()`.
    fn restore_adopted_row0(g: &DecodeGraph, saved: &[(usize, Vec<u8>, Vec<u8>)]) {
        for (l, k_buf, v_buf) in saved {
            let k_a = &g.buffers.k_arena[*l];
            let v_a = &g.buffers.v_arena[*l];
            let ord = k_a.device_ordinal();
            let _dg = grim_backend_rocm::DeviceGuard::set(ord as i32);
            if let (Some(kp), Some(vp)) = (k_a.device_ptr_u64(), v_a.device_ptr_u64()) {
                unsafe {
                    let _ = grim_backend_rocm::device::handles::hipMemcpy(
                        kp as *mut std::ffi::c_void,
                        k_buf.as_ptr() as *const std::ffi::c_void,
                        k_buf.len(),
                        grim_backend_rocm::HipMemcpyKind::HostToDevice,
                    );
                    let _ = grim_backend_rocm::device::handles::hipMemcpy(
                        vp as *mut std::ffi::c_void,
                        v_buf.as_ptr() as *const std::ffi::c_void,
                        v_buf.len(),
                        grim_backend_rocm::HipMemcpyKind::HostToDevice,
                    );
                }
            }
        }
    }

    /// Lossless fallback: restore row 0 and move adopted KV arenas back into `session`.
    fn return_adopted_kv_to_session_impl(
        &self,
        mut g: DecodeGraph,
        session: &mut dyn grim_core::session::SessionT,
        adopted_mask: &[bool],
        saved_row0: &[(usize, Vec<u8>, Vec<u8>)],
    ) {
        Self::restore_adopted_row0(&g, saved_row0);
        let Some(caches) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<crate::qwen35::Qwen35LayerCache>>())
        else {
            return;
        };
        let fmt = crate::qwen35::kv_arena_format_qwen(&self.device);
        let head_ext = crate::qwen35::kv_arena_head_extent(fmt, self.cfg.head_dim);
        let k_arenas = std::mem::take(&mut g.buffers.k_arena);
        let v_arenas = std::mem::take(&mut g.buffers.v_arena);
        for (l, (mut k_a, mut v_a)) in k_arenas.into_iter().zip(v_arenas.into_iter()).enumerate() {
            if !adopted_mask.get(l).copied().unwrap_or(false) {
                continue;
            }
            if let Some(c) = caches.get_mut(l) {
                let rows = k_a.shape().dims().first().copied().unwrap_or(0);
                let eager_shape =
                    grim_tensor::Shape::new(vec![rows, self.cfg.num_kv_heads, head_ext]);
                k_a.set_shape(eager_shape.clone());
                v_a.set_shape(eager_shape);
                c.k_device = Some(Box::new(k_a));
                c.v_device = Some(Box::new(v_a));
            }
        }
    }

    /// Publish row `row` (`0 <= row < batch`) of `g.buffers.head_input` (post-output_norm hidden
    /// state) into `_session.set_last_hidden_state(...)` so `predict_multi_after_forward` drafts
    /// from the exact accepted position without a redundant trunk replay.
    pub fn publish_graph_hidden_row(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn grim_core::session::SessionT,
        row: usize,
    ) -> Result<()> {
        let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>()) else {
            return Ok(());
        };
        self.publish_graph_hidden_row_direct(g, session, row)
    }
    /// Same as publish_graph_hidden_row but takes the graph directly (M=1 path).
    pub fn publish_graph_hidden_row_direct(
        &self,
        g: &mut DecodeGraph,
        _session: &mut dyn grim_core::session::SessionT,
        row: usize,
    ) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        let need_bytes = (row + 1) * hidden * std::mem::size_of::<f32>();
        let h_src = if mtp_pre_norm_h_enabled() && !self.blocks.is_empty()
        {
            &g.buffers.layer_input[self.blocks.len() - 1]
        } else {
            &g.buffers.head_input
        };
        if h_src.bytes() < need_bytes {
            return Ok(());
        }
        let h_ord = h_src.device_ordinal();
        let _h_guard = grim_backend_rocm::device::util::DeviceGuard::set(h_ord as i32);
        let h_dev = grim_backend_rocm::RocmDevice::shared(h_ord);
        if let Ok(h_row) = <grim_backend_rocm::RocmDevice as grim_tensor::CoreTensorOps>::zeros(
            h_dev.as_ref(),
            &grim_tensor::Shape::new(vec![1, hidden]),
            grim_tensor::dtype::DType::F32,
        ) {
            if h_dev
                .copy_slice_range(
                    h_row.as_ref(),
                    0,
                    h_src,
                    row * hidden,
                    hidden,
                )
                .is_ok()
            {
                _session.set_last_hidden_state(grim_tensor::Tensor::new(
                    std::sync::Arc::from(h_row),
                    grim_tensor::Shape::new(vec![1, hidden]),
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    grim_tensor::Device::Rocm(h_ord),
                ));
            }
        }
        Ok(())
    }

    /// Pre-allocate and pre-capture the `M=2` DecodeGraph during load-time prewarm
    /// (outside the timed decode window). State is seeded lazily on the first replay.
    pub fn prewarm_m2_graph(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        if graph_slot.is_some()
            || !decode_graph_m2_enabled()
        {
            return Ok(());
        }
        let batch = (1 + self.mtp_depth()).max(2);
        let wide_max = if matches!(
            std::env::var("GRIM_WIDE_SUFFIX_VERIFY").as_deref(),
            Ok("1" | "true" | "on" | "TRUE" | "ON")
        ) {
            std::env::var("GRIM_TEST_FORCE_SUFFIX_WIDTH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&w| matches!(w, 16 | 32 | 64))
                .unwrap_or(16)
                + 1
        } else {
            0
        };
        let max_batch = batch.max(wide_max).max(2);
        let kv_cap = std::env::var("GRIM_KV_CACHE_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 64)
            .unwrap_or(4096);
        let mut g = self.get_or_create_decode_graph(kv_cap, max_batch)?;
        g.buffers.set_active_batch(batch);
        // Allocate recurrent checkpoint BEFORE M=2 capture so post-row-0 D2D copies are baked into the graph.
        if g.buffers.recurrent_ckpt.is_none() {
            g.buffers.recurrent_ckpt = Some(g.buffers.alloc_recurrent_checkpoint()?);
        }
        let dev = dev_for_qwen35(self)?;
        let dummy = vec![1u32; batch];
        // Warmup only: the capture below is checked, so a failure here is
        // logged once (per kind) instead of aborting a graph that can still be
        // captured - the replay rewrites tokens and seeds state on first use.
        if let Err(e) = crate::lfm2_graph::write_batch_embeddings(&dev, &g.buffers.token_ids_dev, &dummy) {
            warmup_failed_once("write_batch_embeddings", &e);
        }
        if let Err(e) = self.forward_capture(&mut g, dummy[0]) {
            warmup_failed_once("forward_capture", &e);
        }
        if g.begin_capture().is_ok() {
            let ok = self.forward_capture(&mut g, dummy[0]).is_ok();
            let end_ok = g.end_capture().is_ok();
            if ok && end_ok {
                g.buffers.current_pos = 0;
                *graph_slot = Some(Box::new(g));
            } else {
                let _ = g.abort_capture();
            }
        }
        Ok(())
    }

    /// Start-of-session reset for per-request state that lives OUTSIDE the
    /// session: the M=2 graph's KV/recurrent cursor and the nextn draft cache.
    /// Both are fields of the shared model wrapper, so a second request would
    /// otherwise inherit the first one's KV rows and position log (measured:
    /// the same prompt is clean alone and flips on its first verify window
    /// after another run in the same process). The graph reseeds itself from
    /// the eager session KV on the first window after this (`current_pos == 0
    /// && pos > 0`), so nothing is re-captured.
    pub fn reset_session_state(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        if let Some(g) = graph_slot
            .as_mut()
            .and_then(|a| a.downcast_mut::<DecodeGraph>())
        {
            g.buffers.current_pos = 0;
        }
        if let Some(nextn) = self.nextn.as_ref() {
            let mut c = nextn.cache.lock().unwrap_or_else(|e| e.into_inner());
            c.0 = None;
            c.1.clear();
        }
        Ok(())
    }

    /// Run one M-token (`1 <= M <= max_batch`) DecodeGraph step over a shared `DecodeGraphBuffers`
    /// pool (capture on first call for each batch size `M`, replay on subsequent calls).
    /// Returns `Ok(None)` if `GRIM_DECODE_GRAPH_M2=0` or if capture is unavailable.
    /// Replay body shared by the sync and nosync (chained) paths.
    pub fn forward_replay_q(
        &self,
        graph: &mut DecodeGraph,
        token_id: u32,
        sync_after: bool,
    ) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_qwen35(self)?;
        if sync_after {
            crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;
        }

        let pos = graph.buffers.current_pos;
        // WI-2: step0 / M=1 kv_len = base+1 (device step-state, written here OUTSIDE
        // capture so the captured launch reads a live value). Used by the steps==1
        // attention (M=1 decode and row0 of the 2-launch verify).
        {
            let kv0 = (pos + 1) as u32;
            for buf in graph.buffers.attn_kvlen_step0.iter() {
                let r = as_rocm(buf).unwrap();
                dev.write_f32_into_async(r, &[f32::from_bits(kv0)])
                    .map_err(|e| grim_core::error::Error::Backend(format!("attn kvlen step0 write: {e}")))?;
            }
        }
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .buffers
            .write_layer_totals(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write layer totals: {e}")))?;
        if std::env::var("GRIM_GRAPH_TRACE").is_ok() {
            eprintln!("[graph-trace] executing graph.replay() pos={pos}");
        }
        // The input writes above go out on each device's default stream, but
        // segment graphs launch on pooled streams: no implicit ordering.
        // Sync path: fence every device. Nosync (chained) path: fencing dev1
        // would block the host on the async draft sharing its default
        // stream, so instead event-order the writes with each segment's
        // launch stream BEFORE graph.replay(). Events are context-bound:
        // create under the owning device's guard.
        if !sync_after && std::env::var_os("GRIM_CHAIN_FULLFENCE").is_some() {
            // Bisect: full fence before nosync replay — identifies stale
            // staged inputs as the divergence cause (kills overlap on dev1).
            for ord in dedup_ords(&graph.buffers.layer_devices, Some(dev.ordinal())) {
                grim_backend_rocm::RocmDevice::shared(ord).synchronize();
            }
        } else if !sync_after {
            thread_local! {
                static QWEN_NOSYNC_EV: std::cell::RefCell<[*mut std::ffi::c_void; 8]> =
                    const { std::cell::RefCell::new([std::ptr::null_mut(); 8]) };
            }
            unsafe {
                QWEN_NOSYNC_EV.with(|cell| {
                    let mut evs = cell.borrow_mut();
                    for ord in dedup_ords(&graph.buffers.layer_devices, None) {
                        let slot = ord.min(evs.len() - 1);
                        if evs[slot].is_null() {
                            let _g = grim_backend_rocm::DeviceGuard::set(ord as i32);
                            let _ = grim_backend_rocm::hipEventCreate(&mut evs[slot]);
                        }
                        if !evs[slot].is_null() {
                            let d = grim_backend_rocm::RocmDevice::shared(ord);
                            let _ = grim_backend_rocm::hipEventRecord(evs[slot], d.active_stream());
                        }
                    }
                    for seg in &graph.segments {
                        let slot = seg.device.min(evs.len() - 1);
                        if !evs[slot].is_null() {
                            let _ = grim_backend_rocm::hipStreamWaitEvent(seg.stream, evs[slot], 0);
                        }
                    }
                });
            }
        } else {
            for ord in dedup_ords(&graph.buffers.layer_devices, Some(dev.ordinal())) {
                grim_backend_rocm::RocmDevice::shared(ord).synchronize();
            }
        }
        let wall_start = std::time::Instant::now();
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        if std::env::var("GRIM_GRAPH_TRACE").is_ok() {
            eprintln!("[graph-trace] graph.replay() returned ok; syncing devices");
        }
        if !sync_after {
            // Chained path: no trailing barrier; the first output
            // consumption (verify argmax D2H) is stream-ordered after seg1.
        } else         if graph.segments.len() <= 1 && !graph.stream.is_null() {
            let active = dev.active_stream();
            if active != graph.stream {
                unsafe {
                    thread_local! {
                        static QWEN_REPLAY_EV: std::cell::Cell<*mut std::ffi::c_void> = const { std::cell::Cell::new(std::ptr::null_mut()) };
                    }
                    let ev = QWEN_REPLAY_EV.with(|c| {
                        let mut p = c.get();
                        if p.is_null() {
                            let _ = grim_backend_rocm::hipEventCreate(&mut p);
                            c.set(p);
                        }
                        p
                    });
                    if !ev.is_null() {
                        let _ = grim_backend_rocm::hipEventRecord(ev, graph.stream);
                        let _ = grim_backend_rocm::hipStreamWaitEvent(active, ev, 0);
                    } else {
                        let _ = grim_backend_rocm::hipStreamSynchronize(graph.stream);
                    }
                }
            }
        } else {
            for ord in dedup_ords(&graph.buffers.layer_devices, Some(dev.ordinal())) {
                grim_backend_rocm::RocmDevice::shared(ord).synchronize();
            }
        }
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        if std::env::var("GRIM_GRAPH_TRACE").is_ok() {
            eprintln!("[graph-trace] devices synchronized");
        }
        if matches!(
            std::env::var("GRIM_SEGMENT_TIMING").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            if let Some(seg_ms) = graph.read_segment_timings() {
                let sum_seg: f64 = seg_ms.iter().map(|&ms| ms as f64).sum();
                let handoff_est = (wall_ms - sum_seg).max(0.0);
                let seg_strs: Vec<String> = seg_ms
                    .iter()
                    .enumerate()
                    .map(|(i, ms)| format!("seg_ms[{i}]={ms:.3}"))
                    .collect();
                // Layer-kind and bytes statistics per segment
                let mut seg_info = Vec::new();
                for (s_idx, s) in graph.segments.iter().enumerate() {
                    let mut attn_count = 0usize;
                    let mut recur_count = 0usize;
                    let mut placed_bytes = 0u64;
                    for l in s.layers.clone() {
                        if (l + 1) % self.cfg.full_attention_interval.max(1) == 0 {
                            attn_count += 1;
                        } else {
                            recur_count += 1;
                        }
                        if let Some(b) = graph.buffers.layer_input.get(l) {
                            placed_bytes += b.bytes() as u64;
                        }
                    }
                    seg_info.push(format!("seg{s_idx}(dev{},layers={:?},attn={attn_count},recur={recur_count},bytes={placed_bytes})", s.device, s.layers));
                }
                eprintln!(
                    "[segment-timing] {} wall_ms={wall_ms:.3} handoff_est={handoff_est:.3} | {}",
                    seg_strs.join(" "),
                    seg_info.join(" ")
                );
            }
        }
        Ok(())
    }

    pub fn run_m2_graph_step(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn grim_core::session::SessionT,
        tokens: &[u32],
        pos: u32,
    ) -> Result<Option<grim_tensor::Tensor>> {
        self.run_m2_graph_step_ex(graph_slot, session, tokens, pos, None)
    }

    /// Chained variant (GRIM_MTP_DRAFT_CHAIN=1): slot 1 is supplied by the
    /// chained draft via event-ordered pinned staging; replay runs without
    /// the pre-fence and trailing sync. All other logic (capture, batch
    /// switch, eager seeding, logits clone, hidden publish) is IDENTICAL to
    /// [`Self::run_m2_graph_step`].
    pub fn run_m2_graph_step_chained(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn grim_core::session::SessionT,
        nextn: &crate::qwen35::Qwen35Nextn,
        base_token: u32,
        pos: u32,
    ) -> Result<Option<grim_tensor::Tensor>> {
        // Batch MUST stay 2: the graph is captured at batch 2 and the verify
        // needs both logits rows (base + draft). Slot 1's id is written from
        // pinned staging; tokens[1] here is a placeholder.
        self.run_m2_graph_step_ex(
            graph_slot,
            session,
            &[base_token, 0u32],
            pos,
            Some(nextn),
        )
    }

    fn run_m2_graph_step_ex(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn grim_core::session::SessionT,
        tokens: &[u32],
        pos: u32,
        chained: Option<&crate::qwen35::Qwen35Nextn>,
    ) -> Result<Option<grim_tensor::Tensor>> {
        let batch = tokens.len();
        if batch < 1
            || !decode_graph_enabled()
            || !decode_graph_m2_enabled()
        {
            return Ok(None);
        }
        if graph_slot.is_none() {
            let wide_max = if matches!(
                std::env::var("GRIM_WIDE_SUFFIX_VERIFY").as_deref(),
                Ok("1" | "true" | "on" | "TRUE" | "ON")
            ) {
                std::env::var("GRIM_TEST_FORCE_SUFFIX_WIDTH")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&w| matches!(w, 16 | 32 | 64))
                    .unwrap_or(16)
                    + 1
            } else {
                0
            };
            let max_batch = batch.max(self.mtp_depth() + 1).max(wide_max).max(2);
            let kv_cap = std::env::var("GRIM_KV_CACHE_LEN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 64)
                .unwrap_or(4096);
            let (adopted_kv, adopted_bytes) = self.take_eager_kv_for_graph(_session, kv_cap);
            let adopted_mask: Vec<bool> = adopted_kv.iter().map(|o| o.is_some()).collect();
            let any_adopted = adopted_bytes > 0;
            if any_adopted {
                QWEN35_PENDING_ADOPTED_KV.with(|cell| *cell.borrow_mut() = Some(adopted_kv));
                for d in &self.cfg.devices {
                    if let grim_tensor::Device::Rocm(ord) = *d {
                        grim_backend_rocm::RocmDevice::shared(ord)
                            .allocator_handle()
                            .empty_cache();
                    }
                }
            }
            let g_res = self.get_or_create_decode_graph(kv_cap, max_batch);
            if g_res.is_err() && any_adopted {
                self.return_pending_adopted_kv_impl(_session);
            }
            QWEN35_PENDING_ADOPTED_KV.with(|cell| *cell.borrow_mut() = None);
            let mut g = g_res?;
            let k_row_bytes = self.cfg.num_kv_heads
                * (self.cfg.head_dim / 32)
                * if g.buffers.kv_arena_bits == Some(grim_backend_rocm::KV_ARENA_BITS_K6V4) {
                    28
                } else {
                    36
                };
            let v_row_bytes = if matches!(
                g.buffers.kv_arena_bits,
                Some(grim_backend_rocm::KV_ARENA_BITS_K8V4)
                    | Some(grim_backend_rocm::KV_ARENA_BITS_K6V4)
            ) {
                self.cfg.num_kv_heads * (self.cfg.head_dim / 32) * 20
            } else {
                k_row_bytes
            };
            let saved_row0 = if any_adopted {
                // The warmup forward runs at the BUFFER allocation batch
                // (`forward_graph` reads `buffers.batch`, and `set_active_batch`
                // only rewrites shapes), so it can write up to `buffers.batch`
                // rows even when this call carries fewer tokens. Saving only
                // `batch` rows left row 1 of the adopted arena holding warmup KV
                // (measured: window base 7, slot 1 differed from the M=1
                // reference while slot 0 was restored). Save the whole
                // allocation batch.
                let rows = g.buffers.batch.max(batch);
                Self::snapshot_adopted_row0(&g, &adopted_mask, k_row_bytes, v_row_bytes, rows)
            } else {
                Vec::new()
            };
            g.buffers.set_active_batch(batch);
            if g.buffers.recurrent_ckpt.is_none() {
                g.buffers.recurrent_ckpt = Some(g.buffers.alloc_recurrent_checkpoint()?);
            }
            let dev = dev_for_qwen35(self)?;
            // Warmup only: the capture below is checked; log once and keep the
            // step's existing recovery (adopted-KV return, state restore) intact.
            if let Err(e) = crate::lfm2_graph::write_batch_embeddings(&dev, &g.buffers.token_ids_dev, tokens) {
                warmup_failed_once("write_batch_embeddings", &e);
            }
            if let (true, Ok(dir)) = (
                std::env::var_os("GRIM_M2_ARENA_DUMP").is_some(),
                std::env::var("GRIM_M2_LAYER_DUMP"),
            ) {
                Self::dump_l3_arena(&dir, "prewarm", &g.buffers);
            }
            if let Err(e) = self.forward_capture(&mut g, tokens[0]) {
                warmup_failed_once("forward_capture", &e);
            }
            if let (true, Ok(dir)) = (
                std::env::var_os("GRIM_M2_ARENA_DUMP").is_some(),
                std::env::var("GRIM_M2_LAYER_DUMP"),
            ) {
                Self::dump_l3_arena(&dir, "afterwarm", &g.buffers);
            }
            if g.begin_capture().is_ok() {
                let cap_res = self.forward_capture(&mut g, tokens[0]);
                if let Err(e) = &cap_res {
                    if std::env::var_os("GRIM_M2_DECLINE").is_some() {
                        eprintln!("[m2-decline] capture failed: {e}");
                    }
                }
                let ok = cap_res.is_ok();
                let end_ok = g.end_capture().is_ok();
                if ok && end_ok {
                    if any_adopted {
                        Self::restore_adopted_row0(&g, &saved_row0);
                        if let (true, Ok(dir)) = (
                            std::env::var_os("GRIM_M2_ARENA_DUMP").is_some(),
                            std::env::var("GRIM_M2_LAYER_DUMP"),
                        ) {
                            Self::dump_l3_arena(&dir, "postrestore", &g.buffers);
                        }
                        g.buffers.current_pos = pos;
                        if std::env::var("GRIM_SPARSE_DECODE_PCT")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(0)
                            > 0
                        {
                            for (l, &is_adopted) in adopted_mask.iter().enumerate() {
                                if !is_adopted {
                                    continue;
                                }
                                let ord = g.buffers.k_arena[l].device_ordinal();
                                let layer_dev = grim_backend_rocm::RocmDevice::shared(ord);
                                let _ = grim_backend_rocm::build_k8v4_quest_minmax(
                                    &layer_dev,
                                    &g.buffers.k_arena[l],
                                    self.cfg.num_kv_heads as u32,
                                    pos,
                                    g.buffers.max_ctx as u32,
                                );
                            }
                        }
                        eprintln!(
                            "[decode-graph] zero-copy adopted {:.1} MiB of eager Q8_1 KV arenas (1.0x peak)",
                            adopted_bytes as f64 / (1024.0 * 1024.0)
                        );
                    } else {
                        // Seed KV from eager session when not zero-copy adopted.
                        let srcs = self.eager_kv_seed_sources(_session, pos)?;
                        if srcs.iter().any(|s| s.is_some()) {
                            g.buffers.seed_kv_arena_from_eager(&dev, &srcs)?;
                        }
                    }
                    let conv_dev = self.eager_conv_device_seed_sources(_session)?;
                    if conv_dev.iter().any(|s| s.is_some()) {
                        g.buffers.seed_conv_rings_from_device(&dev, &conv_dev)?;
                    }
                    let kda_seeds = self.eager_kda_seed_sources(_session)?;
                    if !kda_seeds.is_empty() {
                        g.buffers.seed_kda_state_from_eager(&dev, &kda_seeds)?;
                    }
                    // Step 0A: release any remaining duplicate eager KV arenas.
                    let freed_bytes = self.release_eager_kv_arenas(_session);
                    if freed_bytes > 0 {
                        eprintln!(
                            "[decode-graph] released {:.1} MiB of duplicate eager KV arenas after graph seed",
                            freed_bytes as f64 / (1024.0 * 1024.0)
                        );
                    }
                    if let (true, Ok(dir)) = (
                        std::env::var_os("GRIM_M2_ARENA_DUMP").is_some(),
                        std::env::var("GRIM_M2_LAYER_DUMP"),
                    ) {
                        Self::dump_l3_arena(&dir, "prereplay", &g.buffers);
                    }
                    *graph_slot = Some(Box::new(g));
                } else {
                    let _ = g.abort_capture();
                    if any_adopted {
                        self.return_adopted_kv_to_session_impl(g, _session, &adopted_mask, &saved_row0);
                    }
                    return Ok(None);
                }
            } else {
                if any_adopted {
                    self.return_adopted_kv_to_session_impl(g, _session, &adopted_mask, &saved_row0);
                }
                return Ok(None);
            }
        }
        let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<DecodeGraph>()) else {
            return Ok(None);
        };
        if batch > g.buffers.max_batch {
            return Ok(None);
        }
        // Switch active batch exec over the shared `g.buffers` pool if `batch != g.buffers.batch`.
        if g.buffers.batch != batch {
            let prev_batch = g.buffers.batch;
            g.save_segments_for_batch(prev_batch);
            if !g.load_segments_for_batch(batch) {
                // Capture new batch size `batch` over shared `g.buffers`.
                // Snapshot live recurrent state BEFORE warmup/capture so warmup does not mutate state!
                if g.buffers.recurrent_ckpt.is_none() {
                    g.buffers.recurrent_ckpt = Some(g.buffers.alloc_recurrent_checkpoint()?);
                }
                if let Some(ref ckpt) = g.buffers.recurrent_ckpt {
                    g.buffers.snapshot_recurrent_state(ckpt, std::ptr::null_mut())?;
                }
                let ords = g.buffers.layer_devices.clone();
                g.set_layer_devices(&ords);
                g.buffers.set_active_batch(batch);
                let dev = dev_for_qwen35(self)?;
                // Warmup only for the new batch size: the capture below is
                // checked and the recurrent state is restored after it, so a
                // failure here is logged once rather than aborting the switch.
                if let Err(e) = crate::lfm2_graph::write_batch_embeddings(&dev, &g.buffers.token_ids_dev, tokens) {
                    warmup_failed_once("write_batch_embeddings", &e);
                }
                if let Err(e) = self.forward_capture(g, tokens[0]) {
                    warmup_failed_once("forward_capture", &e);
                }
                if g.begin_capture().is_ok() {
                    let ok = self.forward_capture(g, tokens[0]).is_ok();
                    let end_ok = g.end_capture().is_ok();
                    if let Some(ref ckpt) = g.buffers.recurrent_ckpt {
                        g.buffers.restore_recurrent_state(ckpt, std::ptr::null_mut())?;
                    }
                    if !(ok && end_ok) {
                        let _ = g.abort_capture();
                        let _ = g.load_segments_for_batch(prev_batch);
                        return Ok(None);
                    }
                } else {
                    if let Some(ref ckpt) = g.buffers.recurrent_ckpt {
                        g.buffers.restore_recurrent_state(ckpt, std::ptr::null_mut())?;
                    }
                    let _ = g.load_segments_for_batch(prev_batch);
                    return Ok(None);
                }
            }
        }
        // On first replay of a pre-captured graph (`current_pos == 0 && pos > 0`), seed KV/conv/KDA
        // state from the eager session once.
        let dev_primary = dev_for_qwen35(self)?;
        if g.buffers.recurrent_ckpt.is_none() {
            g.buffers.recurrent_ckpt = Some(g.buffers.alloc_recurrent_checkpoint()?);
        }
        if g.buffers.current_pos == 0 && pos > 0 {
            let srcs = self.eager_kv_seed_sources(_session, pos)?;
            g.buffers.seed_kv_arena_from_eager(&dev_primary, &srcs)?;
            let conv_dev = self.eager_conv_device_seed_sources(_session)?;
            if conv_dev.iter().any(|s| s.is_some()) {
                g.buffers.seed_conv_rings_from_device(&dev_primary, &conv_dev)?;
            }
            let kda_seeds = self.eager_kda_seed_sources(_session)?;
            if !kda_seeds.is_empty() {
                g.buffers.seed_kda_state_from_eager(&dev_primary, &kda_seeds)?;
            }
        }
        // For M=2, the graph itself checkpoints post-row-0 state between t=0 and t=1;
        // only snapshot pre-row-0 state externally when M != 2.
        if batch != 2 {
            if let Some(ref ckpt) = g.buffers.recurrent_ckpt {
                g.buffers.snapshot_recurrent_state(ckpt, std::ptr::null_mut())?;
            }
        }
        match chained {
            Some(nextn) => {
                // Slot 1 from the chained draft: wait its event on THIS
                // device's stream, then H2D 4 bytes into slot 1's id field.
                // Slot 0 (host-known base token) written right after — both
                // on this device's default stream.
                let g_guard = nextn.graph.lock().unwrap_or_else(|e| e.into_inner());
                let Some(ng) = g_guard.as_ref().and_then(|b| b.downcast_ref::<NextnDecodeGraph>()) else {
                    return Ok(None);
                };
                let (pinned, ev) = (ng.pinned_tok.0, ng.ev_tok.0);
                drop(g_guard);
                let stream0 = dev_primary.active_stream();
                unsafe {
                    grim_backend_rocm::hipStreamWaitEvent(stream0, ev, 0);
                    let Some(dst) = g.buffers.token_ids_dev.device_ptr() else {
                        return Ok(None);
                    };
                    // token_ids_dev is [batch]: ONE u32 per slot, contiguous
                    // (see write_embeddings_to_buffer_batch). Slot stride is
                    // 4 bytes — not hidden*4.
                    let slot1_off = std::mem::size_of::<f32>();
                    grim_backend_rocm::hipMemcpyAsync(
                        (dst + slot1_off as u64) as *mut std::ffi::c_void,
                        pinned as *const std::ffi::c_void,
                        4,
                        grim_backend_rocm::HipMemcpyKind::HostToDevice,
                        stream0,
                    );
                }
                crate::lfm2_graph::write_embedding_to_buffer(
                    &dev_primary,
                    &g.buffers.token_ids_dev,
                    tokens[0],
                )?;
                g.buffers.current_pos = pos;
                self.forward_replay_nosync(g, tokens[0])?;
            }
            None => {
                crate::lfm2_graph::write_batch_embeddings(
                    &dev_primary,
                    &g.buffers.token_ids_dev,
                    tokens,
                )?;
                g.buffers.current_pos = pos;
                self.forward_replay(g, tokens[0])?;
            }
        }
        // Per-layer residual dump for the row-exactness bisect: row 0 of each
        // layer's INPUT after the replay, matching the eager M=1 dump.
        if let Ok(dir) = std::env::var("GRIM_ROW_DUMP_DIR") {
            let want: u32 = std::env::var("GRIM_ROW_DUMP_POS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(u32::MAX);
            if want == u32::MAX || pos == want {
                let hidden = self.cfg.hidden_size;
                for li in 0..g.buffers.layer_input.len() {
                    if let Some(p) = g.buffers.layer_input[li].device_ptr_u64() {
                        let mut row = vec![0f32; hidden];
                        let res: grim_backend_rocm::HipErrorT = unsafe {
                            grim_backend_rocm::hipMemcpy(
                                row.as_mut_ptr() as *mut std::ffi::c_void,
                                p as *const std::ffi::c_void,
                                hidden * 4,
                                grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                            )
                        };
                        if res == grim_backend_rocm::hipSuccess {
                            let mut bytes = Vec::with_capacity(hidden * 4);
                            for x in &row {
                                bytes.extend_from_slice(&x.to_le_bytes());
                            }
                            let _ = std::fs::write(format!("{dir}/g{li:02}_p{pos:06}.bin"), &bytes);
                        }
                    }
                }
            }
        }
        let logits_dev = g.logits_device_storage();
        let ord = logits_dev.device_ordinal();
        let vocab = self.cfg.vocab_size;
        let need_bytes = batch * vocab * std::mem::size_of::<f32>();
        if logits_dev.bytes() < need_bytes {
            return Ok(None);
        }
        let _guard = grim_backend_rocm::device::util::DeviceGuard::set(ord as i32);
        let dev = grim_backend_rocm::RocmDevice::shared(ord);
        // Stage attribution: dump row 0 of the head INPUT (post output-norm,
        // pre head) so it can be compared with the eager M=1 row at the same
        // position. The head itself is row-invariant (bitwise gate), so a
        // difference here is the trunk, not the head.
        if let Ok(prefix) = std::env::var("GRIM_MTP_LOGITS_PREFIX") {
            let hd = self.cfg.hidden_size;
            if let Some(p) = g.buffers.head_input.device_ptr_u64() {
                let mut row = vec![0f32; hd];
                let res: grim_backend_rocm::HipErrorT = unsafe {
                    grim_backend_rocm::hipMemcpy(
                        row.as_mut_ptr() as *mut std::ffi::c_void,
                        p as *const std::ffi::c_void,
                        hd * 4,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    )
                };
                if res == grim_backend_rocm::hipSuccess {
                    let mut bytes = Vec::with_capacity(hd * 4);
                    for x in &row {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                    let _ = std::fs::write(format!("{prefix}.hin.p{pos:06}.bin"), &bytes);
                }
            }
        }
        // Publish last row of `head_input` (or pre-output_norm `layer_input[last]` when
        // `GRIM_MTP_PRE_NORM_H=1`) into `_session` so `predict_multi_after_forward` drafts from fresh Mk state.
        let hidden = self.cfg.hidden_size;
        let h_src = if mtp_pre_norm_h_enabled() && !self.blocks.is_empty()
        {
            &g.buffers.layer_input[self.blocks.len() - 1]
        } else {
            &g.buffers.head_input
        };
        if h_src.bytes() >= batch * hidden * std::mem::size_of::<f32>() {
            let h_ord = h_src.device_ordinal();
            let _h_guard = grim_backend_rocm::device::util::DeviceGuard::set(h_ord as i32);
            let h_dev = grim_backend_rocm::RocmDevice::shared(h_ord);
            if let Ok(h_last) = <grim_backend_rocm::RocmDevice as grim_tensor::CoreTensorOps>::zeros(
                h_dev.as_ref(),
                &grim_tensor::Shape::new(vec![1, hidden]),
                grim_tensor::dtype::DType::F32,
            ) {
                if h_dev
                    .copy_slice_range(
                        h_last.as_ref(),
                        0,
                        h_src,
                        (batch - 1) * hidden,
                        hidden,
                    )
                    .is_ok()
                {
                    _session.set_last_hidden_state(grim_tensor::Tensor::new(
                        std::sync::Arc::from(h_last),
                        grim_tensor::Shape::new(vec![1, hidden]),
                        grim_tensor::dtype::DType::F32,
                        grim_tensor::dtype::QuantProvenance::default(),
                        grim_tensor::Device::Rocm(h_ord),
                    ));
                }
            }
        }
        let cloned = <grim_backend_rocm::RocmDevice as grim_tensor::CoreTensorOps>::zeros(
            dev.as_ref(),
            &grim_tensor::Shape::new(vec![batch, vocab]),
            grim_tensor::dtype::DType::F32,
        )?;
        dev.copy_slice_into(cloned.as_ref(), logits_dev, 0, batch * vocab)?;
        // Per-layer input dump for the M=2 vs M=1 bisect: layer_input[l] holds
        // [batch, hidden] for BOTH rows after the batched replay (and the
        // logits copy above is ordered on this stream), so the files are
        // directly comparable against the batch-1 decode dump keyed by pos.
        if let Ok(dir) = std::env::var("GRIM_M2_LAYER_DUMP") {
            use grim_tensor::BackendStorage as _;
            let _ = std::fs::create_dir_all(&dir);
            let dump = |name: &str, buf: &grim_backend_rocm::RocmStorage| {
                let n: usize = buf.shape().elem_count();
                if n == 0 {
                    return;
                }
                if let Some(p) = buf.device_ptr() {
                    let mut host = vec![0f32; n];
                    unsafe {
                        let _ = grim_backend_rocm::hipMemcpy(
                            host.as_mut_ptr() as *mut std::ffi::c_void,
                            p as *const std::ffi::c_void,
                            n * 4,
                            grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                        );
                    }
                    let path = format!("{dir}/p{pos:06}_{name}.bin");
                    if let Ok(mut f) = std::fs::File::create(&path) {
                        use std::io::Write as _;
                        for x in &host {
                            let _ = f.write_all(&x.to_le_bytes());
                        }
                    }
                }
            };
            for (l, buf) in g.buffers.layer_input.iter().enumerate() {
                dump(&format!("layer{l:03}"), buf);
                if let Some(nb) = g.buffers.norm_buf.get(l) {
                    dump(&format!("normall{l:03}"), nb);
                }
                if let Some(a) = g.buffers.attn_out_buf.get(l) {
                    dump(&format!("attn_out{l:03}"), a);
                }
            }
            dump("head_input", &g.buffers.head_input);
            // Per-op layer-3 snapshots: valid per layer (the shared-scratch
            // dumps below are only the LAST layer's values). Same slot order
            // as M2_DUMP_SLOTS.
            {
                // Which layer's per-op snapshots to keep: layer 3 by default,
                // GRIM_M2_DUMP_LAYER selects another; GRIM_M2_DUMP_POS pins the
                // window position (the dump runs every window and overwrites).
                let dump_layer: usize = std::env::var("GRIM_M2_DUMP_LAYER")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(3);
                let want_pos: Option<u32> = std::env::var("GRIM_M2_DUMP_POS")
                    .ok()
                    .and_then(|v| v.parse().ok());
                if want_pos.map(|p| p == pos).unwrap_or(true) {
                    let stride = grim_backend_rocm::decode_graph_buffers::M2_DUMP_SLOTS;
                    for slot in 0..stride {
                        if let Some(buf) = g.buffers.m2_dump.get(dump_layer * stride + slot) {
                            dump(&format!("m2slot{slot:02}"), buf);
                        }
                    }
                }
            }
            // Layer-3 KV arena raw bytes (per-layer arenas, so valid): the
            // first slots hold prefill + the rows appended this step. Same
            // byte range in both arms, so a diff localizes append/quant
            // differences that the attention output only shows indirectly.
            if std::env::var_os("GRIM_M2_ARENA_DUMP").is_some() {
                for (tag, arena) in [("k", &g.buffers.k_arena[3]), ("v", &g.buffers.v_arena[3])]
                {
                    let _gd = grim_backend_rocm::device::util::DeviceGuard::set(
                        arena.device_ordinal() as i32,
                    );
                    if let Some(p) = arena.device_ptr() {
                        let n = 64 * 1024;
                        let mut host = vec![0u8; n];
                        unsafe {
                            let _ = grim_backend_rocm::hipMemcpy(
                                host.as_mut_ptr() as *mut std::ffi::c_void,
                                p as *const std::ffi::c_void,
                                n,
                                grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                            );
                        }
                        let _ = std::fs::write(
                            format!("{dir}/p{pos:06}_arena_{tag}3.bin"),
                            &host,
                        );
                    }
                }
            }
            for (l, name) in [(0usize, "000"), (3usize, "003")] {
                if let Some(q) = g.buffers.q_head_buf.get(l) {
                    dump(&format!("q_head{name}"), q);
                }
                if let Some(k) = g.buffers.k_buf.get(l) {
                    dump(&format!("k_buf{name}"), k);
                }
                if let Some(v) = g.buffers.v_buf.get(l) {
                    dump(&format!("v_buf{name}"), v);
                }
            }
            if let Some(nb) = g.buffers.norm_buf.get(3) {
                dump("norm003", nb);
            }
            if std::env::var_os("GRIM_M2_KVLEN").is_some() {
                let read = |name: &str, b: &grim_backend_rocm::RocmStorage| {
                    let mut v = 0u32;
                    if let Some(p) = b.device_ptr() {
                        unsafe {
                            let _ = grim_backend_rocm::hipMemcpy(
                                &mut v as *mut u32 as *mut std::ffi::c_void,
                                p as *const std::ffi::c_void,
                                4,
                                grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                            );
                        }
                    }
                    eprintln!("[kvlen-m2] pos={pos} {name}={v}");
                };
                for l in [0usize, 3] {
                    if let Some(t) = g.buffers.attn_kvlen_step0.get(l) {
                        read(&format!("attn_kvlen_step0[{l}]"), t);
                    }
                    if let Some(t) = g.buffers.layer_totals.get(l) {
                        read(&format!("layer_totals[{l}]"), t);
                    }
                }
            }
        }
        Ok(Some(grim_tensor::Tensor::new(
            std::sync::Arc::from(cloned),
            grim_tensor::Shape::new(vec![batch, vocab]),
            grim_tensor::dtype::DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            grim_tensor::Device::Rocm(ord),
        )))
    }
}

impl DecodeGraphModel for Qwen35 {
    fn layer_devices_split(&self) -> Option<(usize, usize)> {
        let mut d0 = 0;
        let mut d1 = 0;
        for b in &self.blocks {
            match b.device {
                Device::Rocm(0) => d0 += 1,
                Device::Rocm(1) => d1 += 1,
                _ => {}
            }
        }
        if d0 + d1 > 0 { Some((d0, d1)) } else { None }
    }

    /// Convert every K-quant linear's weight to u4 lanes NOW, so the first
    /// decode step does not pay it (measured 3.5 s for the 9B: 201 tensors,
    /// packed-weight D2H for the cache key + on-disk lane read + H2D upload).
    /// Best effort by design: a tensor that does not fit the VRAM budget is
    /// skipped and keeps its own route, exactly as the lazy path would decide.
    fn prewarm_lane_weights(&self) -> Result<()> {
        use grim_backend_rocm::RocmStorage;
        use grim_nn::modules::Linear;
        use grim_tensor::Storage;
        if !matches!(
            std::env::var("GRIM_DECODE_W4A4").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            return Ok(());
        }
        let _dev = dev_for_qwen35(self)?;
        let mut linears: Vec<&Linear> = Vec::new();
        for b in &self.blocks {
            for l in [
                b.wq.as_ref(),
                b.wk.as_ref(),
                b.wv.as_ref(),
                b.wo.as_ref(),
                b.attn_qkv.as_ref(),
                b.attn_gate.as_ref(),
                b.ssm_out.as_ref(),
                b.ssm_alpha.as_ref(),
                b.ssm_beta.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                linears.push(l);
            }
            linears.push(&b.ffn_gate);
            linears.push(&b.ffn_up);
            linears.push(&b.ffn_down);
        }
        linears.push(&self.output);
        let mut done = 0usize;
        let mut skipped = 0usize;
        for l in linears {
            let w = l.weight();
            let dims = w.shape().dims().to_vec();
            let Some(&k) = dims.last() else { continue };
            if k == 0 {
                continue;
            }
            let scheme = match &w.dtype().storage {
                Storage::KQuant(s) => *s,
                _ => continue,
            };
            if !matches!(
                scheme,
                grim_tensor::KQuantScheme::Q4K | grim_tensor::KQuantScheme::GsqRco3p5
            ) {
                continue;
            }
            let Some(wr) = w.storage().as_any().downcast_ref::<RocmStorage>() else {
                continue;
            };
            // Lane buffers are per-weight device memory: allocate each on the
            // card that owns the packed weight. Prewarming everything on the
            // model's nominal device concentrated ~6 GB of lane copies on GPU 0
            // (measured 15.9 GB vs 8.5 GB) and made the lane buffer read a
            // foreign-card weight.
            let owner = Dev::shared(wr.device_ordinal());
            let n = w.shape().elem_count() / k;
            match owner.u4_lane_weights_budgeted(wr, n, k, scheme, true) {
                Ok(Some(_)) => done += 1,
                Ok(None) => skipped += 1,
                Err(_) => skipped += 1,
            }
        }
        if let Some(ref nextn) = self.nextn {
            for l in [
                nextn.block.wq.as_ref(),
                nextn.block.wk.as_ref(),
                nextn.block.wv.as_ref(),
                nextn.block.wo.as_ref(),
                Some(&nextn.block.ffn_gate),
                Some(&nextn.block.ffn_up),
                Some(&nextn.block.ffn_down),
                Some(&nextn.eh_proj),
            ]
            .into_iter()
            .flatten()
            {
                let w = l.weight();
                let dims = w.shape().dims().to_vec();
                let Some(&k) = dims.last() else { continue };
                if k == 0 {
                    continue;
                }
                let scheme = match &w.dtype().storage {
                    Storage::KQuant(s) => *s,
                    _ => continue,
                };
                if !matches!(
                    scheme,
                    grim_tensor::KQuantScheme::Q4K
                        | grim_tensor::KQuantScheme::Q5K
                        | grim_tensor::KQuantScheme::Q6K
                        | grim_tensor::KQuantScheme::Q3K
                        | grim_tensor::KQuantScheme::IQ3S
                        | grim_tensor::KQuantScheme::Q2K
                        | grim_tensor::KQuantScheme::IQ4NL
                        | grim_tensor::KQuantScheme::GsqRco3p5
                ) {
                    continue;
                }
                let Some(wr) = w.storage().as_any().downcast_ref::<RocmStorage>() else {
                    continue;
                };
                let owner = Dev::shared(wr.device_ordinal());
                let n = w.shape().elem_count() / k;
                match owner.u4_lane_weights_budgeted(wr, n, k, scheme, true) {
                    Ok(Some(_)) => done += 1,
                    Ok(None) => skipped += 1,
                    Err(_) => skipped += 1,
                }
            }
        }
        eprintln!("[prewarm] u4 lane weights: {done} ready, {skipped} skipped");
        for ord in [0, 1] {
            let (free, total) = grim_backend_rocm::vram_info(ord);
            eprintln!(
                "[vram] post-prewarm dev{ord}: free {:.2} GiB / total {:.2} GiB (used {:.2} GiB)",
                free as f64 / 1024.0 / 1024.0 / 1024.0,
                total as f64 / 1024.0 / 1024.0 / 1024.0,
                (total.saturating_sub(free)) as f64 / 1024.0 / 1024.0 / 1024.0
            );
        }
        Ok(())
    }

    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        // Refuse capture for any arena whose DEVICE-TOTAL kernel pair does not
        // exist. Asked of the resolved FORMAT, not of an env spelling list.
        //
        // Task 2.3 ON-FAILURE (2026-11-03): the int8 kernel PAIR is gated
        // green at the tiny-cfg geometry, but the seeded int8 REPLAY serves
        // garbage/early-EOS at real 27B geometry (GRIM_CONTEXT>=4096,
        // hd=256/nkv=4: greedy output flips to "<|im_end|>" while the same
        // int8 EAGER path answers correctly). Until that is root-caused,
        // refuse int8 capture so an explicit int8 opt-in gets the CORRECT
        // eager path (loud notice) instead of a silently corrupt replay.
        // `launch_kv_append_i8` + `launch_qkv_attention_dev_batch_i8` remain
        // gated by graph_i8_append_and_attend_match_eager_f32 for the day the
        // geometry defect lands.
        if crate::qwen35::kv_arena_format_qwen(&self.device)
            == grim_backend_rocm::KvArenaFormat::Int8
            && std::env::var_os("GRIM_ALLOW_INT8_GRAPH").as_deref() != Some(std::ffi::OsStr::new("1"))
        {
            return Err(grim_core::error::Error::Backend(
                "decode graph: int8 KV replay is disabled (serves garbage at 27B geometry;                  eager int8 is correct) — falling back to eager"
                    .into(),
            ));
        }
        // Phase 3: Looped Qwen35 (`T >= 2`) unrolls `slot_to_physical` (`80` @ T=2, `96` @ T=3)
        // directly into `DecodeGraphBuffers` and `capture_forward` with isolated virtual slots.
        let slot_to_physical: Vec<usize> = self
            .loop_adapter
            .as_ref()
            .map(|a| a.cfg.slot_to_physical(self.blocks.len()))
            .unwrap_or_else(|| (0..self.blocks.len()).collect());
        let total_slots = slot_to_physical.len();
        refuse_uncapturable_kv_arena(&self.device)?;
        // A per-layer KV budget table (`GRIM_KV_ARENA_ROWS=4096,2048,...`) cannot
        // be honored by the graph, which captures ONE ring for every layer:
        // replay would clamp every layer to a single cap. Refuse so the caller
        // uses the eager path, which applies the table per layer.
        if let Some(b) = crate::qwen35::KvLayerBudgets::from_env() {
            if !b.is_uniform() {
                return Err(grim_core::error::Error::Backend(
                    "decode graph: per-layer GRIM_KV_ARENA_ROWS is not graph-safe (eager fallback)"
                        .into(),
                ));
            }
        }
        // D1: the CurDKV refusal is GONE. The host pass at the eviction
        // boundary resets `current_pos` to the retained count; the graph
        // reproduces that with a captured per-layer clamp node
        // (`grim_kv_clamp_total`) launched right after each layer's total bump,
        // so the ring's absolute row sequence matches eager exactly. The host
        // pass's leverage selection is a no-op at these budgets (n_tokens ==
        // live == cap == budget -> "keep everything"), so there is no survivor
        // gather to reproduce; the ring's clamped prefix IS the live set.
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        // SINGLE-DEVICE ONLY. A HIP graph is recorded on ONE device's stream,
        // and ROCm cannot capture a kernel launched on a DIFFERENT device into
        // it: the launch is accepted during capture but the node faults on
        // replay. That is the `Page not present` on the first decode step of a
        // layer-split model, and it is reproducible in ~30 lines — see
        // `crates/grim-backend-rocm/examples/p2p_graph_probe.rs` (one `add_into`
        // on device 1 captured while device 0's stream captures → fault on
        // GPU node-1). Peer access does NOT help: `enable_peer_access` succeeds
        // both ways on this box (Pcie class) and the fault still occurs, because
        // the failure is the capture/replay device mismatch, not pointer
        // reachability. Enabling P2P and hoping is what produced a crash for
        // every arena format (f16 included, which uses no packed KV kernel).
        //
        // Refuse here so the caller stays on the eager path, which moves the
        // hidden state per block explicitly and IS correct across devices. On a
        // two-GPU split eager is also FASTER than a single-GPU graph (two cards
        // share the weight GEMV), so this costs no throughput. Making the graph
        // work on a split model needs ONE GRAPH PER DEVICE with the boundary
        // hidden state handed off between replays — a feature, not a flag.
        // A6: the single-device refusal is GONE. A layer-split model now
        // captures ONE GRAPH PER DEVICE (task A2): `set_layer_devices` below
        // derives the per-device segments, `begin_capture` opens segment 0,
        // `forward_capture` advances each interior boundary, `end_capture`
        // closes the last, and `replay_chain` hands the hidden state across
        // with an ordered peer copy (A4). Legacy single-device graphs never
        // see any of it (segments stay on the legacy path).
        // (A6: the placement the buffers were allocated with drives
        // set_layer_devices below — see the DecodeGraph::new call site.)
        let dev = dev_for_qwen35(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        // The recurrent conv width. `q_buf` doubles as the conv scratch, and
        // the Mamba short-conv staging below is sized from it, so it is
        // derived here rather than inherited from the attention query width —
        // coupling the two is what made the conv scratch 2048 rows too narrow
        // on Qwen3.5-9B and aborted capture at step 1.
        let kda_conv = (self.cfg.ssm_dt_rank + 2 * self.cfg.ssm_n_group) * self.cfg.ssm_d_state;
        // `q_buf` holds a PROJECTION OUTPUT, so its width must cover the widest
        // projection any layer writes into it:
        //   * recurrent (KDA) layers write `attn_qkv` at the conv width,
        //   * full-attention layers write the FUSED q+gate at `2 * q_dim`
        //     (llama.cpp `create_tensor_qkv(..., n_embd_head_k*n_head*2)`).
        // Sizing it `max(q_dim, kda_conv)` omitted the factor of 2, so on the
        // 27B (`q_dim=6144`, `kda_conv=10240`) the attention q+gate output
        // (12288) did not fit and capture aborted at layer 3 with
        // `expected [1,12288], got [1,10240]`. Derive the width from the loaded
        // weights so it tracks whatever this checkpoint actually projects.
        let q_dim = self.cfg.num_heads * self.cfg.head_dim;
        let mut n_q = q_dim.max(kda_conv);
        for b in &self.blocks {
            if b.is_full_attention {
                if let Some(wq) = &b.wq {
                    n_q = n_q.max(wq.weight().shape().dims()[0]);
                }
                if let Some(qkv) = &b.attn_qkv {
                    n_q = n_q.max(qkv.weight().shape().dims()[0]);
                }
            } else if let Some(qkv) = &b.attn_qkv {
                n_q = n_q.max(qkv.weight().shape().dims()[0]);
            }
        }
        let n_k = self.cfg.num_kv_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        // Phase 3: with a fixed KV capacity the arena no longer scales with the
        // advertised context — `ctx` is clamped so the footprint is the cap,
        // and the ring policy rides on the buffers for capture AND replay.
        let evict = crate::qwen35::kv_eviction_policy(&self.device);
        let ctx = evict.effective_ctx(max_ctx.max(1));
        let nh = self.cfg.num_heads;
        // Short-conv hidden width == the KDA conv width, NOT the attention
        // query width. The allocator stages `3 * sc_h_dim` for it, so taking
        // `n_q` here staged a buffer whose width tracked whatever the
        // attention query happened to be.
        let sc_h_dim = if kda_conv > 0 { kda_conv } else { n_q };
        let sc_l_cache = self.cfg.ssm_d_conv.max(4);
        let hidden = self.cfg.hidden_size;

        // `n_q` is `(q_dim).max(kda_conv)`: correct for `q_buf`, which holds a
        // PROJECTION OUTPUT and must fit conv_dim (recurrent) or 2*q_dim
        // (fused Q|gate, attention). It is NOT the branch width. `attn_out_buf`
        // is consumed only by attention layers now — recurrent layers write
        // their branch to `KdaLayerBuffers::branch` at value_dim — so it gets
        // the true `q_dim`. See `attn_out_buf`'s doc for the two references.
        let n_attn_out = self.cfg.num_heads * self.cfg.head_dim;
        let layer_devices: Vec<usize> = slot_to_physical
            .iter()
            .map(|&phys| match self.blocks[phys].device {
                grim_tensor::Device::Rocm(ord) => ord,
                _ => dev.ordinal(),
            })
            .collect();
        // When Qwen35 will immediately replace k_arena/v_arena with a non-F32
        // dtype (Q8_1 / F16 / Int8 / Int4 / WhiteCrow) sized to `max_ctx` (not
        // `batch * max_ctx`), pass `1` here to avoid a transient `batch * ctx`
        // F32 VRAM spike (e.g. 48 MiB × 2 × 42 layers = 4 GiB at batch=3) that
        // OOMs rocm:0 before the replacement loop even runs.
        let kv_dt_pre = crate::qwen35::kv_arena_dtype(&self.device);
        let alloc_ctx = if kv_dt_pre.arith != grim_tensor::ArithType::F32 {
            1
        } else {
            ctx
        };
        let mut buffers = DecodeGraphBuffers::allocate_with_layer_devices(
            &dev,
            Some(&layer_devices),
            total_slots,
            hidden,
            n_q,
            n_attn_out,
            n_k,
            n_v,
            inter,
            alloc_ctx,
            vocab,
            nh,
            batch,
            0,
            0,
            sc_h_dim,
            sc_l_cache,
            0,
                    false,   // skip_kv_arenas
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;
        buffers.max_ctx = ctx;

        // Qwen35 owns its KV arena representation: f16 by default (validated
        // eager + graph), int8 when `GRIM_KV_ARENA=int8`, f32 on explicit
        // opt-out. The shared allocator follows the global GRIM_F16_KV flag
        // (default off), so the empty arenas are swapped here for the right
        // dtype. Launchers derive the representation from STORAGE (never env),
        // and the seeder copies codes + int8 scales bit-exact when both arenas
        // share one format — which they do, because both sides ask the same
        // resolver.
        {
            use grim_backend_rocm::RocmStorage;
            let kv_dt = crate::qwen35::kv_arena_dtype(&self.device);
            let fmt = crate::qwen35::kv_arena_format_qwen(&self.device);
            // The capture dispatch reads this to pick a device-total kernel
            // pair. Recorded from the RESOLVED FORMAT: the arena's shape cannot
            // tell 8-bit codes from 4-bit ones (its innermost axis is a head's
            // BYTE count), so the width has to be carried, not inferred.
            buffers.kv_arena_bits = match fmt {
                grim_backend_rocm::KvArenaFormat::Int8 => Some(8),
                grim_backend_rocm::KvArenaFormat::Int4 => Some(4),
                grim_backend_rocm::KvArenaFormat::Int2V4 => Some(2),
                // WhiteCrow: the BLOCK width (67 B), not a code width — see `KV_ARENA_BITS_WHITECROW`.
                grim_backend_rocm::KvArenaFormat::WhiteCrow => {
                    Some(grim_backend_rocm::KV_ARENA_BITS_WHITECROW)
                }
                // Q8_1 Dot4: 36 bytes per 32 elements.
                grim_backend_rocm::KvArenaFormat::Q8_1 => {
                    Some(grim_backend_rocm::KV_ARENA_BITS_Q8_1)
                }
                grim_backend_rocm::KvArenaFormat::K8V4 => {
                    Some(grim_backend_rocm::KV_ARENA_BITS_K8V4)
                }
                grim_backend_rocm::KvArenaFormat::K6V4 => {
                    Some(grim_backend_rocm::KV_ARENA_BITS_K6V4)
                }
                _ => None,
            };
            if kv_dt.arith != grim_tensor::ArithType::F32 {
                // Packed formats store MULTIPLE codes per byte, so the arena's
                // trailing dim is the PACKED row extent in bytes, not the f32
                // element extent. The seeder asserts graph-arena last dim ==
                // the eager arena's packed kv_stride; a full-width graph arena
                // fails the seed loud (good) but also doubles every row a
                // byte-extent kernel indexes (silent). int8 is 1 byte/elem
                // (no-op); int4 packs 2 codes/byte; int2v4's allocation takes
                // its wider side (V, 2 codes/byte) per the format's row_bytes.
                let packed_factor: f64 = match fmt {
                    grim_backend_rocm::KvArenaFormat::Int4
                    | grim_backend_rocm::KvArenaFormat::Int2V4 => 0.5,
                    grim_backend_rocm::KvArenaFormat::WhiteCrow => 67.0 / 128.0,
                    grim_backend_rocm::KvArenaFormat::Q8_1
                    | grim_backend_rocm::KvArenaFormat::K8V4 => 36.0 / 32.0,
                    // K6V4 allocates the K-side extent: 28 B per 32 values.
                    grim_backend_rocm::KvArenaFormat::K6V4 => 28.0 / 32.0,
                    _ => 1.0,
                };
                let mut pending_adopted =
                    QWEN35_PENDING_ADOPTED_KV.with(|cell| cell.borrow_mut().take());
                for layer_idx in 0..buffers.k_arena.len() {
                    // Skip GDN / linear-attention layers: they never read or write KV
                    // arenas. Resizing all 64 layers instead of the 16 full-attention
                    // layers wasted 1.62 GiB/card at 28k (and 11.5 GiB/card at 200k).
                    if !self
                        .blocks
                        .get(layer_idx)
                        .map_or(false, |b| b.is_full_attention)
                    {
                        continue;
                    }
                    let mut dims = buffers.k_arena[layer_idx].shape().dims().to_vec();
                    // C2: Qwen35 MTP verify is single-sequence (eff_batch = 1), so
                    // k_arena/v_arena only need `max_ctx` rows regardless of `batch`.
                    if let Some(first) = dims.first_mut() {
                        *first = max_ctx;
                    }
                    if let Some(last) = dims.last_mut() {
                        *last = ((*last as f64) * packed_factor) as usize;
                    }
                    let shape = grim_tensor::Shape::from_slice(&dims);
                    let v_shape = if fmt == grim_backend_rocm::KvArenaFormat::K8V4 {
                        let mut vdims = buffers.v_arena[layer_idx].shape().dims().to_vec();
                        if let Some(first) = vdims.first_mut() {
                            *first = max_ctx;
                        }
                        if let Some(last) = vdims.last_mut() {
                            *last = ((*last as f64) * (20.0 / 32.0)) as usize;
                        }
                        grim_tensor::Shape::from_slice(&vdims)
                    } else {
                        shape.clone()
                    };
                    if let Some(slot) = pending_adopted.as_mut().and_then(|v| v.get_mut(layer_idx)) {
                        if let Some((mut k_adopted, mut v_adopted)) = slot.take() {
                            k_adopted.set_shape(shape.clone());
                            v_adopted.set_shape(v_shape);
                            buffers.k_arena[layer_idx] = k_adopted;
                            buffers.v_arena[layer_idx] = v_adopted;
                            continue;
                        }
                    }
                    for (arena, a_shape) in [
                        (&mut buffers.k_arena[layer_idx], &shape),
                        (&mut buffers.v_arena[layer_idx], &v_shape),
                    ] {
                        let arena_ord = arena.device_ordinal();
                        let arena_dev = grim_backend_rocm::RocmDevice::shared(arena_ord);
                        let narrowed = RocmStorage::alloc_gpu(
                            a_shape,
                            kv_dt.clone(),
                            &arena_dev.allocator_handle(),
                            arena_ord,
                        )
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!(
                                "graph KV arena alloc ({:?}): {e}",
                                kv_dt.arith
                            ))
                        })?;
                        let _ = arena_dev.launch_memset_u8(&narrowed, 0, narrowed.bytes());
                        *arena = narrowed;
                    }
                }
            }
            // Packed codes need their f32 scale sidecars before capture. One f32
            // per (row, kv head) per side — the same layout at every width.
            // WhiteCrow has NO sidecar (scale + zero are inline in each block),
            // so allocating one here would leave a dead buffer the append never
            // writes — skip it explicitly.
            if kv_dt.arith == grim_tensor::ArithType::U8
                && fmt != grim_backend_rocm::KvArenaFormat::WhiteCrow
            {
                let n_kv = self.cfg.num_kv_heads;
                buffers.allocate_packed_kv_scales(&dev, n_kv).map_err(|e| {
                    grim_core::error::Error::Backend(format!("graph packed KV scales: {e}"))
                })?;
            }
            // Phase 3: publish the ring so the Qwen35 capture sites bake the
            // right cap/sinks into kv_append and attention.
            buffers.kv_ring = evict.ring();
            if evict.cap_rows.is_some() {
                eprintln!(
                    "[qwen35] KV eviction ring: capacity {} token rows, {} sinks \
                     (arena ctx clamped {} -> {})",
                    evict.cap_rows.unwrap_or(0),
                    evict.sinks,
                    max_ctx,
                    ctx
                );
            }

            // WhiteCrow token-parallel split: allocate the per-layer partial
            // scratch OUTSIDE capture so the pointers are stable across
            // replays. chunk_len=512 is the bench-chosen point (measured 3x
            // at 1K ctx to 154x at 64K over the serial kernel); chunks beyond
            // the device-derived live range publish empty partials, so a
            // fixed max_chunks = ceil(ctx/512) grid serves every context the
            // arena can hold. Skipped when the context can't fill two chunks
            // (the split would only add a second launch).
            if fmt == grim_backend_rocm::KvArenaFormat::WhiteCrow {
                // Sweep (paged_whitecrow_bench, GRIM_CHUNK_LEN): 128 wins at
                // every context up to 16K (350 us @1K vs 1799 at 512); 256 is
                // marginally better only at 64K (1219 vs 1298 us). Default 128;
                // the partial-buffer cost of more chunks is tiny.
                const WC_SPLIT_CHUNK_LEN: u32 = 128;
                let max_chunks = (ctx as u32).div_ceil(WC_SPLIT_CHUNK_LEN).max(1);
                if max_chunks > 1 {
                    // Graph attention capture uses steps = 1 (hardwired at
                    // the capture site), so partials are sized exactly.
                    let steps = 1usize;
                    let hd = self.cfg.head_dim;
                    let per_chunk = batch * steps * nh;
                    let dt_f32 = grim_tensor::DType {
                        arith: grim_tensor::ArithType::F32,
                        storage: grim_tensor::Storage::Native,
                    };
                    let mut pm = Vec::with_capacity(buffers.layer_devices.len());
                    let mut pl = Vec::with_capacity(buffers.layer_devices.len());
                    let mut po = Vec::with_capacity(buffers.layer_devices.len());
                    for &ord in &buffers.layer_devices {
                        let l_dev = grim_backend_rocm::RocmDevice::shared(ord);
                        let alloc = |elems: usize| -> Result<grim_backend_rocm::RocmStorage> {
                            grim_backend_rocm::RocmStorage::alloc_gpu(
                                &Shape::from_slice(&[elems]),
                                dt_f32.clone(),
                                &l_dev.allocator_handle(),
                                ord,
                            )
                            .map_err(grim_core::error::Error::Tensor)
                        };
                        pm.push(alloc(max_chunks as usize * per_chunk)?);
                        pl.push(alloc(max_chunks as usize * per_chunk)?);
                        po.push(alloc(max_chunks as usize * per_chunk * hd)?);
                    }
                    buffers.wc_split_pm = pm;
                    buffers.wc_split_pl = pl;
                    buffers.wc_split_po = po;
                    buffers.wc_split_chunk_len = Some(WC_SPLIT_CHUNK_LEN);
                    eprintln!(
                        "[qwen35] WhiteCrow split attention: {max_chunks} chunks x {WC_SPLIT_CHUNK_LEN} tokens/launch (graph)"
                    );
                }
            }
        }

        // Size each layer's `q_buf` to ITS OWN projection width. The pool
        // allocates one width for every layer, but a recurrent layer projects
        // `attn_qkv` at the conv width while a full-attention layer projects
        // the fused q+gate at `2*q_dim`. A single shared width fails
        // `linear_decode`'s exact out-shape check on whichever layer type does
        // not match it (`kda.attn_qkv @ layer 0: expected [1,10240], got
        // [1,12288]`). `q_buf` also backs the short-conv scratch for recurrent
        // layers, and there its width IS the conv width, so per-layer sizing is
        // correct for both uses.
        let dt = grim_tensor::DType {
            arith: grim_tensor::ArithType::F32,
            storage: grim_tensor::Storage::Native,
        };
        for (layer_idx, &phys_idx) in slot_to_physical.iter().enumerate() {
            let block = &self.blocks[phys_idx];
            let width = if block.is_full_attention {
                block
                    .wq
                    .as_ref()
                    .map(|l| l.weight().shape().dims()[0])
                    .or_else(|| {
                        block
                            .attn_qkv
                            .as_ref()
                            .map(|l| l.weight().shape().dims()[0])
                    })
                    .unwrap_or(2 * q_dim)
            } else {
                block
                    .attn_qkv
                    .as_ref()
                    .map(|l| l.weight().shape().dims()[0])
                    .unwrap_or(kda_conv)
            };
            if width != n_q && width > 0 {
                let blk_ord = match block.device {
                    grim_tensor::Device::Rocm(ord) => ord,
                    _ => dev.ordinal(),
                };
                let blk_dev = grim_backend_rocm::RocmDevice::shared(blk_ord);
                buffers.q_buf[layer_idx] = grim_backend_rocm::RocmStorage::alloc_gpu(
                    &Shape::new(vec![batch, width]),
                    dt.clone(),
                    &blk_dev.allocator_handle(),
                    blk_ord,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("q_buf layer alloc: {e}")))?;
            }
        }

        if self.cfg.ssm_dt_rank > 0 {
            let n_val = self.cfg.ssm_dt_rank;
            let n_key = self.cfg.ssm_n_group;
            let d_state = self.cfg.ssm_d_state;
            for (layer_idx, &phys_idx) in slot_to_physical.iter().enumerate() {
                let block = &self.blocks[phys_idx];
                if !block.is_full_attention {
                    let blk_ord = match block.device {
                        grim_tensor::Device::Rocm(ord) => ord,
                        _ => dev.ordinal(),
                    };
                    let blk_dev = grim_backend_rocm::RocmDevice::shared(blk_ord);
                    buffers.allocate_kda_layer(
                        &blk_dev, layer_idx, batch, n_val, n_key, d_state, kda_conv,
                        self.cfg.hidden_size,
                    )?;
                }
            }
        }

        let ords: Vec<usize> = buffers.layer_devices.clone();
        let mut graph = DecodeGraph::new(&dev, buffers, stream);

        // M5: stage the per-recurrent-layer KDA descriptors OUTSIDE the capture
        // bracket. An H2D copy inside capture poisons it — measured: the emitter
        // doing this produced `hipMemcpyHostToDevice ... error code 906`. The
        // KDA buffers above are allocated in the same (non-capturing) place.
        //
        // Indexed by virtual slot (None for attention slots), so the emitter can look
        // one up by the slot it is emitting.
        let mut kda_desc_ptrs: Vec<Option<u64>> = vec![None; total_slots];
        for (layer_idx, &phys_idx) in slot_to_physical.iter().enumerate() {
            let block = &self.blocks[phys_idx];
            if block.is_full_attention {
                continue;
            }
            let Some(kda) = graph.buffers.kda.get(layer_idx).and_then(|k| k.as_ref()) else {
                continue;
            };
            let blk_ord = match block.device {
                grim_tensor::Device::Rocm(ord) => ord,
                _ => dev.ordinal(),
            };
            let blk_dev = grim_backend_rocm::RocmDevice::shared(blk_ord);
            let conv_w = block.ssm_conv1d.as_ref().ok_or_else(|| {
                grim_core::error::Error::Backend(format!(
                    "layer {layer_idx} has no short-conv weight"
                ))
            })?;
            let cw = dst_downcast(conv_w.storage().as_ref())?;
            let dims = cw.shape().dims();
            let dt_bias = block.ssm_dt_bias_dev.as_ref().ok_or_else(|| {
                grim_core::error::Error::Backend(format!("layer {layer_idx} has no dt.bias"))
            })?;
            let ssm_a = block.ssm_a_dev.as_ref().ok_or_else(|| {
                grim_core::error::Error::Backend(format!("layer {layer_idx} has no ssm_a"))
            })?;
            let ssm_norm = block.ssm_norm_dev.as_ref().ok_or_else(|| {
                grim_core::error::Error::Backend(format!("layer {layer_idx} has no ssm_norm"))
            })?;
            let desc = grim_backend_rocm::scythe_task_descriptors::KdaTaskDescriptor {
                conv_in: graph.buffers.q_buf[layer_idx].device_ptr_u64().unwrap_or(0),
                conv_w: cw.device_ptr_u64().unwrap_or(0),
                conv_bias: 0,
                conv_state: graph.buffers.sc_state[layer_idx]
                    .device_ptr_u64()
                    .unwrap_or(0),
                conv_out: kda.conv_out.device_ptr_u64().unwrap_or(0),
                alpha: kda.alpha.device_ptr_u64().unwrap_or(0),
                beta: kda.beta.device_ptr_u64().unwrap_or(0),
                dt_bias: dst_downcast(dt_bias.as_ref())?
                    .device_ptr_u64()
                    .unwrap_or(0),
                ssm_a: dst_downcast(ssm_a.as_ref())?.device_ptr_u64().unwrap_or(0),
                ssm_norm: dst_downcast(ssm_norm.as_ref())?
                    .device_ptr_u64()
                    .unwrap_or(0),
                gate: kda.gate.device_ptr_u64().unwrap_or(0),
                state: kda.state.device_ptr_u64().unwrap_or(0),
                acc: kda.acc_scratch.device_ptr_u64().unwrap_or(0),
                branch: kda.branch.device_ptr_u64().unwrap_or(0),
                num_v: kda.num_val_heads as u32,
                num_k: kda.num_key_heads as u32,
                head_dim: kda.head_dim as u32,
                batch: graph.buffers.batch.max(1) as u32,
                channels: dims.first().copied().unwrap_or(0) as u32,
                kernel_size: dims.get(1).copied().unwrap_or(0) as u32,
                eps: block.attn_norm.eps,
                has_z: 1,
            };
            kda_desc_ptrs[layer_idx] = Some(
                desc.upload(&blk_dev)
                    .map_err(|e| grim_core::error::Error::Backend(format!("kda desc: {e}")))?,
            );
        }
        graph.kda_desc_ptrs = kda_desc_ptrs;
        // A6: derive the per-device capture segments from the placement the
        // buffers were allocated with. Single-device models get one segment
        // and stay on the legacy single-graph path (split_capture() == false).
        graph.set_layer_devices(&ords);

        // Pre-capture VRAM guard: verify each device has at least 500 MB free VRAM
        // headroom (configurable via GRIM_GRAPH_MIN_FREE_MB) for lazy kernel module
        // loads (hsaco), activation scratch, and driver state.
        let min_free_mb = std::env::var("GRIM_GRAPH_MIN_FREE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(500);
        let min_free_bytes: u64 = min_free_mb * 1024 * 1024;
        let mut unique_ords: Vec<usize> = Vec::new();
        for &ord in &ords {
            if !unique_ords.contains(&ord) {
                unique_ords.push(ord);
            }
        }
        for ord in unique_ords {
            // Flush idle prefill blocks from the caching allocator back to HIP so
            // `vram_info(ord)` measures real free VRAM rather than pool-held slack.
            {
                let _g = grim_backend_rocm::DeviceGuard::set(ord as i32);
                grim_backend_rocm::RocmDevice::shared(ord)
                    .allocator_handle()
                    .empty_cache();
            }
            let (free, total) = grim_backend_rocm::vram_info(ord);
            if total > 0 && free < min_free_bytes {
                return Err(grim_core::error::Error::Backend(format!(
                    "card {ord} over-committed: {:.2} GB free (< {:.2} GB minimum) before decode-graph capture",
                    free as f64 / 1e9,
                    min_free_bytes as f64 / 1e9
                )));
            }
        }

        Ok(graph)
    }

    fn prepare_zero_copy_kv_adopt(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        kv_cap: usize,
    ) -> (Vec<bool>, usize) {
        let (adopted_kv, adopted_bytes) = self.take_eager_kv_for_graph(session, kv_cap);
        let mask: Vec<bool> = adopted_kv.iter().map(|o| o.is_some()).collect();
        if adopted_bytes > 0 {
            QWEN35_PENDING_ADOPTED_KV.with(|cell| *cell.borrow_mut() = Some(adopted_kv));
        }
        (mask, adopted_bytes)
    }

    fn snapshot_adopted_kv_row0(
        &self,
        g: &DecodeGraph,
        adopted_mask: &[bool],
    ) -> Vec<(usize, Vec<u8>, Vec<u8>)> {
        let k_row_bytes = self.cfg.num_kv_heads * (self.cfg.head_dim / 32) * 36;
        let v_row_bytes = if g.buffers.kv_arena_bits == Some(grim_backend_rocm::KV_ARENA_BITS_K8V4) {
            self.cfg.num_kv_heads * (self.cfg.head_dim / 32) * 20
        } else {
            k_row_bytes
        };
        // The warmup forwards run at the BUFFER allocation batch
        // (`forward_graph` reads `buffers.batch`; `set_active_batch` only
        // rewrites shapes) and the driver runs TWO of them, each appending a
        // batch and bumping layer_totals: with layer_totals starting at 0 they
        // overwrite rows 0..2*batch. Saving only row 0 left row 1 holding
        // warmup KV (measured: window base 7, the M=1 arm's slot 1 differed
        // from its own prefill value while slot 0 was restored). Save the whole
        // warmup range.
        let rows = 2 * g.buffers.batch.max(1);
        Self::snapshot_adopted_row0(g, adopted_mask, k_row_bytes, v_row_bytes, rows)
    }

    fn restore_adopted_kv_row0(
        &self,
        g: &mut DecodeGraph,
        saved: &[(usize, Vec<u8>, Vec<u8>)],
        valid_rows: u32,
    ) {
        Self::restore_adopted_row0(g, saved);
        if !saved.is_empty() {
            g.buffers.current_pos = valid_rows;
        }
    }

    fn return_adopted_kv_to_session(
        &self,
        g: DecodeGraph,
        session: &mut dyn grim_core::session::SessionT,
        adopted_mask: &[bool],
        saved_row0: &[(usize, Vec<u8>, Vec<u8>)],
    ) {
        self.return_adopted_kv_to_session_impl(g, session, adopted_mask, saved_row0);
    }

    fn return_pending_adopted_kv_to_session(
        &self,
        session: &mut dyn grim_core::session::SessionT,
    ) {
        self.return_pending_adopted_kv_impl(session);
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        set_current_hadamard_plan(self.hadamard_plan.as_ref());
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_qwen35(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        // Embedding gather
        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        if std::env::var_os("GRIM_HADAMARD_NO_INVERSE").is_none() {
            if let Some(plan) = current_hadamard_plan() {
                if plan.inverse.contains("token_embd.weight") {
                    let signs = plan.signs_for(&dev, hidden)
                        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                        .ok_or_else(|| grim_core::error::Error::Backend(
                            "prism.hadamard has no sign vector for width ".to_string() + &hidden.to_string(),
                        ))?;
                    let n_blk = (hidden / plan.block_size as usize) as u32;
                    let need = batch * hidden;
                    let scratch = hadamard_scratch_ensure(&dev, need)?;
                    if std::env::var_os("GRIM_HADAMARD_INVERSE_FWD").is_some() {
                        // experimental: signs then FWHT
                        dev.mul_into(&graph.buffers.layer_input[0], &*signs, scratch)
                            .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse signs: {e}")))?;
                        grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                            &dev,
                            scratch,
                            &graph.buffers.layer_input[0],
                            None,
                            1024,
                            n_blk,
                            batch,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse fwht: {e}")))?;
                    } else {
                        grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                            &dev,
                            &graph.buffers.layer_input[0],
                            scratch,
                            None,
                            1024,
                            n_blk,
                            batch,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse fwht: {e}")))?;
                        dev.mul_into(
                            scratch,
                            &*signs,
                            &graph.buffers.layer_input[0],
                        )
                        .map_err(|e| grim_core::error::Error::Backend(format!("hadamard inverse signs: {e}")))?;
                    }
                }
            }
        }

        // M1/M2 emitter: one node per model-level launch, only during the
        // capture bracket (warmups run the same code with capturing=false and
        // must not push duplicate nodes). Each layer emits a block node
        // (ATTENTION or RECURRENT) plus a GEMM node for its dense FFN; the
        // per-launch refinement inside forward_graph is follow-on work.
        let mut emit_last: u32 = u32::MAX;
        if graph.emitter.is_some() && graph.capturing {
            let seg0 = graph
                .segments
                .first()
                .map(|s| s.device)
                .unwrap_or(dev.ordinal());
            emit_last = graph.emit_node(
                grim_backend_rocm::task_graph::op::ELEMENTWISE,
                [
                    hidden as u32,
                    batch as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                &[
                    (
                        graph.buffers.token_ids_dev.device_ptr_u64().unwrap_or(0),
                        graph.buffers.token_ids_dev.bytes() as u64,
                        1,
                    ),
                    (
                        graph.buffers.layer_input[0].device_ptr_u64().unwrap_or(0),
                        graph.buffers.layer_input[0].bytes() as u64,
                        2,
                    ),
                ],
                &[],
                seg0 as u8,
            );
        }

        // Forward all virtual slots (`0..num_layers` unlooped; `slot_to_physical` when looped).
        let slot_to_physical: Vec<usize> = self
            .loop_adapter
            .as_ref()
            .map(|a| a.cfg.slot_to_physical(self.blocks.len()))
            .unwrap_or_else(|| (0..self.blocks.len()).collect());
        let total_slots = slot_to_physical.len();
        let loop_scratch = if let Some(plan) =
            crate::decode_graph_loop::LoopedGraphPlan::from_qwen35(self)
        {
            Some(crate::decode_graph_loop::LoopGraphScratch::allocate(
                &dev,
                graph.buffers.batch.max(1),
                self.cfg.hidden_size,
                plan.max_lora_rank,
                plan.max_lora_out_dim,
                self.loop_adapter.as_deref(),
            )?)
        } else {
            None
        };
        let mut norm_already_fused = false;
        for (i, &phys_idx) in slot_to_physical.iter().enumerate() {
            let block = &self.blocks[phys_idx];
            let pass_loras = self.loop_adapter.as_ref().and_then(|adapter| {
                let c_start = adapter.cfg.core_start;
                let c_end = adapter.cfg.core_end;
                let c_len = c_end.saturating_sub(c_start);
                if i >= c_start && c_len > 0 {
                    let core_slots = adapter.cfg.num_passes * c_len;
                    if i < c_start + core_slots {
                        let pass = (i - c_start) / c_len;
                        if pass >= 1 {
                            return adapter
                                .core_loras
                                .get(pass - 1)
                                .and_then(|m| m.get(&phys_idx));
                        }
                        return None;
                    }
                    return adapter.coda_loras.get(&phys_idx);
                }
                None
            });
            let blk_ord = match block.device {
                grim_tensor::Device::Rocm(ord) => ord,
                _ => dev.ordinal(),
            };
            let blk_dev = grim_backend_rocm::RocmDevice::shared(blk_ord);
            let _guard = grim_backend_rocm::DeviceGuard::set(blk_ord as i32);

            // Phase 3: capture-safe loop boundary ops (anchor capture, WorkspaceEntry,
            // CrossPassMixer) before running slot `i`.
            if let (Some(adapter), Some(scratch)) = (self.loop_adapter.as_ref(), loop_scratch.as_ref()) {
                let cfg = &adapter.cfg;
                let c_start = cfg.core_start;
                let c_len = cfg.core_end.saturating_sub(c_start);
                let t_eff = cfg.effective_passes();
                let is_core_exit = cfg.mixer_source == grim_loops::MixerSource::CoreExit;
                let in_buf = &graph.buffers.layer_input[i];
                if c_len > 0 && t_eff >= 2 {
                    if i == c_start {
                        if let Some(dst) = scratch.anchor_h.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                            scratch.copy_hidden_into(&blk_dev, in_buf, dst)?;
                        }
                    }
                    if i >= c_start && i < c_start + t_eff * c_len {
                        let pass = (i - c_start) / c_len;
                        let offset_in_pass = (i - c_start) % c_len;
                        if pass == 0 && !is_core_exit {
                            if let Some(tap) = scratch.prev_taps.get(&phys_idx) {
                                if let Some(dst) = tap.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                                    scratch.copy_hidden_into(&blk_dev, in_buf, dst)?;
                                }
                            }
                        }
                        if pass >= 1 {
                            if offset_in_pass == 0 {
                                scratch.record_workspace_entry(
                                    &blk_dev,
                                    pass - 1,
                                    in_buf,
                                    cfg.anchor_only,
                                )?;
                            }
                            scratch.record_cross_pass_mixer(
                                &blk_dev,
                                pass - 1,
                                phys_idx,
                                in_buf,
                                is_core_exit,
                                cfg.anchor_only,
                            )?;
                        }
                    }
                }
            }

            if std::env::var("GRIM_GRAPH_TRACE").is_ok() {
                eprintln!(
                    "[graph-trace] slot {i}/{total_slots} (phys {phys_idx}) on rocm:{blk_ord} (capturing={})",
                    graph.capturing
                );
            }
            let is_attn = block.is_full_attention;
            let has_emitter = graph.emitter.is_some();
            let mut emitter = if is_attn && graph.capturing {
                LaunchEmitter::new(&mut graph.emitter, emit_last, blk_ord as u8)
            } else {
                None
            };
            // Disable next-layer RMSNorm fusion when a loop boundary op sits between slot `i`
            // and slot `i + 1` so the un-normed hidden state is preserved for the boundary op.
            let next_has_loop_boundary = self.loop_adapter.as_ref().is_some_and(|adapter| {
                let c_start = adapter.cfg.core_start;
                let c_len = adapter.cfg.core_end.saturating_sub(c_start);
                let t_eff = adapter.cfg.effective_passes();
                c_len > 0 && t_eff >= 2 && (i + 1 >= c_start && i + 1 <= c_start + t_eff * c_len)
            });
            let next_norm = if has_emitter || next_has_loop_boundary {
                None
            } else if i + 1 < total_slots {
                let next_phys = slot_to_physical[i + 1];
                Some((
                    &self.blocks[next_phys].attn_norm.weight,
                    self.blocks[next_phys].attn_norm.eps,
                ))
            } else {
                Some((&self.output_norm.weight, self.output_norm.eps))
            };
            norm_already_fused = block.forward_graph_with_hadamard_and_loras(
                i,
                &graph.buffers,
                &blk_dev,
                None,
                emitter.as_mut(),
                next_norm,
                norm_already_fused,
                self.hadamard_plan.as_ref(),
                pass_loras,
                loop_scratch.as_ref(),
            )?;

            // Phase 3: post-slot Core pass boundary saves (`s_prev`, `s_0`, `s_ref`) and
            // `LoopCD-Hidden` extrapolation right before Coda.
            if let (Some(adapter), Some(scratch)) = (self.loop_adapter.as_ref(), loop_scratch.as_ref()) {
                let cfg = &adapter.cfg;
                let c_start = cfg.core_start;
                let c_len = cfg.core_end.saturating_sub(c_start);
                let t_eff = cfg.effective_passes();
                if c_len > 0 && t_eff >= 2 && i >= c_start && i < c_start + t_eff * c_len {
                    let pass = (i - c_start) / c_len;
                    let offset_in_pass = (i - c_start) % c_len;
                    if offset_in_pass + 1 == c_len {
                        let out_buf = &graph.buffers.layer_output[i];
                        if let Some(dst) = scratch.s_prev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                            scratch.copy_hidden_into(&blk_dev, out_buf, dst)?;
                        }
                        if pass == 0 {
                            if let Some(dst) = scratch.s_0.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                                scratch.copy_hidden_into(&blk_dev, out_buf, dst)?;
                            }
                        }
                        if pass + 2 == t_eff {
                            if let Some(dst) = scratch.s_ref.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                                scratch.copy_hidden_into(&blk_dev, out_buf, dst)?;
                            }
                        }
                        if pass + 1 == t_eff && cfg.loop_cd_omega != 0.0 && !cfg.loop_cd_thinking {
                            scratch.record_loop_cd_hidden(
                                &blk_dev,
                                out_buf,
                                cfg.loop_cd_ref == grim_loops::LoopCdRef::First,
                                cfg.loop_cd_omega,
                                cfg.loop_cd_rms_match,
                            )?;
                        }
                    }
                }
            }
            if let Some(e) = emitter.as_ref() {
                emit_last = e.last();
            }
            if graph.emitter.is_some() && graph.capturing && !is_attn {
                // The RECURRENT layer keeps its summary node: the ring's
                // OP_RECURRENT arm runs the whole KDA STEP (the short conv,
                // the gated delta rule and the head norm), so one node
                // names one launch, and there is no per-launch split to make
                // (the recurrent path's launches are the recurrent step's
                // internals, which the arm runs inline).
                let kind = grim_backend_rocm::task_graph::op::RECURRENT;
                let mut args = vec![
                    (
                        graph.buffers.layer_input[i].device_ptr_u64().unwrap_or(0),
                        graph.buffers.layer_input[i].bytes() as u64,
                        1u8,
                    ),
                    (
                        graph.buffers.k_arena[i].device_ptr_u64().unwrap_or(0),
                        graph.buffers.k_arena[i].bytes() as u64,
                        0u8,
                    ),
                    (
                        graph.buffers.v_arena[i].device_ptr_u64().unwrap_or(0),
                        graph.buffers.v_arena[i].bytes() as u64,
                        0u8,
                    ),
                    (
                        graph.buffers.layer_output[i].device_ptr_u64().unwrap_or(0),
                        graph.buffers.layer_output[i].bytes() as u64,
                        2u8,
                    ),
                ];
                if !is_attn {
                    // M5: the RECURRENT node's WEIGHT operand is the device-resident
                    // descriptor the wave's OP_RECURRENT arm casts to. Without it the
                    // plan cannot bind the node, and `ring_ready` would advertise
                    // coverage that does not exist.
                    let ptr = graph
                        .kda_desc_ptrs
                        .get(i)
                        .copied()
                        .flatten()
                        .ok_or_else(|| {
                            grim_core::error::Error::Backend(format!(
                                "emit: recurrent layer {i} has no staged KDA descriptor"
                            ))
                        })?;
                    args.push((
                        ptr,
                        std::mem::size_of::<
                            grim_backend_rocm::scythe_task_descriptors::KdaTaskDescriptor,
                        >() as u64,
                        0u8,
                    ));
                }
                let blk = graph.emit_node(
                    kind,
                    [
                        self.cfg.head_dim as u32,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ],
                    &args,
                    &[emit_last],
                    blk_ord as u8,
                );
                let ffn_args = [(
                    graph.buffers.layer_output[i].device_ptr_u64().unwrap_or(0),
                    graph.buffers.layer_output[i].bytes() as u64,
                    1u8,
                )];
                // The coverage table's QuantFormat axis: the block's dense FFN
                // rides ffn_down's checkpoint format.
                emit_last = graph.emit_node(
                    grim_backend_rocm::task_graph::op::GEMM,
                    gemm_params(gemm_quant_param(block.ffn_down.weight()), 0),
                    &ffn_args,
                    &[blk],
                    blk_ord as u8,
                );
            }
            // A6: advance an interior device boundary per the A2 capture
            // contract — close segment k (whose last layer is i) and open
            // segment k+1. When not capturing (eager warmup/route/decomp walk),
            // copy boundary_out[si] -> layer_input[i+1] across devices so
            // subsequent layers read finite activations instead of uninitialized memory.
            if graph.segments.len() > 1 {
                if let Some(si) = graph.segments.iter().position(|s| s.layers.contains(&i)) {
                    if i + 1 == graph.segments[si].layers.end && si + 1 < graph.segments.len() {
                        if graph.capturing {
                            graph.end_capture_segment(si)?;
                            graph.begin_capture_segment(si + 1)?;
                        } else {
                            let s = &graph.segments[si];
                            let n = &graph.segments[si + 1];
                            let ev = graph
                                .boundary_evs
                                .get(si)
                                .copied()
                                .unwrap_or(std::ptr::null_mut());
                            if !ev.is_null() {
                                let src = &graph.buffers.boundary_out[si];
                                let dst = &graph.buffers.layer_input[n.layers.start];
                                let staging_ptr = graph
                                    .boundary_staging
                                    .get(si)
                                    .and_then(|st| st.as_ref())
                                    .map(|st| st.as_device_ptr());
                                grim_backend_rocm::peer_access::copy_boundary_ordered_with_staging(
                                    src,
                                    dst,
                                    s.stream,
                                    n.stream,
                                    ev,
                                    staging_ptr,
                                )
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "eager boundary copy {si}: {e}"
                                    ))
                                })?;
                            }
                        }
                    }
                }
            }
        }

        // Final norm + output head on output device
        let last_ord = match self.output.weight().device() {
            grim_tensor::Device::Rocm(ord) => *ord,
            _ => match self.device {
                grim_tensor::Device::Rocm(ord) => ord,
                _ => dev.ordinal(),
            },
        };
        // A6: the head MUST run inside the last segment's bracket, i.e. on the
        // last segment's device — assert, don't assume.
        if graph.segments.len() > 1 {
            let last_seg = graph.segments.last().expect("segments non-empty");
            if last_ord != last_seg.device {
                return Err(grim_core::error::Error::Backend(format!(
                    "forward_capture: head runs on rocm:{last_ord} but the last capture \
                     segment is rocm:{} — the head would land in no graph",
                    last_seg.device
                )));
            }
        }
        let last_dev = grim_backend_rocm::RocmDevice::shared(last_ord);
        let _guard = grim_backend_rocm::DeviceGuard::set(last_ord as i32);
        if std::env::var("GRIM_GRAPH_TRACE").is_ok() {
            eprintln!(
                "[graph-trace] final norm + head on rocm:{last_ord} (capturing={})",
                graph.capturing
            );
        }
        // The head's two launches, through the SAME method the IR walk uses.
        self.forward_graph_head(graph, &last_dev, norm_already_fused)?;

        if graph.emitter.is_some() && graph.capturing {
            emit_last = graph.emit_node(
                grim_backend_rocm::task_graph::op::NORM,
                [
                    self.cfg.hidden_size as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                &[(
                    graph.buffers.head_input.device_ptr_u64().unwrap_or(0),
                    graph.buffers.head_input.bytes() as u64,
                    1u8,
                )],
                &[emit_last],
                last_ord as u8,
            );
            let _ = graph.emit_node(
                grim_backend_rocm::task_graph::op::GEMM,
                gemm_params(
                    gemm_quant_param(self.output.weight()),
                    self.cfg.vocab_size as u32,
                ),
                &[(
                    graph.buffers.head_output.device_ptr_u64().unwrap_or(0),
                    graph.buffers.head_output.bytes() as u64,
                    2u8,
                )],
                &[emit_last],
                last_ord as u8,
            );
        }
        if std::env::var("GRIM_GRAPH_TRACE").is_ok() {
            eprintln!(
                "[graph-trace] head finished (capturing={}): head_in={:#x} (dev={}), head_out={:#x} (dev={}), act_q81={:#x} (dev={})",
                graph.capturing,
                graph.buffers.head_input.device_ptr_u64().unwrap_or(0),
                graph.buffers.head_input.device_ordinal(),
                graph.buffers.head_output.device_ptr_u64().unwrap_or(0),
                graph.buffers.head_output.device_ordinal(),
                graph.buffers.act_q81_buf[self.blocks.len().saturating_sub(1)]
                    .device_ptr_u64()
                    .unwrap_or(0),
                graph.buffers.act_q81_buf[self.blocks.len().saturating_sub(1)].device_ordinal(),
            );
        }

        Ok(())
    }

    /// M2: interpret the published IR for one decode step, with every node on
    /// the model's own launchers (the compatibility oracle's route).
    fn forward_interpret_ir(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        self.qwen35_interpret_ir(graph, token_id, None)
    }

    /// M6: the same walk, with the IR's RECURRENT nodes dispatched to the
    /// persistent task ring.
    fn forward_interpret_ir_ring(
        &self,
        graph: &mut DecodeGraph,
        token_id: u32,
        ring: &mut grim_backend_rocm::kernels::task_ring::TaskRingContext,
    ) -> Result<()> {
        self.qwen35_interpret_ir(graph, token_id, Some(ring))
    }

    fn forward_capture_m2(&self, graph: &mut DecodeGraph, tokens: [u32; 2]) -> Result<()> {
        if !decode_graph_m2_enabled() {
            return Err(grim_core::error::Error::Unimplemented(
                "GRIM_DECODE_GRAPH_M2=0".into(),
            ));
        }
        let dev = dev_for_qwen35(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_batch_embeddings(&dev, &graph.buffers.token_ids_dev, &tokens)?;
        }
        self.forward_capture(graph, tokens[0])
    }

    fn forward_replay_m2(&self, graph: &mut DecodeGraph, tokens: [u32; 2]) -> Result<()> {
        if !decode_graph_m2_enabled() {
            return Err(grim_core::error::Error::Unimplemented(
                "GRIM_DECODE_GRAPH_M2=0".into(),
            ));
        }
        let dev = dev_for_qwen35(self)?;
        crate::lfm2_graph::write_batch_embeddings(&dev, &graph.buffers.token_ids_dev, &tokens)?;
        self.forward_replay(graph, tokens[0])
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        self.forward_replay_q(graph, token_id, true)
    }

    fn forward_replay_nosync(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        self.forward_replay_q(graph, token_id, false)
    }

    fn attach_decode_graph_arenas(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        buffers: &grim_backend_rocm::DecodeGraphBuffers,
    ) -> Result<()> {
        let caches = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<Qwen35LayerCache>>())
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid Qwen35LayerCache in session".into(),
                )
            })?;

        for (i, cache) in caches.iter_mut().enumerate() {
            if !self.blocks[i].is_full_attention || i >= buffers.k_arena.len() {
                continue;
            }
            let k_rocm = &buffers.k_arena[i];
            let v_rocm = &buffers.v_arena[i];
            let (Some(k_ptr), Some(v_ptr)) = (k_rocm.device_ptr(), v_rocm.device_ptr()) else {
                continue;
            };
            let ord = buffers
                .layer_devices
                .get(i)
                .copied()
                .unwrap_or_else(|| k_rocm.device_ordinal() as usize);

            unsafe {
                cache.k_device = Some(Box::new(grim_backend_rocm::RocmStorageView::from_raw_unowned(
                    k_ptr,
                    k_rocm.bytes(),
                    k_rocm.shape().clone(),
                    k_rocm.dtype(),
                    k_rocm.provenance(),
                    ord,
                )));
                cache.v_device = Some(Box::new(grim_backend_rocm::RocmStorageView::from_raw_unowned(
                    v_ptr,
                    v_rocm.bytes(),
                    v_rocm.shape().clone(),
                    v_rocm.dtype(),
                    v_rocm.provenance(),
                    ord,
                )));
            }
        }
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
        valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        let caches = session
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<Qwen35LayerCache>>())
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid Qwen35LayerCache in session".into(),
                )
            })?;

        if caches.len() != self.blocks.len() {
            return Err(grim_core::error::Error::Session(format!(
                "eager_kv_seed_sources: {} caches != {} blocks",
                caches.len(),
                self.blocks.len()
            )));
        }

        let mut out = Vec::with_capacity(self.blocks.len());
        for (i, cache) in caches.iter().enumerate() {
            if !self.blocks[i].is_full_attention {
                // Non-attention (SSM/recurrent) layer has no dense KV cache arena
                out.push(None);
                continue;
            }

            let (k_st, v_st) = match (cache.k_device.as_deref(), cache.v_device.as_deref()) {
                (Some(k), Some(v)) => (k, v),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: missing device KV arenas in full attention layer".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let (k_rocm, v_rocm) = match (as_rocm(k_st), as_rocm(v_st)) {
                (Ok(k), Ok(v)) => (k, v),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV arenas not ROCm-resident".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            // The eager Qwen35 KV arena is 3-D `[rows, num_kv_heads, head_dim]`,
            // while the decode-graph arena it seeds is 2-D `[rows, nkv*hd]`. Taking
            // `dims().last()` reports `head_dim` (256) rather than the row stride
            // (1024), which aborted graph capture with an arena-width mismatch. The
            // row stride is the product of every dim after the row dim.
            let kv_stride: usize = k_rocm.shape().dims().iter().skip(1).product();
            if kv_stride == 0 {
                if valid_rows > 0 {
                    return Err(grim_core::error::Error::Session(
                        "eager_kv_seed_sources: zero-width KV arena".into(),
                    ));
                }
                out.push(None);
                continue;
            }

            let (k_ptr, v_ptr) = match (k_rocm.device_ptr_u64(), v_rocm.device_ptr_u64()) {
                (Some(k), Some(v)) if k != 0 && v != 0 => (k as *const f32, v as *const f32),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV arenas have no device pointer".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            // int8 eager arenas hand the seeder their scale sidecars so the
            // graph's codes AND scales are copied bit-exact.
            //
            // WhiteCrow arenas are U8 too, but their bf16 scale + u8 zero are
            // INLINE in each 67-byte block — `k_scales_device` is None for
            // them, so treating one as int8 would fail the sidecar lookup
            // above with a misleading "int8 KV arena without a sidecar".
            // Only the formats whose scales ride in a separate per-(row, head)
            // f32 sidecar need one: Int8/Int4/Int2V4. Q8_1, K8V4, WhiteCrow,
            // KVQ and FP4 all carry inline scales.
            let eager_is_i8 = k_rocm.dtype().arith == grim_tensor::ArithType::U8
                && matches!(
                    crate::qwen35::kv_arena_format_qwen(&self.device),
                    grim_backend_rocm::KvArenaFormat::Int8
                        | grim_backend_rocm::KvArenaFormat::Int4
                        | grim_backend_rocm::KvArenaFormat::Int2V4
                );
            let (ksc_ptr, vsc_ptr) = if eager_is_i8 {
                let ks = cache
                    .k_scales_device
                    .as_ref()
                    .and_then(|b| as_rocm(b.as_ref()).ok())
                    .and_then(|s| s.device_ptr_u64())
                    .ok_or_else(|| {
                        grim_core::error::Error::Session(
                            "eager_kv_seed_sources: int8 KV arena without a k scale sidecar".into(),
                        )
                    })?;
                let vs = cache
                    .v_scales_device
                    .as_ref()
                    .and_then(|b| as_rocm(b.as_ref()).ok())
                    .and_then(|s| s.device_ptr_u64())
                    .ok_or_else(|| {
                        grim_core::error::Error::Session(
                            "eager_kv_seed_sources: int8 KV arena without a v scale sidecar".into(),
                        )
                    })?;
                (Some(ks as *const f32), Some(vs as *const f32))
            } else {
                (None, None)
            };

            let dev_ord = match self.blocks[i].device {
                grim_tensor::Device::Rocm(ord) => ord as i32,
                _ => 0,
            };
            out.push(Some(EagerKvSource {
                k_dev: k_ptr,
                v_dev: v_ptr,
                prefill_len: valid_rows,
                kv_stride,
                src_elem_bytes: match k_rocm.dtype().arith {
                    grim_tensor::ArithType::U8 => 1,
                    grim_tensor::ArithType::F16 => 2,
                    _ => 4,
                },
                k_scales_dev: ksc_ptr,
                v_scales_dev: vsc_ptr,
                gdl_state: None,
                device_ordinal: dev_ord,
                _anchor: std::marker::PhantomData,
            }));
        }

        Ok(out)
    }

    fn eager_kda_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
    ) -> Result<Vec<Option<EagerKdaSource<'a>>>> {
        let caches = match session
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<Qwen35LayerCache>>())
        {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let mut out = Vec::with_capacity(caches.len());
        for (i, cache) in caches.iter().enumerate() {
            if self
                .blocks
                .get(i)
                .map(|b| b.is_full_attention)
                .unwrap_or(true)
            {
                out.push(None);
                continue;
            }
            let ssm_ptr = cache
                .ssm_state_dev
                .as_ref()
                .and_then(|s| as_rocm(s.as_ref()).ok())
                .and_then(|r| r.device_ptr_u64())
                .map(|p| p as *const f32);

            match ssm_ptr {
                Some(ptr) => out.push(Some(EagerKdaSource {
                    kda_state: ptr,
                    _anchor: std::marker::PhantomData,
                })),
                None => out.push(None),
            }
        }
        Ok(out)
    }

    fn eager_conv_seed_rings<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
    ) -> Result<Vec<Option<ConvRingSeed<'a>>>> {
        let caches = match session
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<Qwen35LayerCache>>())
        {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let mut out = Vec::with_capacity(caches.len());
        let kc = self.cfg.ssm_d_conv.saturating_sub(1);
        let kda_conv = (self.cfg.ssm_dt_rank + 2 * self.cfg.ssm_n_group) * self.cfg.ssm_d_state;

        for (i, cache) in caches.iter().enumerate() {
            if self
                .blocks
                .get(i)
                .map(|b| b.is_full_attention)
                .unwrap_or(true)
            {
                out.push(None);
                continue;
            }
            if cache.conv_state.is_empty() || kc == 0 || kda_conv == 0 {
                out.push(None);
                continue;
            }
            out.push(Some(ConvRingSeed {
                host: &cache.conv_state,
                h_dim: kda_conv,
                kc,
                _anchor: std::marker::PhantomData,
            }));
        }
        Ok(out)
    }

    /// KDA-fix: when the eager prefill ran the D2D conv (the default), the
    /// LIVE conv ring is `conv_state_dev`; the host `conv_state` mirror is
    /// never written on that path, so seeding the graph from the mirror
    /// replays every recurrent layer against zeros. Prefer the device ring
    /// whenever it exists; the host-ring seed stays as the fallback for the
    /// host-prefill path.
    fn eager_conv_device_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
    ) -> Result<Vec<Option<ConvDeviceSeed<'a>>>> {
        let caches = match session
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<Qwen35LayerCache>>())
        {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let mut out = Vec::with_capacity(caches.len());
        for (i, cache) in caches.iter().enumerate() {
            if self
                .blocks
                .get(i)
                .map(|b| b.is_full_attention)
                .unwrap_or(true)
            {
                out.push(None);
                continue;
            }
            // WI-2: use the TRAIT device_ptr (works for RocmStorage AND View);
            // as_rocm (downcast) fails on a View -> seed skipped -> sc_state zero.
            let ring_ptr = cache
                .conv_state_dev
                .as_ref()
                .and_then(|s| s.device_ptr())
                .map(|p| p as *const f32);
            match ring_ptr {
                Some(ptr) => out.push(Some(ConvDeviceSeed {
                    dev_ring: ptr,
                    _anchor: std::marker::PhantomData,
                })),
                None => out.push(None),
            }
        }
        Ok(out)
    }
}

// ─── Gemma2 Block Graph Forward ───────────────────────────────────────────

fn dev_for_gemma2(gemma: &Gemma2) -> Result<Arc<Dev>> {
    match &gemma.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl Gemma2Block {
    /// Enqueue all kernels for this Gemma2 block into the decode graph bracket.
    pub fn forward_graph(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
    ) -> Result<()> {
        let batch = buffers.batch.max(1);
        let act = &buffers.act_q81_buf[layer_idx];

        // 1. input_layernorm into norm_buf
        let h_shape = buffers.layer_input[layer_idx].shape().clone();
        dev.rms_norm_into(
            &buffers.layer_input[layer_idx],
            &**self.input_layernorm.weight.storage(),
            self.input_layernorm.eps,
            &buffers.norm_buf[layer_idx],
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;
        let normed: &Storage = &buffers.norm_buf[layer_idx];

        // 2. QKV projections
        linear_into(
            dev,
            normed,
            self.wq.weight(),
            &buffers.q_buf[layer_idx],
            act,
        )?;
        linear_into(
            dev,
            normed,
            self.wk.weight(),
            &buffers.k_buf[layer_idx],
            act,
        )?;
        linear_into(
            dev,
            normed,
            self.wv.weight(),
            &buffers.v_buf[layer_idx],
            act,
        )?;

        // 3. RoPE in-place using device position base (`pos_dev`)
        let hd = self.head_dim;
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;
        let steps = 1usize;
        let rope_cfg = RopeConfig::new(hd, self.rope.config.base);

        let q3 = Shape::new(vec![batch, nh * steps, hd]);
        dev.rope_dev_base_into(
            &buffers.q_buf[layer_idx],
            &buffers.pos_dev,
            &buffers.q_buf[layer_idx],
            &rope_cfg,
            &q3,
            nh,
            steps,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        let k3 = Shape::new(vec![batch, nkv * steps, hd]);
        dev.rope_dev_base_into(
            &buffers.k_buf[layer_idx],
            &buffers.pos_dev,
            &buffers.k_buf[layer_idx],
            &rope_cfg,
            &k3,
            nkv,
            steps,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        // 4. KV append to arenas
        let kv_stride = nkv * hd;
        let arena_slot_stride = buffers.max_ctx * kv_stride;
        let max_ctx = buffers.max_ctx;
        // Phase 3: bounds-check the RING row, not the absolute pos. With a
        // capped arena `current_pos` outgrows `max_ctx` by design once the
        // ring wraps; rejecting it would drop capture to eager exactly when
        // eviction is carrying the load.
        grim_backend_rocm::launch_qkv_gemv_ring(
            &buffers.k_arena[layer_idx],
            buffers.current_pos,
            max_ctx,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
        grim_backend_rocm::launch_attention_ring(
            &buffers.k_arena[layer_idx],
            buffers.current_pos,
            max_ctx,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

        grim_backend_rocm::launch_kv_append_batch(
            dev,
            &buffers.k_arena[layer_idx],
            &buffers.k_buf[layer_idx],
            &buffers.pos_dev,
            kv_stride,
            steps,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

        grim_backend_rocm::launch_kv_append_batch(
            dev,
            &buffers.v_arena[layer_idx],
            &buffers.v_buf[layer_idx],
            &buffers.pos_dev,
            kv_stride,
            steps,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;

        // Bump pos_dev
        grim_backend_rocm::launch_bump_i32_slots(dev, &buffers.pos_dev, steps, batch)
            .map_err(|e| grim_core::error::Error::Backend(format!("bump: {e}")))?;

        // 6. Output projection (wo)
        linear_into(
            dev,
            &buffers.attn_out_buf[layer_idx],
            self.wo.weight(),
            &buffers.norm_buf[layer_idx],
            act,
        )?;

        // 7. post_attention_layernorm on wo output
        dev.rms_norm_into(
            &buffers.norm_buf[layer_idx],
            &**self.post_attention_layernorm.weight.storage(),
            self.post_attention_layernorm.eps,
            &buffers.norm_buf[layer_idx],
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        // 8. Residual 1 add: layer_input + post_attn -> layer_output
        add_graph(
            &buffers.layer_input[layer_idx],
            &buffers.norm_buf[layer_idx],
            &buffers.layer_output[layer_idx],
            dev,
        )?;

        // 9. pre_feedforward_layernorm into norm_buf
        dev.rms_norm_into(
            &buffers.layer_output[layer_idx],
            &**self.pre_feedforward_layernorm.weight.storage(),
            self.pre_feedforward_layernorm.eps,
            &buffers.norm_buf[layer_idx],
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;
        let normed_ffn: &Storage = &buffers.norm_buf[layer_idx];

        // 10. Gemma2 MLP: gate_proj, up_proj, gelu_tanh_mul_into, down_proj
        linear_into(
            dev,
            normed_ffn,
            self.mlp.gate_proj.weight(),
            &buffers.gate_buf[layer_idx],
            act,
        )?;
        linear_into(
            dev,
            normed_ffn,
            self.mlp.up_proj.weight(),
            &buffers.up_buf[layer_idx],
            act,
        )?;

        dev.gelu_tanh_mul_into(
            &buffers.gate_buf[layer_idx],
            &buffers.up_buf[layer_idx],
            &buffers.activated_buf[layer_idx],
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            dev,
            &buffers.activated_buf[layer_idx],
            self.mlp.down_proj.weight(),
            &buffers.norm_buf[layer_idx],
            act,
        )?;

        // 11. post_feedforward_layernorm on mlp_out
        dev.rms_norm_into(
            &buffers.norm_buf[layer_idx],
            &**self.post_feedforward_layernorm.weight.storage(),
            self.post_feedforward_layernorm.eps,
            &buffers.norm_buf[layer_idx],
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        // 12. Residual 2 add: layer_output + post_ffn -> layer_output
        add_graph(
            &buffers.layer_output[layer_idx],
            &buffers.norm_buf[layer_idx],
            &buffers.layer_output[layer_idx],
            dev,
        )?;

        // Publish to next layer or head_input
        let n_layers = buffers.layer_input.len();
        let dst: &Storage = if layer_idx + 1 < n_layers {
            &buffers.layer_input[layer_idx + 1]
        } else {
            &buffers.head_input
        };
        publish_into(dev, dst, &buffers.layer_output[layer_idx])?;
        Ok(())
    }
}

// ─── DecodeGraphModel implementation for Gemma2 ───────────────────────────

impl DecodeGraphModel for Gemma2 {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_gemma2(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_attention_heads;

        let buffers = DecodeGraphBuffers::allocate(
            &dev,
            self.layers.len(),
            hidden,
            // Non-hybrid call site: the branch width IS n_q here, so
            // behaviour is unchanged for it.
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            0,
            0,
            0,
            0,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_gemma2(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        // Embedding gather
        let w = dst_downcast(self.tok_embeddings.weight().storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        // Forward all layers
        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward_graph(i, &graph.buffers, &dev)?;
        }

        // Final norm + output head
        let h_shape = graph.buffers.head_input.shape().clone();
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        // Optional final logit softcapping inside device graph
        if let Some(cap) = self.cfg.final_logit_softcapping {
            dev.tanh_softcap_into(&*graph.buffers.head_output, cap, &graph.buffers.head_output)
                .map_err(grim_core::error::Error::Tensor)?;
        }

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_gemma2(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        // Gemma2 currently uses a stateless session or eager KV cache;
        // returns None for each layer so graph seeding succeeds cleanly.
        Ok((0..self.layers.len()).map(|_| None).collect())
    }
}

// ─── Chameleon Block Graph Forward ────────────────────────────────────────

impl ChameleonBlock {
    /// Enqueue all kernels for this Chameleon block into the decode graph bracket.
    /// Mirrors the eager forward: pre-RMSNorm → fused/split QKV → per-head
    /// Q/K LayerNorm (swin_norm) → RoPE → KV append → GQA → wo → SwiGLU FFN.
    pub fn forward_graph(
        &self,
        layer_idx: usize,
        buffers: &DecodeGraphBuffers,
        dev: &Dev,
    ) -> Result<()> {
        let batch = buffers.batch.max(1);
        let act = &buffers.act_q81_buf[layer_idx];

        // 1. Pre-attention RMSNorm into norm_buf
        let h_shape = buffers.layer_input[layer_idx].shape().clone();
        let hidden = h_shape.dims().last().copied().unwrap_or(0);
        // Task 2.6: fuse the q8_1 quantize into the norm launch when any
        // qkv consumer needs q8_1 — one dual-output kernel replaces
        // norm + first quantize. Byte-identity to the split path is pinned
        // by rmsnorm_quant_parity::rmsnorm_quant_q81_dual_parity.
        // m == 1 only: the dual kernel is decode-shaped (single row).
        let fuse_norm_quant = batch == 1
            && !matches!(
                std::env::var("GRIM_FUSE_NORM_QUANT").as_deref(),
                Ok("0" | "false" | "off")
            )
            && (|| {
                // Exact same predicate the linears will apply later: fuse
                // iff ANY of q/k/v consumes q8_1 (non-q81 consumers ignore
                // the ready flag, so over-fusing is safe, under-fusing
                // merely skips the win).
                for t in [self.wq.weight(), self.wk.weight(), self.wv.weight()] {
                    let w = match rocm_storage(t) {
                        Ok(w) => w,
                        Err(_) => return false,
                    };
                    let n = t.shape().dims().first().copied().unwrap_or(0);
                    if dev.linear_decode_quant_kind(w, 1, n, hidden).0 {
                        return true;
                    }
                }
                false
            })();
        if fuse_norm_quant {
            let norm_w = dst_downcast(self.attn_norm.weight.storage().as_ref())?;
            dev.launch_rms_norm_quant_q81_dual(
                dst_downcast(&buffers.layer_input[layer_idx])?,
                norm_w,
                &buffers.norm_buf[layer_idx],
                act,
                hidden,
                self.attn_norm.eps,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("fused norm+q81: {e}")))?;
        } else {
            dev.rms_norm_into(
                &buffers.layer_input[layer_idx],
                &**self.attn_norm.weight.storage(),
                self.attn_norm.eps,
                &buffers.norm_buf[layer_idx],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }
        let normed: &Storage = &buffers.norm_buf[layer_idx];

        let hd = self.head_dim;
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;

        // 2. Q/K/V projections (fused Q8_0 dot4 when available, else 3 GEMVs)
        if let Some(fused) = self
            .wqkv_q80_fused
            .as_ref()
            .filter(|f| dot_fused_ok(dev, f.hidden))
        {
            let norm_rocm = dst_downcast(normed)?;
            let m = batch;
            // Task 2.6: when the dual norm kernel already filled `act`,
            // this quantize is redundant — skip it.
            if !fuse_norm_quant {
                dev.launch_quantize_q8_1(norm_rocm, act, m, fused.hidden)
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("chameleon qkv quant: {e}"))
                    })?;
            }
            dev.launch_fused_qkv_dot4_into(
                act,
                &fused.storage,
                &buffers.fused_qkv_out[layer_idx],
                fused.n_q,
                fused.n_k,
                fused.hidden,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("chameleon fused qkv: {e}")))?;

            let staged: &Storage = &buffers.fused_qkv_out[layer_idx];
            dev.copy_slice_into(&buffers.q_buf[layer_idx], staged, 0, fused.n_q)
                .map_err(grim_core::error::Error::Tensor)?;
            dev.copy_slice_range(&buffers.k_buf[layer_idx], 0, staged, fused.n_q, fused.n_k)
                .map_err(grim_core::error::Error::Tensor)?;
            dev.copy_slice_range(
                &buffers.v_buf[layer_idx],
                0,
                staged,
                fused.n_q + fused.n_k,
                fused.n_v,
            )
            .map_err(grim_core::error::Error::Tensor)?;
        } else if fuse_norm_quant {
            // Task 2.6: `act` already holds q8_1(normed); q81-consuming
            // linears skip their own quantize (others ignore the flag).
            linear_into_named_ready(
                dev, normed, self.wq.weight(), &buffers.q_buf[layer_idx], act, "attn_q", layer_idx, true,
            )?;
            linear_into_named_ready(
                dev, normed, self.wk.weight(), &buffers.k_buf[layer_idx], act, "attn_k", layer_idx, true,
            )?;
            linear_into_named_ready(
                dev, normed, self.wv.weight(), &buffers.v_buf[layer_idx], act, "attn_v", layer_idx, true,
            )?;
        } else {
            linear_into(
                dev,
                normed,
                self.wq.weight(),
                &buffers.q_buf[layer_idx],
                act,
            )?;
            linear_into(
                dev,
                normed,
                self.wk.weight(),
                &buffers.k_buf[layer_idx],
                act,
            )?;
            linear_into(
                dev,
                normed,
                self.wv.weight(),
                &buffers.v_buf[layer_idx],
                act,
            )?;
        }

        // 3. Per-head Q/K LayerNorm (swin_norm) — mean/variance, NOT RMS.
        // Eager applies these over [seq*heads, head_dim]; seq == 1 in decode.
        if let Some(qn) = &self.q_norm {
            let qn_shape = Shape::new(vec![batch * nh, hd]);
            let qn_bias = qn.bias.as_ref().map(|b| b.storage().as_ref() as &Storage);
            dev.layer_norm_into(
                &buffers.q_buf[layer_idx],
                &**qn.weight.storage(),
                qn_bias,
                qn.eps,
                &buffers.q_buf[layer_idx],
                &qn_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }
        if let Some(kn) = &self.k_norm {
            let kn_shape = Shape::new(vec![batch * nkv, hd]);
            let kn_bias = kn.bias.as_ref().map(|b| b.storage().as_ref() as &Storage);
            dev.layer_norm_into(
                &buffers.k_buf[layer_idx],
                &**kn.weight.storage(),
                kn_bias,
                kn.eps,
                &buffers.k_buf[layer_idx],
                &kn_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }

        // 4. RoPE
        let steps = 1usize;
        let rope_cfg = self.rope.config.clone();
        let q3 = Shape::new(vec![batch, nh * steps, hd]);
        dev.rope_dev_base_into(
            &buffers.q_buf[layer_idx],
            &buffers.pos_dev,
            &buffers.q_buf[layer_idx],
            &rope_cfg,
            &q3,
            nh,
            steps,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        let k3 = Shape::new(vec![batch, nkv * steps, hd]);
        dev.rope_dev_base_into(
            &buffers.k_buf[layer_idx],
            &buffers.pos_dev,
            &buffers.k_buf[layer_idx],
            &rope_cfg,
            &k3,
            nkv,
            steps,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        // 5. KV append to arenas
        let kv_stride = nkv * hd;
        let arena_slot_stride = buffers.max_ctx * kv_stride;
        let max_ctx = buffers.max_ctx;
        // Phase 3: bounds-check the RING row, not the absolute pos. With a
        // capped arena `current_pos` outgrows `max_ctx` by design once the
        // ring wraps; rejecting it would drop capture to eager exactly when
        // eviction is carrying the load.
        grim_backend_rocm::launch_qkv_gemv_ring(
            &buffers.k_arena[layer_idx],
            buffers.current_pos,
            max_ctx,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
        grim_backend_rocm::launch_attention_ring(
            &buffers.k_arena[layer_idx],
            buffers.current_pos,
            max_ctx,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

        grim_backend_rocm::launch_kv_append_batch(
            dev,
            &buffers.k_arena[layer_idx],
            &buffers.k_buf[layer_idx],
            &buffers.pos_dev,
            kv_stride,
            steps,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

        grim_backend_rocm::launch_kv_append_batch(
            dev,
            &buffers.v_arena[layer_idx],
            &buffers.v_buf[layer_idx],
            &buffers.pos_dev,
            kv_stride,
            steps,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;

        // 6. Attention kernel
        grim_backend_rocm::launch_qkv_attention_dev_batch(
            dev,
            &buffers.q_buf[layer_idx],
            &buffers.k_arena[layer_idx],
            &buffers.v_arena[layer_idx],
            &buffers.attn_out_buf[layer_idx],
            &buffers.attn_max_buf[layer_idx],
            &buffers.attn_sum_buf[layer_idx],
            &buffers.pos_dev,
            nh as u32,
            nkv as u32,
            hd as u32,
            steps as u32,
            steps as u32,
            1.0 / (hd as f32).sqrt(),
            0,
            0.0,
            &buffers.attn_dummy,
            0,
            0,
            &buffers.attn_dummy,
            0,
            batch,
            arena_slot_stride,
            buffers.kv_ring,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention: {e}")))?;

        // Bump pos_dev
        grim_backend_rocm::launch_bump_i32_slots(dev, &buffers.pos_dev, steps, batch)
            .map_err(|e| grim_core::error::Error::Backend(format!("bump: {e}")))?;

        // 7. Output projection (wo)
        linear_into(
            dev,
            &buffers.attn_out_buf[layer_idx],
            self.wo.weight(),
            &buffers.norm_buf[layer_idx],
            act,
        )?;

        // Residual 1 add: layer_input + branch_proj -> layer_output
        add_graph(
            &buffers.layer_input[layer_idx],
            &buffers.norm_buf[layer_idx],
            &buffers.layer_output[layer_idx],
            dev,
        )?;

        // 8. FFN sublayer (pre-RMSNorm → SwiGLU)
        let ffn_shape = buffers.layer_output[layer_idx].shape().clone();
        dev.rms_norm_into(
            &buffers.layer_output[layer_idx],
            &**self.ffn_norm.weight.storage(),
            self.ffn_norm.eps,
            &buffers.norm_buf[layer_idx],
            &ffn_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;
        let normed_ffn: &Storage = &buffers.norm_buf[layer_idx];

        linear_into(
            dev,
            normed_ffn,
            self.w_gate.weight(),
            &buffers.gate_buf[layer_idx],
            act,
        )?;
        linear_into(
            dev,
            normed_ffn,
            self.w_up.weight(),
            &buffers.up_buf[layer_idx],
            act,
        )?;

        dev.silu_mul_into(
            &buffers.gate_buf[layer_idx],
            &buffers.up_buf[layer_idx],
            &buffers.activated_buf[layer_idx],
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            dev,
            &buffers.activated_buf[layer_idx],
            self.w_down.weight(),
            &buffers.norm_buf[layer_idx],
            act,
        )?;

        // Residual 2 add: layer_output + ffn_out -> layer_output
        add_graph(
            &buffers.layer_output[layer_idx],
            &buffers.norm_buf[layer_idx],
            &buffers.layer_output[layer_idx],
            dev,
        )?;

        // Publish to next layer or head_input
        let n_layers = buffers.layer_input.len();
        let dst: &Storage = if layer_idx + 1 < n_layers {
            &buffers.layer_input[layer_idx + 1]
        } else {
            &buffers.head_input
        };
        publish_into(dev, dst, &buffers.layer_output[layer_idx])?;
        Ok(())
    }
}

// ─── Thin Llama-family wrappers: decode-graph delegation (who-dat: graph coverage) ───

/// Every thin wrapper that renames a `Llama` (`pub inner: Llama`) inherits
/// decode-graph capture/replay/seeding verbatim. Capture, replay, and KV
/// seeding all read the inner `Llama`'s weights and the shared
/// `LlamaLayerCache` session state, so delegation is behavior-identical.
macro_rules! impl_llama_wrapper_graph {
    ($($module:ident :: $name:ident),+ $(,)?) => {
        $(
            impl DecodeGraphModel for crate::$module::$name {
                fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
                    self.inner.get_or_create_decode_graph(max_ctx, batch)
                }
                fn prewarm_lane_weights(&self) -> Result<()> {
                    self.inner.prewarm_lane_weights()
                }
                fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
                    self.inner.forward_capture(graph, token_id)
                }
                fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
                    self.inner.forward_replay(graph, token_id)
                }
                fn forward_interpret_ir(
                    &self,
                    graph: &mut DecodeGraph,
                    token_id: u32,
                ) -> Result<()> {
                    self.inner.forward_interpret_ir(graph, token_id)
                }
                fn forward_interpret_ir_ring(
                    &self,
                    graph: &mut DecodeGraph,
                    token_id: u32,
                    ring: &mut grim_backend_rocm::kernels::task_ring::TaskRingContext,
                ) -> Result<()> {
                    self.inner.forward_interpret_ir_ring(graph, token_id, ring)
                }
                fn eager_conv_seed_rings<'a>(
                    &self,
                    session: &'a dyn grim_core::session::SessionT,
                ) -> Result<Vec<Option<ConvRingSeed<'a>>>> {
                    self.inner.eager_conv_seed_rings(session)
                }
                fn eager_kv_seed_sources<'a>(
                    &self,
                    session: &'a dyn grim_core::session::SessionT,
                    valid_rows: u32,
                ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
                    self.inner.eager_kv_seed_sources(session, valid_rows)
                }
            }
        )+
    };
}

impl_llama_wrapper_graph!(
    afmoe::AfMoe,
    arcee::Arcee,
    apertus::Apertus,
    arctic::Arctic,
    codeshell::Codeshell,
    gemma4_assistant::Gemma4Assistant,
    cohere2moe::Cohere2Moe,
    internlm2::InternLm2,
    lladamoe::LladaMoe,
    minimax_m2::MiniMaxM2,
    nemotron::Nemotron,
    bailingmoe2::BailingMoe2,
    ernie45::Ernie45,
    plamo2::Plamo2,
    granite::Granite,
    gemma_embedding::GemmaEmbedding,
    exaone4::Exaone4,
    qwen3next::Qwen3Next,
    jais::Jais,
    granite_moe::GraniteMoe,
    cohere2::Cohere2,
    grok::Grok,
    bitnet::BitNet,
    deci::Deci,
    dflash::DFlash,
    jais2::Jais2,
    llada::Llada,
    bailingmoe::BailingMoe,
    exaone_moe::ExaoneMoe,
    llama4::Llama4,
    dots1::Dots1,
    olmo::Olmo,
    mistral3::Mistral3,
    exaone::Exaone,
    plm::Plm,
    glm4::Glm4,
    olmoe::Olmoe,
    deepseek2ocr::DeepSeek2Ocr,
    olmo2::Olmo2,
    openai_moe::OpenAiMoe,
    ernie4_5_moe::Ernie45Moe,
    plamo3::Plamo3,
    qwen2moe::Qwen2Moe,
    starcoder2::Starcoder2,
    qwen3::Qwen3,
    stablelm::StableLm,
    qwen::Qwen,
    gptneox::GptNeoX,
    starcoder::Starcoder,
    glmdsa::GlmDsa,
    maincoder::MainCoder,
    hunyuan_moe::HunyuanMoe,
    kimi_linear::KimiLinear,
    laguna::Laguna,
    maple::Maple,
    mimo2::Mimo2,
    mpt::Mpt,
    grovemoe::GroveMoe,
    mellum::Mellum,
    orion::Orion,
    openelm::OpenElm,
    seed_oss::SeedOss,
    pangu_embed::PanguEmbed,
    phi2::Phi2,
    talkie::Talkie,
    rnd1::Rnd1,
    refact::Refact,
    qwen3moe::Qwen3Moe,
    smallthinker::SmallThinker,
    smollm2::SmolLm2,
    glm4moe::Glm4Moe,
    step35::Step35,
);

/// Downcast an opaque model handle to whichever thin Llama wrapper it is,
/// viewed as its decode-graph capability. One arm in the decode loop covers
/// every wrapper above.
pub fn llama_wrapper_graph_model(model: &dyn std::any::Any) -> Option<&dyn DecodeGraphModel> {
    macro_rules! try_wrapper {
        ($($module:ident :: $name:ident),+ $(,)?) => {
            $(
                if let Some(m) = model.downcast_ref::<crate::$module::$name>() {
                    return Some(m);
                }
            )+
        };
    }
    try_wrapper!(
        afmoe::AfMoe,
        arcee::Arcee,
        apertus::Apertus,
        arctic::Arctic,
        codeshell::Codeshell,
        gemma4_assistant::Gemma4Assistant,
        cohere2moe::Cohere2Moe,
        internlm2::InternLm2,
        lladamoe::LladaMoe,
        minimax_m2::MiniMaxM2,
        nemotron::Nemotron,
        bailingmoe2::BailingMoe2,
        ernie45::Ernie45,
        plamo2::Plamo2,
        granite::Granite,
        gemma_embedding::GemmaEmbedding,
        exaone4::Exaone4,
        qwen3next::Qwen3Next,
        jais::Jais,
        granite_moe::GraniteMoe,
        cohere2::Cohere2,
        grok::Grok,
        bitnet::BitNet,
        deci::Deci,
        dflash::DFlash,
        jais2::Jais2,
        llada::Llada,
        bailingmoe::BailingMoe,
        exaone_moe::ExaoneMoe,
        llama4::Llama4,
        dots1::Dots1,
        olmo::Olmo,
        mistral3::Mistral3,
        exaone::Exaone,
        plm::Plm,
        glm4::Glm4,
        olmoe::Olmoe,
        deepseek2ocr::DeepSeek2Ocr,
        olmo2::Olmo2,
        openai_moe::OpenAiMoe,
        ernie4_5_moe::Ernie45Moe,
        plamo3::Plamo3,
        qwen2moe::Qwen2Moe,
        starcoder2::Starcoder2,
        qwen3::Qwen3,
        stablelm::StableLm,
        qwen::Qwen,
        gptneox::GptNeoX,
        starcoder::Starcoder,
        glmdsa::GlmDsa,
        maincoder::MainCoder,
        hunyuan_moe::HunyuanMoe,
        kimi_linear::KimiLinear,
        laguna::Laguna,
        maple::Maple,
        mimo2::Mimo2,
        mpt::Mpt,
        grovemoe::GroveMoe,
        mellum::Mellum,
        orion::Orion,
        openelm::OpenElm,
        seed_oss::SeedOss,
        pangu_embed::PanguEmbed,
        phi2::Phi2,
        talkie::Talkie,
        rnd1::Rnd1,
        refact::Refact,
        qwen3moe::Qwen3Moe,
        smallthinker::SmallThinker,
        smollm2::SmolLm2,
        glm4moe::Glm4Moe,
        step35::Step35,
    );
    None
}

// ─── DecodeGraphModel implementation for MiniMaxM3 ────────────────────────

fn dev_for_minimax_m3(m: &MiniMaxM3) -> Result<Arc<Dev>> {
    match &m.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl DecodeGraphModel for MiniMaxM3 {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_minimax_m3(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_attention_heads;

        let buffers = DecodeGraphBuffers::allocate(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.num_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_minimax_m3(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        let hd = self.cfg.head_dim;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let h_shape = Shape::new(vec![batch, hidden]);

        for (i, layer) in self.layers.iter().enumerate() {
            let act = &graph.buffers.act_q81_buf[i];

            // 1. Attention pre-norm
            dev.rms_norm_into(
                &graph.buffers.layer_input[i],
                &**layer.input_layernorm.weight.storage(),
                layer.input_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed: &Storage = &graph.buffers.norm_buf[i];

            // 2. QKV projections
            linear_into(
                &dev,
                normed,
                layer.wq.weight(),
                &graph.buffers.q_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wk.weight(),
                &graph.buffers.k_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wv.weight(),
                &graph.buffers.v_buf[i],
                act,
            )?;

            // 3. RoPE
            let steps = 1usize;
            let rope_cfg = layer.rope.config.clone();
            let q3 = Shape::new(vec![batch, nh * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.q_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.q_buf[i],
                &rope_cfg,
                &q3,
                nh,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let k3 = Shape::new(vec![batch, nkv * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.k_buf[i],
                &rope_cfg,
                &k3,
                nkv,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            // 4. KV append & attention
            let kv_stride = nkv * hd;
            let arena_slot_stride = graph.buffers.max_ctx * kv_stride;
            let max_ctx = graph.buffers.max_ctx;
            launch_qkv_gemv(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
            launch_attention(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.k_arena[i],
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.v_arena[i],
                &graph.buffers.v_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;

            grim_backend_rocm::launch_qkv_attention_dev_batch(
                &dev,
                &graph.buffers.q_buf[i],
                &graph.buffers.k_arena[i],
                &graph.buffers.v_arena[i],
                &graph.buffers.attn_out_buf[i],
                &graph.buffers.attn_max_buf[i],
                &graph.buffers.attn_sum_buf[i],
                &graph.buffers.pos_dev,
                nh as u32,
                nkv as u32,
                hd as u32,
                steps as u32,
                steps as u32,
                1.0 / (hd as f32).sqrt(),
                0,
                0.0,
                &graph.buffers.attn_dummy,
                0,
                0,
                &graph.buffers.attn_dummy,
                0,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention: {e}")))?;

            grim_backend_rocm::launch_bump_i32_slots(&dev, &graph.buffers.pos_dev, steps, batch)
                .map_err(|e| grim_core::error::Error::Backend(format!("bump: {e}")))?;

            linear_into(
                &dev,
                &graph.buffers.attn_out_buf[i],
                layer.wo.weight(),
                &graph.buffers.norm_buf[i],
                act,
            )?;
            add_graph(
                &graph.buffers.layer_input[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // 5. Post-attention RMSNorm -> MoE FFN
            dev.rms_norm_into(
                &graph.buffers.layer_output[i],
                &**layer.post_attention_layernorm.weight.storage(),
                layer.post_attention_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed_moe: &Storage = &graph.buffers.norm_buf[i];

            // 6. MoE Gate + top-k route (mode 3 renorm)
            linear_into(
                &dev,
                normed_moe,
                layer.block_sparse_moe.gate.weight(),
                &graph.buffers.moe_gate_logits[i],
                act,
            )?;
            let num_exp = self.cfg.num_experts;
            let top_k = self.cfg.num_experts_per_tok.min(num_exp);
            dev.moe_route_topk_on_device(
                &graph.buffers.moe_gate_logits[i],
                None,
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch,
                num_exp,
                top_k,
                3,     // mode 3: softmax renormalized over top-k,
                false, // softmax mode already normalizes
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe route: {e}")))?;

            // 7. Resident grouped dispatch
            let experts = layer
                .block_sparse_moe
                .experts
                .iter()
                .map(|e| crate::shared_moe::MoeExpert {
                    gate: e.w1.clone(),
                    up: e.w3.clone(),
                    down: e.w2.clone(),
                })
                .collect::<Vec<_>>();

            let (_, _, _, gate_buf, up_buf, down_buf) = crate::shared_moe::ensure_charon_scratch(
                dev.ordinal(),
                batch,
                top_k,
                &experts,
                &layer.block_sparse_moe.charon_cache,
            )?;

            let norm_rocm = dst_downcast(normed_moe)?;
            dev.moe_fused_dispatch_resident_routing_into(
                norm_rocm,
                gate_buf.as_ref(),
                up_buf.as_ref(),
                down_buf.as_ref(),
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch * top_k,
                &graph.buffers.moe_out[i],
                hidden,
                self.cfg.intermediate_size,
                1.0,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe dispatch: {e}")))?;

            let n_layers = graph.buffers.layer_input.len();
            let residual_dst: &Storage = if i + 1 < n_layers {
                &graph.buffers.layer_input[i + 1]
            } else {
                &graph.buffers.head_input
            };

            add_graph(
                &graph.buffers.layer_output[i],
                &graph.buffers.moe_out[i],
                dst_downcast(residual_dst)?,
                &dev,
            )?;
        }

        // Final RMSNorm + LM head
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_minimax_m3(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
        valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        let caches = session
            .model_state()
            .and_then(|s| {
                s.downcast_ref::<Vec<Option<(grim_tensor::Tensor, grim_tensor::Tensor)>>>()
            })
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid MiniMaxM3 KV cache in session".into(),
                )
            })?;

        if caches.len() != self.layers.len() {
            return Err(grim_core::error::Error::Session(format!(
                "eager_kv_seed_sources: {} caches != {} layers",
                caches.len(),
                self.layers.len()
            )));
        }

        let mut out = Vec::with_capacity(self.layers.len());
        for cache in caches.iter() {
            let (k_st, v_st) = match cache {
                Some((k, v)) => (k, v),
                None => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: missing layer cache".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let (k_rocm, v_rocm) = match (
                as_rocm(k_st.storage().as_ref()),
                as_rocm(v_st.storage().as_ref()),
            ) {
                (Ok(k), Ok(v)) => (k, v),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV caches not ROCm-resident".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let kv_stride = k_rocm.shape().dims().last().copied().unwrap_or(0);
            if kv_stride == 0 {
                if valid_rows > 0 {
                    return Err(grim_core::error::Error::Session(
                        "eager_kv_seed_sources: zero-width KV cache".into(),
                    ));
                }
                out.push(None);
                continue;
            }

            let (k_ptr, v_ptr) = match (k_rocm.device_ptr_u64(), v_rocm.device_ptr_u64()) {
                (Some(k), Some(v)) if k != 0 && v != 0 => (k as *const f32, v as *const f32),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV caches have no device pointer".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            out.push(Some(EagerKvSource {
                k_dev: k_ptr,
                v_dev: v_ptr,
                prefill_len: valid_rows,
                kv_stride,
                src_elem_bytes: if k_rocm.dtype().arith == grim_tensor::ArithType::F16 {
                    2
                } else {
                    4
                },
                k_scales_dev: None,
                v_scales_dev: None,
                gdl_state: None,
                device_ordinal: 0,
                _anchor: std::marker::PhantomData,
            }));
        }

        Ok(out)
    }
}

// ─── DecodeGraphModel implementation for Glm4MoeLite ──────────────────────

fn dev_for_glm4_moe_lite(m: &Glm4MoeLite) -> Result<Arc<Dev>> {
    match &m.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}


/// Carve-arena size for one captured decode step (per-op launcher outputs,
/// pooled block states/messages, hidden states). Carve offsets reset per step
/// so this is a high-water bound; 384 MiB covers the widest observed
/// single-GPU pass. `GRIM_INKLING2_SCRATCH_MB` can lower it (e.g. 256) when
/// attach-time free VRAM is tight — an undersized arena resurfaces as a
/// mid-capture hipMalloc (capture error 901), not a silent failure.
pub(crate) fn inkling2_step_scratch_bytes() -> usize {
    std::env::var("GRIM_INKLING2_SCRATCH_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb.max(64) * 1024 * 1024)
        .unwrap_or(384 * 1024 * 1024)
}

impl DecodeGraphModel for crate::inkling2_loop::Inkling2Loop {
    fn dbg_clear_graph_bank(&self, ord: usize) -> Result<()> {
        self.inkling2_clear_dbg(ord).map_err(Into::into)
    }

    fn dbg_read_graph_bank(&self, ord: usize) -> Option<Vec<f32>> {
        self.inkling2_read_dbg(ord)
    }
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend("decode graph disabled by env".into()));
        }
        let ord = self
            .capture_preconditions()
            .map_err(|e| e)?;
        let dev = grim_backend_rocm::RocmDevice::shared(ord);
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let inter = self.cfg.moe_intermediate_size;
        let vocab = self.cfg.unpadded_vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_attention_heads;
        // One buffer set per (layer, pass) application slot; KV arenas are NOT
        // used (the model keeps its own Inkling2GpuKvArena buffers).
        let apps = self.total_slots();

        // Qwen35-style segment placement: one device per application slot.
        let layer_devices = crate::inkling2_loop::capture_layer_devices(&self.cfg, ord);
        let mut buffers = DecodeGraphBuffers::allocate_with_layer_devices(
            &dev,
            Some(&layer_devices),
            apps,
            hidden,
            n_q,
            n_q,
            n_k,
            n_k,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.n_routed_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
            0,
                    true,   // skip_kv_arenas
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        // M1: Inkling 2 keeps its own KV arenas (`Inkling2GpuKvArena`); the
        // graph pool's per-slot KV arenas are never read by this model, so
        // hand them back to the caching allocator instead of pinning
        // ~1.5 GiB at 4096 ctx (scales with the verify batch). The later pool
        // allocations (step scratch, scalars) reuse the freed blocks.
        buffers.k_arena.clear();
        buffers.v_arena.clear();

        // Do NOT allocate a duplicate `inkling2_step_scratch_bytes()` arena on
        // `ord` here: `self.capture_scratch` below allocates one carve arena per
        // unique device (including `ord`). Every read site of
        // `buffers.inkling_step_scratch` only queries `.device_ordinal()` with
        // `.unwrap_or(0)`.
        buffers.inkling_step_scratch = None;

        // Attention scalars: [2] i32 (kv_len, cache_offset) — but routed as the
        // model's own graph-state scalars via attach; this buffers mirror is a
        // fallback for the launcher signature (same device memory).
        let scalars = grim_backend_rocm::RocmStorage::alloc_gpu(
            &grim_tensor::Shape::new(vec![8]),
            grim_tensor::DType::U8,
            &dev.allocator_handle(),
            ord,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("inkling2 scalars: {e}")))?;
        buffers.inkling_attn_scalars = Some(scalars);

        // Per-segment carve arenas (one per unique device) — a device-1 step
        // must carve GPU1 memory, never GPU0 memory.
        self.capture_scratch.lock().unwrap().clear();
        for ord in {
            let mut v = layer_devices.clone();
            v.sort();
            v.dedup();
            v
        } {
            let dev_i = grim_backend_rocm::RocmDevice::shared(ord);
            let arena = grim_backend_rocm::RocmStorage::alloc_gpu(
                &grim_tensor::Shape::new(vec![inkling2_step_scratch_bytes()]),
                grim_tensor::DType::U8,
                &dev_i.allocator_handle(),
                ord,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("inkling2 segment scratch: {e}")))?;
            self.capture_scratch
                .lock()
                .unwrap()
                .push((ord, Box::new(arena) as Box<dyn grim_tensor::BackendStorage>));
        }

        // M3: charge what this graph pool actually holds per card into an
        // explicit ledger and refuse deterministically on overcommit
        // (GRIM_VRAM_ATTRIB=1 prints the per-card report).
        // M3: the ledger and its overcommit check always run (they are pure
        // arithmetic over the allocations just made); the report is opt-in.
        let show_vram_ledger = std::env::var("GRIM_VRAM_ATTRIB").as_deref() == Ok("1");
        {
            let mut per_dev: std::collections::BTreeMap<
                usize,
                grim_backend_rocm::memory::vram_ledger::VramLedger,
            > = std::collections::BTreeMap::new();
            let mut free_now = std::collections::BTreeMap::new();
            for d in layer_devices.iter().copied() {
                let (free, _quantized, total) =
                    grim_backend_rocm::device::capability_profiler::vram_info_detailed(d);
                free_now.insert(d, free as u64);
                per_dev.entry(d).or_insert_with(|| {
                    grim_backend_rocm::memory::vram_ledger::VramLedger::new(format!("rocm:{d}"), total)
                });
            }
            if let Some(st) = buffers.inkling_step_scratch.as_ref() {
                if let Some(l) = per_dev.get_mut(&ord) {
                    l.charge("step_scratch", st.bytes() as u64);
                }
            }
            for (o, st) in self.capture_scratch.lock().unwrap().iter() {
                let bytes = grim_backend_rocm::as_rocm(st.as_ref())
                    .map(|s| s.bytes() as u64)
                    .unwrap_or(0);
                if let Some(l) = per_dev.get_mut(o) {
                    l.charge("capture_scratch", bytes);
                }
            }
            // Reconcile: everything not free and not charged to this pool is
            // the model (weights, its own KV) or another process. The ledger
            // then accounts for the whole card, not just the graph pool.
            for (d, l) in per_dev.iter_mut() {
                let free = free_now.get(d).copied().unwrap_or(0);
                let held = l.capacity().saturating_sub(free);
                l.charge("model_or_external", held.saturating_sub(l.total()));
            }
            for l in per_dev.values() {
                if show_vram_ledger {
                    eprintln!("{}", l.report());
                }
                if let Err(e) = l.check() {
                    return Err(grim_core::error::Error::Backend(e.to_string()));
                }
            }
        }

        // Block-state stack must cross segment boundaries alongside the
        // activation residual; Qwen35's boundary_out only carries one tensor.
        //
        // Keying: consumers (`inkling2_cross_segment`, `replay_chain`) index
        // these by SEGMENT index, so the key must be the running transition
        // number — not the layer-application index where the device switches
        // (real model: 6 and 41, which would leave crossings 0..5 empty and
        // hand crossing 1 the wrong producer). Sizing: one hidden row per
        // block-state slot, matching the `max_blocks * row_bytes` handoff.
        let max_blocks = (self.cfg.num_hidden_layers / self.cfg.n_layers_per_attn_res_block) + 4;
        let mut extras: Vec<(usize, BoundaryExtra)> = Vec::new();
        let mut crossing = 0usize;
        for pair in layer_devices.windows(2) {
            let (prod, cons) = (pair[0], pair[1]);
            if prod == cons {
                continue;
            }
            let src = std::sync::Arc::new(
                grim_backend_rocm::RocmStorage::alloc_gpu(
                    &grim_tensor::Shape::new(vec![max_blocks, batch.max(1), hidden]),
                    grim_tensor::DType::F32,
                    &grim_backend_rocm::RocmDevice::shared(prod).allocator_handle(),
                    prod,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("inkling2 boundary extra: {e}")))?,
            );
            let dst = std::sync::Arc::new(
                grim_backend_rocm::RocmStorage::alloc_gpu(
                    &grim_tensor::Shape::new(vec![max_blocks, batch.max(1), hidden]),
                    grim_tensor::DType::F32,
                    &grim_backend_rocm::RocmDevice::shared(cons).allocator_handle(),
                    cons,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("inkling2 boundary extra: {e}")))?,
            );
            extras.push((crossing, BoundaryExtra { src, dst }));
            crossing += 1;
        }
        let mut graph = DecodeGraph::new(&dev, buffers, stream);
        graph.register_boundary_extras(extras);
        graph.set_layer_devices(&layer_devices);
        Ok(graph)
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        // warmup = !capturing (driver warmups execute; state restored after)
        self.inkling2_forward_capture_step(graph, token_id, !graph.capturing)
            .map_err(|e| e)
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend("inkling2 replay: not captured".into()));
        }
        // Stage the token + per-slot attention scalars (H2D outside the bracket).
        let ord = graph
            .buffers
            .inkling_step_scratch
            .as_ref()
            .map(|st| st.device_ordinal())
            .unwrap_or(0);
        grim_backend_rocm::decode_graph_buffers::write_embedding_to_buffer(
            &grim_backend_rocm::RocmDevice::shared(ord),
            &graph.buffers.token_ids_dev,
            token_id,
        )
        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        self.inkling2_write_replay_scalars(graph)?;
        graph.replay().map_err(|e| grim_core::error::Error::Backend(e.to_string()))
    }

    fn forward_capture_mn(&self, graph: &mut DecodeGraph, tokens: &[u32]) -> Result<()> {
        // warmup = !capturing (driver warmups execute; state restored after)
        self.inkling2_forward_capture_step_n(graph, tokens, !graph.capturing)
            .map_err(|e| e)
    }

    fn forward_replay_mn(&self, graph: &mut DecodeGraph, tokens: &[u32]) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend("inkling2 replay: not captured".into()));
        }
        let ord = graph
            .buffers
            .inkling_step_scratch
            .as_ref()
            .map(|st| st.device_ordinal())
            .unwrap_or(0);
        grim_backend_rocm::decode_graph_buffers::write_embeddings_to_buffer_batch(
            &grim_backend_rocm::RocmDevice::shared(ord),
            &graph.buffers.token_ids_dev,
            tokens,
        )
        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        self.inkling2_write_replay_scalars_n(graph, tokens.len().max(1), tokens.len().max(1))?;
        graph.replay().map_err(|e| grim_core::error::Error::Backend(e.to_string()))
    }

    /// Session KV/sconv state moves into the model's graph state; capture reads
    /// it without a session handle.
    fn attach_decode_graph_arenas(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        buffers: &grim_backend_rocm::DecodeGraphBuffers,
    ) -> Result<()> {
        self.inkling2_attach_graph(session, buffers.max_ctx)
    }

    /// Lazy capture + replay of an N-token MTP verify step. `graph_slot` holds
    /// the captured graph across calls. On the first call the session's
    /// post-prefill state is attached (real KV), two executed warmups run
    /// outside the bracket, then the seq=N walk is captured; every later call
    /// stages the block tokens + seq-aware scalars and replays. Returns
    /// `[batch, unpadded_vocab]` logits (softcapped, D2H) and refreshes
    /// `last_mtp_hiddens` from the graph-captured taps so the DFlare drafter
    /// can draft from the replayed step.
    /// Restore on capture failure: slots move back into the session.
    fn return_pending_adopted_kv_to_session(
        &self,
        session: &mut dyn grim_core::session::SessionT,
    ) {
        self.inkling2_return_graph(session);
    }

    fn return_adopted_kv_to_session(
        &self,
        _g: DecodeGraph,
        session: &mut dyn grim_core::session::SessionT,
        _adopted_mask: &[bool],
        _saved_row0: &[(usize, Vec<u8>, Vec<u8>)],
    ) {
        self.inkling2_return_graph(session);
    }

    /// Capture uses the session's own KV arenas directly (moved into the model
    /// graph state at attach), so copy-seeding is a no-op.
    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        Ok(Vec::new())
    }

    /// Inkling2 keeps its KV in per-application-slot arenas that
    /// `inkling2_attach_graph` re-seeds onto each segment device (P2P), so
    /// there is nothing for the driver to export.
    fn kv_seeding_is_model_internal(&self) -> bool {
        true
    }
}

impl DecodeGraphModel for Glm4MoeLite {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_glm4_moe_lite(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_attention_heads;

        let buffers = DecodeGraphBuffers::allocate(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.num_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_glm4_moe_lite(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        let hd = self.cfg.head_dim;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let h_shape = Shape::new(vec![batch, hidden]);

        for (i, layer) in self.layers.iter().enumerate() {
            let act = &graph.buffers.act_q81_buf[i];

            // 1. Attention pre-norm
            dev.rms_norm_into(
                &graph.buffers.layer_input[i],
                &**layer.input_layernorm.weight.storage(),
                layer.input_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed: &Storage = &graph.buffers.norm_buf[i];

            // 2. QKV projections
            linear_into(
                &dev,
                normed,
                layer.wq.weight(),
                &graph.buffers.q_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wk.weight(),
                &graph.buffers.k_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wv.weight(),
                &graph.buffers.v_buf[i],
                act,
            )?;

            // 3. RoPE
            let steps = 1usize;
            let rope_cfg = layer.rope.config.clone();
            let q3 = Shape::new(vec![batch, nh * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.q_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.q_buf[i],
                &rope_cfg,
                &q3,
                nh,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let k3 = Shape::new(vec![batch, nkv * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.k_buf[i],
                &rope_cfg,
                &k3,
                nkv,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            // 4. KV append & attention
            let kv_stride = nkv * hd;
            let arena_slot_stride = graph.buffers.max_ctx * kv_stride;
            let max_ctx = graph.buffers.max_ctx;
            launch_qkv_gemv(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
            launch_attention(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.k_arena[i],
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.v_arena[i],
                &graph.buffers.v_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;

            grim_backend_rocm::launch_qkv_attention_dev_batch(
                &dev,
                &graph.buffers.q_buf[i],
                &graph.buffers.k_arena[i],
                &graph.buffers.v_arena[i],
                &graph.buffers.attn_out_buf[i],
                &graph.buffers.attn_max_buf[i],
                &graph.buffers.attn_sum_buf[i],
                &graph.buffers.pos_dev,
                nh as u32,
                nkv as u32,
                hd as u32,
                steps as u32,
                steps as u32,
                1.0 / (hd as f32).sqrt(),
                0,
                0.0,
                &graph.buffers.attn_dummy,
                0,
                0,
                &graph.buffers.attn_dummy,
                0,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention: {e}")))?;

            grim_backend_rocm::launch_bump_i32_slots(&dev, &graph.buffers.pos_dev, steps, batch)
                .map_err(|e| grim_core::error::Error::Backend(format!("bump: {e}")))?;

            linear_into(
                &dev,
                &graph.buffers.attn_out_buf[i],
                layer.wo.weight(),
                &graph.buffers.norm_buf[i],
                act,
            )?;
            add_graph(
                &graph.buffers.layer_input[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // 5. Post-attention RMSNorm -> MoE FFN
            dev.rms_norm_into(
                &graph.buffers.layer_output[i],
                &**layer.post_attention_layernorm.weight.storage(),
                layer.post_attention_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed_moe: &Storage = &graph.buffers.norm_buf[i];

            // 6. MoE Gate + top-k route (mode 3 renorm)
            linear_into(
                &dev,
                normed_moe,
                layer.moe.gate.weight(),
                &graph.buffers.moe_gate_logits[i],
                act,
            )?;
            let num_exp = self.cfg.num_experts;
            let top_k = self.cfg.num_experts_per_tok.min(num_exp);
            dev.moe_route_topk_on_device(
                &graph.buffers.moe_gate_logits[i],
                None,
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch,
                num_exp,
                top_k,
                3,     // mode 3: softmax renormalized over top-k,
                false, // softmax mode already normalizes
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe route: {e}")))?;

            // 7. Resident grouped dispatch
            let experts = layer
                .moe
                .experts
                .iter()
                .map(|e| crate::shared_moe::MoeExpert {
                    gate: e.gate_proj.clone(),
                    up: e.up_proj.clone(),
                    down: e.down_proj.clone(),
                })
                .collect::<Vec<_>>();

            let (_, _, _, gate_buf, up_buf, down_buf) = crate::shared_moe::ensure_charon_scratch(
                dev.ordinal(),
                batch,
                top_k,
                &experts,
                &layer.moe.charon_cache,
            )?;

            let norm_rocm = dst_downcast(normed_moe)?;
            dev.moe_fused_dispatch_resident_routing_into(
                norm_rocm,
                gate_buf.as_ref(),
                up_buf.as_ref(),
                down_buf.as_ref(),
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch * top_k,
                &graph.buffers.moe_out[i],
                hidden,
                self.cfg.intermediate_size,
                1.0,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe dispatch: {e}")))?;

            // If shared expert present, project through gate/up/down and accumulate
            if let Some(ref shared) = layer.moe.shared_expert {
                linear_into(
                    &dev,
                    normed_moe,
                    shared.gate_proj.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    normed_moe,
                    shared.up_proj.weight(),
                    &graph.buffers.up_buf[i],
                    act,
                )?;
                dev.silu_mul_into(
                    &graph.buffers.gate_buf[i],
                    &graph.buffers.up_buf[i],
                    &graph.buffers.activated_buf[i],
                )
                .map_err(grim_core::error::Error::Tensor)?;
                linear_into(
                    &dev,
                    &graph.buffers.activated_buf[i],
                    shared.down_proj.weight(),
                    &graph.buffers.norm_buf[i],
                    act,
                )?;
                add_graph(
                    &graph.buffers.moe_out[i],
                    &graph.buffers.norm_buf[i],
                    &graph.buffers.moe_out[i],
                    &dev,
                )?;
            }

            let n_layers = graph.buffers.layer_input.len();
            let residual_dst: &Storage = if i + 1 < n_layers {
                &graph.buffers.layer_input[i + 1]
            } else {
                &graph.buffers.head_input
            };

            add_graph(
                &graph.buffers.layer_output[i],
                &graph.buffers.moe_out[i],
                dst_downcast(residual_dst)?,
                &dev,
            )?;
        }

        // Final RMSNorm + LM head
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_glm4_moe_lite(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        Ok((0..self.layers.len()).map(|_| None).collect())
    }
}

// ─── DecodeGraphModel implementation for GraniteMoeHybrid ─────────────────

fn dev_for_granite_moe_hybrid(m: &GraniteMoeHybrid) -> Result<Arc<Dev>> {
    match &m.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl DecodeGraphModel for GraniteMoeHybrid {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_granite_moe_hybrid(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_attention_heads;

        let buffers = DecodeGraphBuffers::allocate(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.num_local_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_granite_moe_hybrid(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        let hd = self.cfg.head_dim;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let h_shape = Shape::new(vec![batch, hidden]);

        for (i, layer) in self.layers.iter().enumerate() {
            let act = &graph.buffers.act_q81_buf[i];

            // 1. Attention pre-norm
            dev.rms_norm_into(
                &graph.buffers.layer_input[i],
                &**layer.input_layernorm.weight.storage(),
                layer.input_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed: &Storage = &graph.buffers.norm_buf[i];

            // 2. QKV projections
            linear_into(
                &dev,
                normed,
                layer.wq.weight(),
                &graph.buffers.q_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wk.weight(),
                &graph.buffers.k_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wv.weight(),
                &graph.buffers.v_buf[i],
                act,
            )?;

            // 3. RoPE
            let steps = 1usize;
            let rope_cfg = layer.rope.config.clone();
            let q3 = Shape::new(vec![batch, nh * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.q_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.q_buf[i],
                &rope_cfg,
                &q3,
                nh,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let k3 = Shape::new(vec![batch, nkv * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.k_buf[i],
                &rope_cfg,
                &k3,
                nkv,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            // 4. KV append & attention
            let kv_stride = nkv * hd;
            let arena_slot_stride = graph.buffers.max_ctx * kv_stride;
            let max_ctx = graph.buffers.max_ctx;
            launch_qkv_gemv(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
            launch_attention(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.k_arena[i],
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.v_arena[i],
                &graph.buffers.v_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;

            grim_backend_rocm::launch_qkv_attention_dev_batch(
                &dev,
                &graph.buffers.q_buf[i],
                &graph.buffers.k_arena[i],
                &graph.buffers.v_arena[i],
                &graph.buffers.attn_out_buf[i],
                &graph.buffers.attn_max_buf[i],
                &graph.buffers.attn_sum_buf[i],
                &graph.buffers.pos_dev,
                nh as u32,
                nkv as u32,
                hd as u32,
                steps as u32,
                steps as u32,
                1.0 / (hd as f32).sqrt(),
                0,
                0.0,
                &graph.buffers.attn_dummy,
                0,
                0,
                &graph.buffers.attn_dummy,
                0,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention: {e}")))?;

            grim_backend_rocm::launch_bump_i32_slots(&dev, &graph.buffers.pos_dev, steps, batch)
                .map_err(|e| grim_core::error::Error::Backend(format!("bump: {e}")))?;

            linear_into(
                &dev,
                &graph.buffers.attn_out_buf[i],
                layer.wo.weight(),
                &graph.buffers.norm_buf[i],
                act,
            )?;
            // Residual 1: out = in + residual_multiplier * attn
            axpy_graph(
                &graph.buffers.layer_input[i],
                layer.residual_multiplier,
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // 5. Post-attention RMSNorm -> MoE FFN
            dev.rms_norm_into(
                &graph.buffers.layer_output[i],
                &**layer.post_attention_layernorm.weight.storage(),
                layer.post_attention_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed_moe: &Storage = &graph.buffers.norm_buf[i];

            // 6. MoE Gate + top-k route (mode 3 renorm)
            linear_into(
                &dev,
                normed_moe,
                layer.moe.gate.weight(),
                &graph.buffers.moe_gate_logits[i],
                act,
            )?;
            let num_exp = self.cfg.num_local_experts;
            let top_k = self.cfg.num_experts_per_tok.min(num_exp);
            dev.moe_route_topk_on_device(
                &graph.buffers.moe_gate_logits[i],
                None,
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch,
                num_exp,
                top_k,
                3,     // mode 3: softmax renormalized over top-k,
                false, // softmax mode already normalizes
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe route: {e}")))?;

            // 7. Resident grouped dispatch
            let experts = layer
                .moe
                .experts
                .iter()
                .map(|e| crate::shared_moe::MoeExpert {
                    gate: e.gate_proj.clone(),
                    up: e.up_proj.clone(),
                    down: e.down_proj.clone(),
                })
                .collect::<Vec<_>>();

            let (_, _, _, gate_buf, up_buf, down_buf) = crate::shared_moe::ensure_charon_scratch(
                dev.ordinal(),
                batch,
                top_k,
                &experts,
                &layer.moe.charon_cache,
            )?;

            let norm_rocm = dst_downcast(normed_moe)?;
            dev.moe_fused_dispatch_resident_routing_into(
                norm_rocm,
                gate_buf.as_ref(),
                up_buf.as_ref(),
                down_buf.as_ref(),
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch * top_k,
                &graph.buffers.moe_out[i],
                hidden,
                self.cfg.intermediate_size,
                1.0,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe dispatch: {e}")))?;

            // If shared expert present, project through gate/up/down and accumulate
            if let Some(ref shared) = layer.moe.shared_expert {
                linear_into(
                    &dev,
                    normed_moe,
                    shared.gate_proj.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    normed_moe,
                    shared.up_proj.weight(),
                    &graph.buffers.up_buf[i],
                    act,
                )?;
                dev.silu_mul_into(
                    &graph.buffers.gate_buf[i],
                    &graph.buffers.up_buf[i],
                    &graph.buffers.activated_buf[i],
                )
                .map_err(grim_core::error::Error::Tensor)?;
                linear_into(
                    &dev,
                    &graph.buffers.activated_buf[i],
                    shared.down_proj.weight(),
                    &graph.buffers.norm_buf[i],
                    act,
                )?;
                add_graph(
                    &graph.buffers.moe_out[i],
                    &graph.buffers.norm_buf[i],
                    &graph.buffers.moe_out[i],
                    &dev,
                )?;
            }

            // Residual 2: out = out + residual_multiplier * moe_out
            axpy_graph(
                &graph.buffers.layer_output[i],
                layer.residual_multiplier,
                &graph.buffers.moe_out[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            let n_layers = graph.buffers.layer_input.len();
            let dst: &Storage = if i + 1 < n_layers {
                &graph.buffers.layer_input[i + 1]
            } else {
                &graph.buffers.head_input
            };
            dev.copy_slice_into(dst, &graph.buffers.layer_output[i], 0, batch * hidden)
                .map_err(grim_core::error::Error::Tensor)?;
        }

        // Final RMSNorm + LM head
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_granite_moe_hybrid(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        Ok((0..self.layers.len()).map(|_| None).collect())
    }
}

// ─── DecodeGraphModel implementation for HyV3 ─────────────────────────────

fn dev_for_hyv3(m: &HyV3) -> Result<Arc<Dev>> {
    match &m.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl DecodeGraphModel for HyV3 {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_hyv3(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_attention_heads;

        let buffers = DecodeGraphBuffers::allocate(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.num_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_hyv3(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        let hd = self.cfg.head_dim;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let h_shape = Shape::new(vec![batch, hidden]);

        for (i, layer) in self.layers.iter().enumerate() {
            let act = &graph.buffers.act_q81_buf[i];

            // 1. Attention pre-norm
            dev.rms_norm_into(
                &graph.buffers.layer_input[i],
                &**layer.input_layernorm.weight.storage(),
                layer.input_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed: &Storage = &graph.buffers.norm_buf[i];

            // 2. QKV projections
            linear_into(
                &dev,
                normed,
                layer.wq.weight(),
                &graph.buffers.q_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wk.weight(),
                &graph.buffers.k_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                normed,
                layer.wv.weight(),
                &graph.buffers.v_buf[i],
                act,
            )?;

            // 3. Per-head QK-norm
            let qn_shape = Shape::new(vec![batch * nh, hd]);
            dev.rms_norm_into(
                &graph.buffers.q_buf[i],
                &**layer.q_norm.weight.storage(),
                layer.q_norm.eps,
                &graph.buffers.q_buf[i],
                &qn_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let kn_shape = Shape::new(vec![batch * nkv, hd]);
            dev.rms_norm_into(
                &graph.buffers.k_buf[i],
                &**layer.k_norm.weight.storage(),
                layer.k_norm.eps,
                &graph.buffers.k_buf[i],
                &kn_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            // 4. RoPE
            let steps = 1usize;
            let rope_cfg = layer.rope.config.clone();
            let q3 = Shape::new(vec![batch, nh * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.q_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.q_buf[i],
                &rope_cfg,
                &q3,
                nh,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let k3 = Shape::new(vec![batch, nkv * steps, hd]);
            dev.rope_dev_base_into(
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                &graph.buffers.k_buf[i],
                &rope_cfg,
                &k3,
                nkv,
                steps,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            // 5. KV append & attention
            let kv_stride = nkv * hd;
            let arena_slot_stride = graph.buffers.max_ctx * kv_stride;
            let max_ctx = graph.buffers.max_ctx;
            launch_qkv_gemv(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;
            launch_attention(
                &graph.buffers.k_arena[i],
                graph.buffers.current_pos,
                max_ctx,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("{e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.k_arena[i],
                &graph.buffers.k_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append k: {e}")))?;

            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.v_arena[i],
                &graph.buffers.v_buf[i],
                &graph.buffers.pos_dev,
                kv_stride,
                steps,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("kv_append v: {e}")))?;

            grim_backend_rocm::launch_qkv_attention_dev_batch(
                &dev,
                &graph.buffers.q_buf[i],
                &graph.buffers.k_arena[i],
                &graph.buffers.v_arena[i],
                &graph.buffers.attn_out_buf[i],
                &graph.buffers.attn_max_buf[i],
                &graph.buffers.attn_sum_buf[i],
                &graph.buffers.pos_dev,
                nh as u32,
                nkv as u32,
                hd as u32,
                steps as u32,
                steps as u32,
                1.0 / (hd as f32).sqrt(),
                0,
                0.0,
                &graph.buffers.attn_dummy,
                0,
                0,
                &graph.buffers.attn_dummy,
                0,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("qkv_attention: {e}")))?;

            grim_backend_rocm::launch_bump_i32_slots(&dev, &graph.buffers.pos_dev, steps, batch)
                .map_err(|e| grim_core::error::Error::Backend(format!("bump: {e}")))?;

            linear_into(
                &dev,
                &graph.buffers.attn_out_buf[i],
                layer.wo.weight(),
                &graph.buffers.norm_buf[i],
                act,
            )?;
            add_graph(
                &graph.buffers.layer_input[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // 6. Post-attention RMSNorm -> MoE FFN
            dev.rms_norm_into(
                &graph.buffers.layer_output[i],
                &**layer.post_attention_layernorm.weight.storage(),
                layer.post_attention_layernorm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;
            let normed_moe: &Storage = &graph.buffers.norm_buf[i];

            // 7. MoE Gate + top-k route (mode 3 renorm)
            linear_into(
                &dev,
                normed_moe,
                layer.moe.gate.weight(),
                &graph.buffers.moe_gate_logits[i],
                act,
            )?;
            let num_exp = self.cfg.num_experts;
            let top_k = self.cfg.num_experts_per_tok.min(num_exp);
            dev.moe_route_topk_on_device(
                &graph.buffers.moe_gate_logits[i],
                None,
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch,
                num_exp,
                top_k,
                3,     // mode 3: softmax renormalized over top-k,
                false, // softmax mode already normalizes
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe route: {e}")))?;

            // 8. Resident grouped dispatch
            let experts = layer
                .moe
                .experts
                .iter()
                .map(|e| crate::shared_moe::MoeExpert {
                    gate: e.gate_proj.clone(),
                    up: e.up_proj.clone(),
                    down: e.down_proj.clone(),
                })
                .collect::<Vec<_>>();

            let (_, _, _, gate_buf, up_buf, down_buf) = crate::shared_moe::ensure_charon_scratch(
                dev.ordinal(),
                batch,
                top_k,
                &experts,
                &layer.moe.charon_cache,
            )?;

            let norm_rocm = dst_downcast(normed_moe)?;
            dev.moe_fused_dispatch_resident_routing_into(
                norm_rocm,
                gate_buf.as_ref(),
                up_buf.as_ref(),
                down_buf.as_ref(),
                &graph.buffers.moe_route_tokens,
                &graph.buffers.moe_route_experts,
                &graph.buffers.moe_route_weights,
                batch * top_k,
                &graph.buffers.moe_out[i],
                hidden,
                self.cfg.intermediate_size,
                1.0,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe dispatch: {e}")))?;

            // If shared expert present, project through gate/up/down and accumulate
            if let Some(ref shared) = layer.moe.shared_expert {
                linear_into(
                    &dev,
                    normed_moe,
                    shared.gate_proj.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    normed_moe,
                    shared.up_proj.weight(),
                    &graph.buffers.up_buf[i],
                    act,
                )?;
                dev.silu_mul_into(
                    &graph.buffers.gate_buf[i],
                    &graph.buffers.up_buf[i],
                    &graph.buffers.activated_buf[i],
                )
                .map_err(grim_core::error::Error::Tensor)?;
                linear_into(
                    &dev,
                    &graph.buffers.activated_buf[i],
                    shared.down_proj.weight(),
                    &graph.buffers.norm_buf[i],
                    act,
                )?;
                add_graph(
                    &graph.buffers.moe_out[i],
                    &graph.buffers.norm_buf[i],
                    &graph.buffers.moe_out[i],
                    &dev,
                )?;
            }

            add_graph(
                &graph.buffers.layer_output[i],
                &graph.buffers.moe_out[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            let n_layers = graph.buffers.layer_input.len();
            let dst: &Storage = if i + 1 < n_layers {
                &graph.buffers.layer_input[i + 1]
            } else {
                &graph.buffers.head_input
            };
            dev.copy_slice_into(dst, &graph.buffers.layer_output[i], 0, batch * hidden)
                .map_err(grim_core::error::Error::Tensor)?;
        }

        // Final RMSNorm + LM head
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_hyv3(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        Ok((0..self.layers.len()).map(|_| None).collect())
    }
}

// ─── DecodeGraphModel implementation for Chameleon ────────────────────────

fn dev_for_chameleon(m: &Chameleon) -> Result<Arc<Dev>> {
    match &m.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl DecodeGraphModel for Chameleon {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_chameleon(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_heads * self.cfg.head_dim;
        let n_k = self.cfg.num_kv_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_heads;

        let buffers = DecodeGraphBuffers::allocate(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            0,
            0,
            0,
            0,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_chameleon(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        // Embedding gather
        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        // Forward all layers
        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward_graph(i, &graph.buffers, &dev)?;
        }

        // Final norm + output head
        let h_shape = graph.buffers.head_input.shape().clone();
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_chameleon(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        if !graph.kv_append_node.is_null() {
            let _ = graph.update_kv_pos_params(std::ptr::null());
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
        valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        // Chameleon eager forward stores full-history (k, v) tensors per layer.
        let caches = session
            .model_state()
            .and_then(|s| {
                s.downcast_ref::<Vec<Option<(grim_tensor::Tensor, grim_tensor::Tensor)>>>()
            })
            .ok_or_else(|| {
                grim_core::error::Error::Session(
                    "missing or invalid Chameleon KV cache in session".into(),
                )
            })?;

        if caches.len() != self.layers.len() {
            return Err(grim_core::error::Error::Session(format!(
                "eager_kv_seed_sources: {} caches != {} layers",
                caches.len(),
                self.layers.len()
            )));
        }

        let mut out = Vec::with_capacity(self.layers.len());
        for cache in caches.iter() {
            let (k_st, v_st) = match cache {
                Some((k, v)) => (k, v),
                None => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: missing layer cache".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let (k_rocm, v_rocm) = match (
                as_rocm(k_st.storage().as_ref()),
                as_rocm(v_st.storage().as_ref()),
            ) {
                (Ok(k), Ok(v)) => (k, v),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV caches not ROCm-resident".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            let kv_stride = k_rocm.shape().dims().last().copied().unwrap_or(0);
            if kv_stride == 0 {
                if valid_rows > 0 {
                    return Err(grim_core::error::Error::Session(
                        "eager_kv_seed_sources: zero-width KV cache".into(),
                    ));
                }
                out.push(None);
                continue;
            }

            let (k_ptr, v_ptr) = match (k_rocm.device_ptr_u64(), v_rocm.device_ptr_u64()) {
                (Some(k), Some(v)) if k != 0 && v != 0 => (k as *const f32, v as *const f32),
                _ => {
                    if valid_rows > 0 {
                        return Err(grim_core::error::Error::Session(
                            "eager_kv_seed_sources: KV caches have no device pointer".into(),
                        ));
                    }
                    out.push(None);
                    continue;
                }
            };

            out.push(Some(EagerKvSource {
                k_dev: k_ptr,
                v_dev: v_ptr,
                prefill_len: valid_rows,
                kv_stride,
                src_elem_bytes: if k_rocm.dtype().arith == grim_tensor::ArithType::F16 {
                    2
                } else {
                    4
                },
                k_scales_dev: None,
                v_scales_dev: None,
                gdl_state: None,
                device_ordinal: 0,
                _anchor: std::marker::PhantomData,
            }));
        }

        Ok(out)
    }
}

// ─── DecodeGraphModel implementation for DeepSeek4 ────────────────────────

fn dev_for_deepseek4(ds: &DeepSeek4) -> Result<Arc<Dev>> {
    match &ds.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl DecodeGraphModel for DeepSeek4 {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_deepseek4(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_heads * (self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim);
        let n_k = self.cfg.num_kv_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_heads;
        let latent_dim = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;

        let buffers = DecodeGraphBuffers::allocate_with_mla(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.n_routed_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
            latent_dim,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_deepseek4(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        // Embedding gather
        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        let h_shape = Shape::new(vec![batch, hidden]);

        // Forward each block
        for (i, layer) in self.layers.iter().enumerate() {
            // 1. Attention RMS norm into norm_buf
            dev.rms_norm_into(
                &graph.buffers.layer_input[i],
                &**layer.attn_norm.weight.storage(),
                layer.attn_norm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let normed_attn: &Storage = &graph.buffers.norm_buf[i];
            let act = &graph.buffers.act_q81_buf[i];

            // 2. MLA Attention decode via launch_mla_absorbed_decode
            let rank = self.cfg.kv_lora_rank;
            let nope = layer.self_attn.qk_nope_head_dim;
            let rope_d = layer.self_attn.qk_rope_head_dim;
            let vd = layer.self_attn.v_head_dim;
            let nh = layer.self_attn.num_heads;

            // Project Q: norm_buf -> q_buf
            if let (Some(qa), Some(qb)) = (&layer.self_attn.q_a_proj, &layer.self_attn.q_b_proj) {
                linear_into(
                    &dev,
                    normed_attn,
                    qa.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    &graph.buffers.gate_buf[i],
                    qb.weight(),
                    &graph.buffers.q_buf[i],
                    act,
                )?;
            } else if let Some(ref q_direct) = layer.self_attn.q_proj_direct {
                linear_into(
                    &dev,
                    normed_attn,
                    q_direct.weight(),
                    &graph.buffers.q_buf[i],
                    act,
                )?;
            }

            // Project KV: norm_buf -> gate_up_buf (staged latent)
            linear_into(
                &dev,
                normed_attn,
                layer.self_attn.kv_a_proj.weight(),
                &graph.buffers.gate_up_buf[i],
                act,
            )?;

            // Append to latent_kv_arena
            let latent_row = rank + rope_d;
            let arena_slot_stride = graph.buffers.max_ctx * latent_row;
            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.latent_kv_arena[i],
                &graph.buffers.gate_up_buf[i],
                &graph.buffers.pos_dev,
                latent_row,
                1,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("latent kv_append: {e}")))?;

            // Multi-head absorbed decode launch
            let w_src = dst_downcast(layer.self_attn.kv_b_proj.weight.storage().as_ref())?;
            let qa = &graph.buffers.q_buf[i];
            let out_attn = &graph.buffers.attn_out_buf[i];
            let kv_arena = &graph.buffers.latent_kv_arena[i];

            dev.launch_mla_absorbed_decode(
                qa,
                qa,
                kv_arena,
                Some(w_src),
                out_attn,
                nh,
                rank,
                rope_d,
                vd,
                graph.buffers.max_ctx.max(1),
                nope * rank,
                (nope + vd) * rank,
                None,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("mla_absorbed_decode: {e}")))?;

            // Project Attention Out: attn_out_buf -> norm_buf
            linear_into(
                &dev,
                &graph.buffers.attn_out_buf[i],
                layer.self_attn.o_proj.weight(),
                &graph.buffers.norm_buf[i],
                act,
            )?;

            // Residual 1: layer_input + attn_out -> layer_output
            add_graph(
                &graph.buffers.layer_input[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // 3. FFN branch
            dev.rms_norm_into(
                &graph.buffers.layer_output[i],
                &**layer.ffn_norm.weight.storage(),
                layer.ffn_norm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let normed_ffn: &Storage = &graph.buffers.norm_buf[i];
            if let Some(ref mlp) = layer.mlp {
                linear_into(
                    &dev,
                    normed_ffn,
                    mlp.w1.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    normed_ffn,
                    mlp.w3.weight(),
                    &graph.buffers.up_buf[i],
                    act,
                )?;
                dev.silu_mul_into(
                    &graph.buffers.gate_buf[i],
                    &graph.buffers.up_buf[i],
                    &graph.buffers.activated_buf[i],
                )
                .map_err(grim_core::error::Error::Tensor)?;
                linear_into(
                    &dev,
                    &graph.buffers.activated_buf[i],
                    mlp.w2.weight(),
                    &graph.buffers.norm_buf[i],
                    act,
                )?;
            }

            // Residual 2: layer_output + ffn_out -> layer_output
            add_graph(
                &graph.buffers.layer_output[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // Publish to next layer or head_input
            let n_layers = graph.buffers.layer_input.len();
            let dst: &Storage = if i + 1 < n_layers {
                &graph.buffers.layer_input[i + 1]
            } else {
                &graph.buffers.head_input
            };
            publish_into(&dev, dst, &graph.buffers.layer_output[i])?;
        }

        // Final norm + output head
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_deepseek4(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        Ok((0..self.layers.len()).map(|_| None).collect())
    }
}

// ─── DecodeGraphModel implementation for DeepSeek2 ────────────────────────

fn dev_for_deepseek2(ds: &DeepSeek2) -> Result<Arc<Dev>> {
    match &ds.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl DecodeGraphModel for DeepSeek2 {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_deepseek2(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_heads * (self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim);
        let n_k = self.cfg.num_kv_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_heads;
        let latent_dim = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;

        let buffers = DecodeGraphBuffers::allocate_with_mla(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.n_routed_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
            latent_dim,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_deepseek2(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        // Embedding gather
        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        let h_shape = Shape::new(vec![batch, hidden]);

        // Forward each block
        for (i, layer) in self.layers.iter().enumerate() {
            // 1. Attention RMS norm into norm_buf
            dev.rms_norm_into(
                &graph.buffers.layer_input[i],
                &**layer.attn_norm.weight.storage(),
                layer.attn_norm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let normed_attn: &Storage = &graph.buffers.norm_buf[i];
            let act = &graph.buffers.act_q81_buf[i];

            // 2. MLA Attention decode
            let rank = self.cfg.kv_lora_rank;
            let nope = layer.self_attn.qk_nope_head_dim;
            let rope_d = layer.self_attn.qk_rope_head_dim;
            let vd = layer.self_attn.v_head_dim;
            let nh = layer.self_attn.num_heads;

            // Project Q: norm_buf -> q_buf
            linear_into(
                &dev,
                normed_attn,
                layer.self_attn.q_proj.weight(),
                &graph.buffers.q_buf[i],
                act,
            )?;

            // Project KV: norm_buf -> gate_up_buf (staged latent)
            linear_into(
                &dev,
                normed_attn,
                layer.self_attn.kv_a_proj.weight(),
                &graph.buffers.gate_up_buf[i],
                act,
            )?;

            // Append to latent_kv_arena
            let latent_row = rank + rope_d;
            let arena_slot_stride = graph.buffers.max_ctx * latent_row;
            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.latent_kv_arena[i],
                &graph.buffers.gate_up_buf[i],
                &graph.buffers.pos_dev,
                latent_row,
                1,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("latent kv_append: {e}")))?;

            // Multi-head absorbed decode launch
            let w_src = dst_downcast(layer.self_attn.kv_b_proj.weight.storage().as_ref())?;
            let qa = &graph.buffers.q_buf[i];
            let out_attn = &graph.buffers.attn_out_buf[i];
            let kv_arena = &graph.buffers.latent_kv_arena[i];

            dev.launch_mla_absorbed_decode(
                qa,
                qa,
                kv_arena,
                Some(w_src),
                out_attn,
                nh,
                rank,
                rope_d,
                vd,
                graph.buffers.max_ctx.max(1),
                nope * rank,
                (nope + vd) * rank,
                None,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("mla_absorbed_decode: {e}")))?;

            // Project Attention Out: attn_out_buf -> norm_buf
            linear_into(
                &dev,
                &graph.buffers.attn_out_buf[i],
                layer.self_attn.o_proj.weight(),
                &graph.buffers.norm_buf[i],
                act,
            )?;

            // Residual 1: layer_input + attn_out -> layer_output
            add_graph(
                &graph.buffers.layer_input[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // 3. FFN branch
            dev.rms_norm_into(
                &graph.buffers.layer_output[i],
                &**layer.ffn_norm.weight.storage(),
                layer.ffn_norm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let normed_ffn: &Storage = &graph.buffers.norm_buf[i];
            if let Some(ref mlp) = layer.mlp {
                linear_into(
                    &dev,
                    normed_ffn,
                    mlp.w1.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    normed_ffn,
                    mlp.w3.weight(),
                    &graph.buffers.up_buf[i],
                    act,
                )?;
                dev.silu_mul_into(
                    &graph.buffers.gate_buf[i],
                    &graph.buffers.up_buf[i],
                    &graph.buffers.activated_buf[i],
                )
                .map_err(grim_core::error::Error::Tensor)?;
                linear_into(
                    &dev,
                    &graph.buffers.activated_buf[i],
                    mlp.w2.weight(),
                    &graph.buffers.norm_buf[i],
                    act,
                )?;
            }

            // Residual 2: layer_output + ffn_out -> layer_output
            add_graph(
                &graph.buffers.layer_output[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // Publish to next layer or head_input
            let n_layers = graph.buffers.layer_input.len();
            let dst: &Storage = if i + 1 < n_layers {
                &graph.buffers.layer_input[i + 1]
            } else {
                &graph.buffers.head_input
            };
            publish_into(&dev, dst, &graph.buffers.layer_output[i])?;
        }

        // Final norm + output head
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_deepseek2(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        Ok((0..self.layers.len()).map(|_| None).collect())
    }
}

// ─── DecodeGraphModel implementation for DeepSeek32 ───────────────────────

fn dev_for_deepseek32(ds: &DeepSeek32) -> Result<Arc<Dev>> {
    match &ds.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

impl DecodeGraphModel for DeepSeek32 {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_deepseek32(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;

        let hidden = self.cfg.hidden_size;
        let n_q = self.cfg.num_heads * (self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim);
        let n_k = self.cfg.num_kv_heads * self.cfg.head_dim;
        let n_v = n_k;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size.max(1);
        let ctx = max_ctx.max(1);
        let nh = self.cfg.num_heads;
        let latent_dim = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;

        let buffers = DecodeGraphBuffers::allocate_with_mla(
            &dev,
            self.layers.len(),
            hidden,
            n_q,
            n_q,
            n_k,
            n_v,
            inter,
            ctx,
            vocab,
            nh,
            batch,
            self.cfg.n_routed_experts,
            self.cfg.num_experts_per_tok,
            0,
            0,
            latent_dim,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;

        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_deepseek32(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }

        // Embedding gather
        let w = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        dev.launch_embedding_gather_dev_idx(
            w,
            &graph.buffers.layer_input[0],
            &graph.buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;

        let h_shape = Shape::new(vec![batch, hidden]);

        // Forward each block
        for (i, layer) in self.layers.iter().enumerate() {
            // 1. Attention RMS norm into norm_buf
            dev.rms_norm_into(
                &graph.buffers.layer_input[i],
                &**layer.attn_norm.weight.storage(),
                layer.attn_norm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let normed_attn: &Storage = &graph.buffers.norm_buf[i];
            let act = &graph.buffers.act_q81_buf[i];

            // 2. MLA Attention decode
            let rank = self.cfg.kv_lora_rank;
            let nope = layer.self_attn.qk_nope_head_dim;
            let rope_d = layer.self_attn.qk_rope_head_dim;
            let vd = layer.self_attn.v_head_dim;
            let nh = layer.self_attn.num_heads;

            // Project Q: norm_buf -> q_buf
            if let (Some(qa), Some(qb)) = (&layer.self_attn.q_a_proj, &layer.self_attn.q_b_proj) {
                linear_into(
                    &dev,
                    normed_attn,
                    qa.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    &graph.buffers.gate_buf[i],
                    qb.weight(),
                    &graph.buffers.q_buf[i],
                    act,
                )?;
            } else if let Some(ref q_direct) = layer.self_attn.q_proj_direct {
                linear_into(
                    &dev,
                    normed_attn,
                    q_direct.weight(),
                    &graph.buffers.q_buf[i],
                    act,
                )?;
            }

            // Project KV: norm_buf -> gate_up_buf (staged latent)
            linear_into(
                &dev,
                normed_attn,
                layer.self_attn.kv_a_proj.weight(),
                &graph.buffers.gate_up_buf[i],
                act,
            )?;

            // Append to latent_kv_arena
            let latent_row = rank + rope_d;
            let arena_slot_stride = graph.buffers.max_ctx * latent_row;
            grim_backend_rocm::launch_kv_append_batch(
                &dev,
                &graph.buffers.latent_kv_arena[i],
                &graph.buffers.gate_up_buf[i],
                &graph.buffers.pos_dev,
                latent_row,
                1,
                batch,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::UNLIMITED,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("latent kv_append: {e}")))?;

            // Multi-head absorbed decode launch
            let w_src = dst_downcast(layer.self_attn.kv_b_proj.weight.storage().as_ref())?;
            let qa = &graph.buffers.q_buf[i];
            let out_attn = &graph.buffers.attn_out_buf[i];
            let kv_arena = &graph.buffers.latent_kv_arena[i];

            dev.launch_mla_absorbed_decode(
                qa,
                qa,
                kv_arena,
                Some(w_src),
                out_attn,
                nh,
                rank,
                rope_d,
                vd,
                graph.buffers.max_ctx.max(1),
                nope * rank,
                (nope + vd) * rank,
                None,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("mla_absorbed_decode: {e}")))?;

            // Project Attention Out: attn_out_buf -> norm_buf
            linear_into(
                &dev,
                &graph.buffers.attn_out_buf[i],
                layer.self_attn.o_proj.weight(),
                &graph.buffers.norm_buf[i],
                act,
            )?;

            // Residual 1: layer_input + attn_out -> layer_output
            add_graph(
                &graph.buffers.layer_input[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // 3. FFN branch
            dev.rms_norm_into(
                &graph.buffers.layer_output[i],
                &**layer.ffn_norm.weight.storage(),
                layer.ffn_norm.eps,
                &graph.buffers.norm_buf[i],
                &h_shape,
            )
            .map_err(grim_core::error::Error::Tensor)?;

            let normed_ffn: &Storage = &graph.buffers.norm_buf[i];
            if let Some(ref mlp) = layer.mlp {
                linear_into(
                    &dev,
                    normed_ffn,
                    mlp.w1.weight(),
                    &graph.buffers.gate_buf[i],
                    act,
                )?;
                linear_into(
                    &dev,
                    normed_ffn,
                    mlp.w3.weight(),
                    &graph.buffers.up_buf[i],
                    act,
                )?;
                dev.silu_mul_into(
                    &graph.buffers.gate_buf[i],
                    &graph.buffers.up_buf[i],
                    &graph.buffers.activated_buf[i],
                )
                .map_err(grim_core::error::Error::Tensor)?;
                linear_into(
                    &dev,
                    &graph.buffers.activated_buf[i],
                    mlp.w2.weight(),
                    &graph.buffers.norm_buf[i],
                    act,
                )?;
            }

            // Residual 2: layer_output + ffn_out -> layer_output
            add_graph(
                &graph.buffers.layer_output[i],
                &graph.buffers.norm_buf[i],
                &graph.buffers.layer_output[i],
                &dev,
            )?;

            // Publish to next layer or head_input
            let n_layers = graph.buffers.layer_input.len();
            let dst: &Storage = if i + 1 < n_layers {
                &graph.buffers.layer_input[i + 1]
            } else {
                &graph.buffers.head_input
            };
            publish_into(&dev, dst, &graph.buffers.layer_output[i])?;
        }

        // Final norm + output head
        dev.rms_norm_into(
            &graph.buffers.head_input,
            &**self.norm.weight.storage(),
            self.norm.eps,
            &graph.buffers.head_input,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        linear_into(
            &dev,
            &graph.buffers.head_input,
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;

        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_deepseek32(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;

        let pos = graph.buffers.current_pos;
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?;
        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        _session: &'a dyn grim_core::session::SessionT,
        _valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        Ok((0..self.layers.len()).map(|_| None).collect())
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::LlamaConfigRefs;
    use crate::moe_block::MoeBlock;
    use crate::qwen35::Qwen35Config;
    use grim_backend_rocm::RocmDevice;
    use grim_core::model::CausalLm;
    use grim_core::session::Inner as SessionInner;
    use grim_nn::moe::{ExpertBank, MoeFfn, MoeRouter, RouterKind};
    use grim_nn::{
        ColumnParallelLinear, Embedding, Linear, Norm, RmsNorm, Rope, RowParallelLinear,
        TensorParallelConfig,
    };
    use grim_tensor::{ArithType, CoreTensorOps, DType, QuantProvenance, Shape, Storage, Tensor};

    fn rocm_tensor(dev: &RocmDevice, ordinal: usize, data: Vec<f32>, shape: Shape) -> Tensor {
        let storage = dev.from_cpu(&data, &shape, DType::F32).unwrap();
        Tensor::new(
            Arc::from(storage),
            shape,
            DType::F32,
            QuantProvenance::GrimNative,
            Device::Rocm(ordinal),
        )
    }

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.2
            })
            .collect()
    }

    fn test_linear(
        dev: &RocmDevice,
        ordinal: usize,
        out_dim: usize,
        in_dim: usize,
        seed: u64,
    ) -> Linear {
        let w = rocm_tensor(
            dev,
            ordinal,
            rand_vec(out_dim * in_dim, seed),
            Shape::new(vec![out_dim, in_dim]),
        );
        Linear {
            weight: w.clone(),
            bias: None,
            w_t: w,
            quant_format: None,
        }
    }

    fn test_linear_q80(
        dev: &RocmDevice,
        ordinal: usize,
        out_dim: usize,
        in_dim: usize,
        seed: u64,
    ) -> Linear {
        let bytes = grim_quant::quant_q80(&rand_vec(out_dim * in_dim, seed)).unwrap();
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80),
        };
        let shape = Shape::new(vec![out_dim, in_dim]);
        let storage = dev.from_cpu_bytes(&bytes, &shape, dtype.clone()).unwrap();
        let w = Tensor::new(
            Arc::from(storage),
            shape,
            dtype,
            QuantProvenance::GrimNative,
            Device::Rocm(ordinal),
        );
        Linear {
            weight: w.clone(),
            bias: None,
            w_t: w,
            quant_format: None,
        }
    }

    /// An `RmsNorm` on the ROCm device, for block types that still hold one
    /// (`Qwen35Block`, and `Llama`'s final `norm`). Only the per-layer
    /// `LlamaBlock` norms became `Norm`; see `test_llama_norm`.
    fn test_norm(dev: &RocmDevice, ordinal: usize, dim: usize) -> RmsNorm {
        let ones = vec![1.0f32; dim];
        let w = rocm_tensor(dev, ordinal, ones, Shape::new(vec![dim]));
        RmsNorm {
            weight: w,
            eps: 1e-5,
        }
    }

    /// The `Norm` form of [`test_norm`], for `LlamaBlock`'s per-layer norms.
    fn test_llama_norm(dev: &RocmDevice, ordinal: usize, dim: usize) -> Norm {
        let ones = vec![1.0f32; dim];
        let w = rocm_tensor(dev, ordinal, ones, Shape::new(vec![dim]));
        let mut n = Norm::new(NormKind::Rms, 1e-5);
        n.weight = Some(w);
        n
    }

    fn assert_graph_matches_eager_single_token<M: DecodeGraphModel>(
        model: &M,
        dev: &RocmDevice,
        token_id: u32,
        eager_logits: &[f32],
        label: &str,
    ) {
        let mut graph = model
            .get_or_create_decode_graph(128, 1)
            .unwrap_or_else(|e| panic!("{label}: graph allocation failed: {e}"));
        model
            .forward_capture(&mut graph, token_id)
            .unwrap_or_else(|e| panic!("{label}: warmup 1 failed: {e}"));
        model
            .forward_capture(&mut graph, token_id)
            .unwrap_or_else(|e| panic!("{label}: warmup 2 failed: {e}"));
        graph
            .begin_capture()
            .unwrap_or_else(|e| panic!("{label}: begin capture failed: {e}"));
        model
            .forward_capture(&mut graph, token_id)
            .unwrap_or_else(|e| panic!("{label}: capture failed: {e}"));
        graph
            .end_capture()
            .unwrap_or_else(|e| panic!("{label}: end capture failed: {e}"));
        // The two warmups EXECUTED, so they bumped each layer's live-row total
        // and the position; `eager_logits` came from a fresh session. Resetting
        // keeps the comparison apples-to-apples.
        //
        // Measured, honestly: this does NOT move this test's number. The MoE
        // variant reports 0.126781 with and without it (to six digits), so the
        // warmup rows are not what diverges here — that divergence is still
        // open. It is kept because the invariant it enforces is real and its
        // absence is a trap (see `reset_for_replay`), not because it fixes this.
        graph
            .buffers
            .reset_for_replay()
            .unwrap_or_else(|e| panic!("{label}: reset replay state failed: {e}"));
        model
            .forward_replay(&mut graph, token_id)
            .unwrap_or_else(|e| panic!("{label}: replay failed: {e}"));
        dev.synchronize();

        let storage = graph.logits_device_storage();
        let rocm = storage
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .unwrap_or_else(|| panic!("{label}: logits storage is not ROCm"));
        let host_bytes = rocm.copy_to_host().expect("copy graph logits");
        assert_eq!(
            host_bytes.len(),
            eager_logits.len() * 4,
            "{label}: graph/eager logit length mismatch"
        );
        let graph_logits = unsafe {
            std::slice::from_raw_parts(host_bytes.as_ptr() as *const f32, eager_logits.len())
        };
        let max_rel = graph_logits
            .iter()
            .zip(eager_logits)
            .map(|(got, want)| (got - want).abs() / (want.abs() + 1e-3))
            .fold(0.0f32, f32::max);
        assert!(
            max_rel < 5e-2,
            "{label}: graph/eager max relative difference {max_rel:.6}"
        );
    }

    fn make_test_llama(
        dev: &RocmDevice,
        ordinal: usize,
        q80: bool,
    ) -> (Llama, crate::model::LlamaConfig) {
        let vocab_size = 64;
        let hidden_size = 64;
        let intermediate_size = 128;
        let num_heads = 4;
        let num_kv_heads = 2; // GQA (2:1)
        let head_dim = hidden_size / num_heads;
        let num_layers = 2;

        let cfg = crate::model::LlamaConfig {
            vocab_size,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            num_layers,
            intermediate_size,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 512,
            partial_rotary_factor: 1.0,
            yarn: None,
            norm_kind: grim_nn::NormKind::Rms,
            has_norm_bias: false,
            has_attn_post_norm: false,
            use_parallel_residual: false,
            has_output_bias: false,
        };

        let embed = rocm_tensor(
            dev,
            ordinal,
            rand_vec(vocab_size * hidden_size, 42),
            Shape::new(vec![vocab_size, hidden_size]),
        );

        let mk_lin = |out_d, in_d, seed| {
            if q80 {
                test_linear_q80(dev, ordinal, out_d, in_d, seed)
            } else {
                test_linear(dev, ordinal, out_d, in_d, seed)
            }
        };

        let tp = TensorParallelConfig::default();
        let cfg_refs = LlamaConfigRefs {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            tp_world_size: 1,
            local_num_heads: num_heads,
            local_num_kv_heads: num_kv_heads,
            kv_head_replica_factor: 1,
            sliding_window: None,
        };

        let mut layers = Vec::new();
        for l in 0..num_layers {
            let seed = (l as u64) * 1000 + 10;
            let q_dim = num_heads * head_dim;
            let kv_dim = num_kv_heads * head_dim;

            let wq = mk_lin(q_dim, hidden_size, seed + 1);
            let wk = mk_lin(kv_dim, hidden_size, seed + 2);
            let wv = mk_lin(kv_dim, hidden_size, seed + 3);
            let wo = mk_lin(hidden_size, q_dim, seed + 4);
            let w_gate = mk_lin(intermediate_size, hidden_size, seed + 5);
            let w_up = mk_lin(intermediate_size, hidden_size, seed + 6);
            let w_down = mk_lin(hidden_size, intermediate_size, seed + 7);

            let (wqkv_q80_fused, w_gate_up_q80_fused) = if q80 {
                let fqkv = dev
                    .build_fused_qkv_q80(
                        wq.weight.storage().as_ref(),
                        wk.weight.storage().as_ref(),
                        wv.weight.storage().as_ref(),
                    )
                    .ok()
                    .map(Arc::new);
                let fgu = dev
                    .build_fused_gate_up_q80(
                        w_gate.weight.storage().as_ref(),
                        w_up.weight.storage().as_ref(),
                    )
                    .ok()
                    .map(Arc::new);
                (fqkv, fgu)
            } else {
                (None, None)
            };

            layers.push(LlamaBlock {
                attn_post_norm: None,
                attn_norm: test_llama_norm(dev, ordinal, hidden_size),
                wq: ColumnParallelLinear::new(wq, tp),
                wk: ColumnParallelLinear::new(wk, tp),
                wv: ColumnParallelLinear::new(wv, tp),
                wo: RowParallelLinear::new(wo, tp),
                g_proj: None,
                q_norm: None,
                k_norm: None,
                ffn_norm: test_llama_norm(dev, ordinal, hidden_size),
                w_gate: Some(ColumnParallelLinear::new(w_gate, tp)),
                w_up: Some(ColumnParallelLinear::new(w_up, tp)),
                w_down: Some(RowParallelLinear::new(w_down, tp)),
                rope: Rope::from_config(RopeConfig::new(head_dim, cfg.rope_theta)),
                tp_config: tp,
                _dev: Device::Rocm(ordinal),
                _cfg: cfg_refs,
                alibi_slopes: None,
                wqkv_q80_fused,
                wqkv_f32_fused: None,
                w_gate_up_q80_fused,
                ffn_disabled: false,
                silu_q81_scratch: Arc::new(std::sync::Mutex::new(None)),
                use_parallel_residual: false,
            });
        }

        // The final norm is a `Norm` now, unlike the per-layer RmsNorm.
        let norm = test_llama_norm(dev, ordinal, hidden_size);
        let output = mk_lin(vocab_size, hidden_size, 1001);

        let mut moe_blocks = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            moe_blocks.push(None);
        }

        let model = Llama {
            cfg: cfg.clone(),
            device: Device::Rocm(ordinal),
            tok_embeddings: Embedding { weight: embed },
            layers,
            moe_blocks,
            norm,
            output,
            layer_devices: vec![Device::Rocm(ordinal); num_layers],
            boundary_moves: std::sync::atomic::AtomicUsize::new(0),
        };

        (model, cfg)
    }

    #[test]
    fn test_llama_decode_graph_capture_replay() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        unsafe {
            std::env::set_var("GRIM_DECODE_GRAPH", "1");
        }

        let (llama, cfg) = make_test_llama(&dev, 0, false);

        // 1. Allocate decode graph buffers
        let mut graph = llama
            .get_or_create_decode_graph(512, 1)
            .expect("alloc graph");

        // Warmup before capture (JIT + allocator)
        let token_id = 5u32;
        llama
            .forward_capture(&mut graph, token_id)
            .expect("warmup 1");
        llama
            .forward_capture(&mut graph, token_id)
            .expect("warmup 2");

        // 2. Capture a step
        graph.begin_capture().expect("begin capture");
        llama
            .forward_capture(&mut graph, token_id)
            .expect("forward capture");
        graph.end_capture().expect("end capture");

        // 3. Replay with a token
        llama
            .forward_replay(&mut graph, token_id)
            .expect("replay token");
        dev.synchronize();

        // 4. Read back logits from graph storage
        let logits_storage = graph.logits_device_storage();
        let rocm_st = logits_storage
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("RocmStorage");
        let host_bytes = rocm_st.copy_to_host().expect("copy_to_host");
        let host_logits: &[f32] = unsafe {
            std::slice::from_raw_parts(host_bytes.as_ptr() as *const f32, host_bytes.len() / 4)
        };

        assert_eq!(host_logits.len(), cfg.vocab_size);
        for (i, &val) in host_logits.iter().enumerate() {
            assert!(val.is_finite(), "logit {i} is not finite: {val}");
        }

        // 5. Test KV seeding from session
        let mut session = SessionInner::new(Device::Rocm(0));
        let prompt_tokens = vec![1.0f32, 2.0, 3.0];
        let prompt_tensor = rocm_tensor(&dev, 0, prompt_tokens, Shape::new(vec![1, 3]));
        let pos_tensor = rocm_tensor(&dev, 0, vec![0.0f32, 1.0, 2.0], Shape::new(vec![3]));
        let _ = llama.forward(&mut session, &prompt_tensor, &pos_tensor, &[]);

        let seed_sources = llama
            .eager_kv_seed_sources(&session, 3)
            .expect("eager_kv_seed_sources");
        assert_eq!(seed_sources.len(), cfg.num_layers);
        for (i, src) in seed_sources.iter().enumerate() {
            assert!(
                src.is_some(),
                "layer {i} should have valid eager KV seed source"
            );
        }

        // Seed into graph buffers
        graph
            .buffers
            .seed_kv_arena_from_eager(&dev, &seed_sources)
            .expect("seed_kv_arena_from_eager");
        assert_eq!(graph.buffers.current_pos, 3);
    }

    #[test]
    fn test_llama_decode_graph_q80_capture_replay() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        unsafe {
            std::env::set_var("GRIM_DECODE_GRAPH", "1");
        }

        let (llama, cfg) = make_test_llama(&dev, 0, true);

        let mut graph = llama
            .get_or_create_decode_graph(512, 1)
            .expect("alloc graph");

        let token_id = 7u32;
        // Warmup before capture
        llama
            .forward_capture(&mut graph, token_id)
            .expect("warmup 1");
        llama
            .forward_capture(&mut graph, token_id)
            .expect("warmup 2");

        graph.begin_capture().expect("begin capture");
        llama
            .forward_capture(&mut graph, token_id)
            .expect("forward capture");
        graph.end_capture().expect("end capture");

        llama
            .forward_replay(&mut graph, token_id)
            .expect("replay token");
        dev.synchronize();

        let logits_storage = graph.logits_device_storage();
        let rocm_st = logits_storage
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("RocmStorage");
        let host_bytes = rocm_st.copy_to_host().expect("copy_to_host");
        let host_logits: &[f32] = unsafe {
            std::slice::from_raw_parts(host_bytes.as_ptr() as *const f32, host_bytes.len() / 4)
        };

        assert_eq!(host_logits.len(), cfg.vocab_size);
        for (i, &val) in host_logits.iter().enumerate() {
            assert!(val.is_finite(), "Q8_0 logit {i} is not finite: {val}");
        }
    }

    #[test]
    fn test_qwen35_decode_graph_capture_replay() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        unsafe {
            std::env::set_var("GRIM_DECODE_GRAPH", "1");
        }

        let vocab_size = 64;
        let hidden_size = 64;
        let intermediate_size = 128;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 16;
        let num_layers = 2;

        let cfg = Qwen35Config {
            vocab_size,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            num_layers,
            intermediate_size,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 512,
            full_attention_interval: 2, // layer 0 recurrent, layer 1 full attention
            ssm_d_state: 16,
            ssm_d_inner: 64,
            ssm_d_conv: 4,
            ssm_dt_rank: 8,
            ssm_n_group: 2,
            rotary_dim: None,
            devices: Vec::new(),
        };

        let embed = rocm_tensor(
            &dev,
            0,
            rand_vec(vocab_size * hidden_size, 42),
            Shape::new(vec![vocab_size, hidden_size]),
        );

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut blocks = Vec::new();

        for l in 0..num_layers {
            let is_full = (l + 1) % cfg.full_attention_interval == 0;
            let seed = (l as u64) * 1000 + 10;
            let (wq, wk, wv, wo, attn_qkv, ssm_out, ssm_conv1d) = if is_full {
                (
                    Some(test_linear(&dev, 0, q_dim, hidden_size, seed + 1)),
                    Some(test_linear(&dev, 0, kv_dim, hidden_size, seed + 2)),
                    Some(test_linear(&dev, 0, kv_dim, hidden_size, seed + 3)),
                    Some(test_linear(&dev, 0, hidden_size, q_dim, seed + 4)),
                    None,
                    None,
                    None,
                )
            } else {
                let conv_shape = Shape::new(vec![q_dim, cfg.ssm_d_conv]);
                let conv_storage = dev
                    .from_cpu(
                        &vec![0.25f32; q_dim * cfg.ssm_d_conv],
                        &conv_shape,
                        DType::F32,
                    )
                    .unwrap();
                let conv_t = Tensor::new(
                    Arc::from(conv_storage),
                    conv_shape,
                    DType::F32,
                    QuantProvenance::GrimNative,
                    Device::Rocm(0),
                );
                (
                    None,
                    None,
                    None,
                    None,
                    Some(test_linear(&dev, 0, q_dim, hidden_size, seed + 1)),
                    Some(test_linear(&dev, 0, hidden_size, q_dim, seed + 4)),
                    Some(conv_t),
                )
            };

            let block = Qwen35Block {
                device: Device::Rocm(0),
                attn_norm: test_norm(&dev, 0, hidden_size),
                wq,
                wk,
                wv,
                wo,
                attn_q_norm: None,
                attn_k_norm: None,
                attn_qkv,
                attn_gate: None,
                ssm_out,
                ssm_conv1d,
                ssm_conv_vec: None,
                ssm_a: None,
                ssm_alpha: None,
                ssm_beta: None,
                ssm_dt_bias: None,
                ssm_norm: None,
                ssm_dt_bias_dev: None,
                ssm_a_dev: None,
                ssm_norm_dev: None,
                ssm_dt_rank_hint: 0,
                ssm_n_group_hint: 0,
                ssm_d_state_hint: 0,
                ssm_d_conv_hint: 4,
                post_attention_norm: test_norm(&dev, 0, hidden_size),
                ffn_gate: test_linear(&dev, 0, intermediate_size, hidden_size, seed + 5),
                ffn_up: test_linear(&dev, 0, intermediate_size, hidden_size, seed + 6),
                ffn_down: test_linear(&dev, 0, hidden_size, intermediate_size, seed + 7),
                is_full_attention: is_full,
                layer_idx: l,
                num_heads,
                num_kv_heads,
                head_dim,
                rotary_dim: head_dim,
                rope_theta: cfg.rope_theta,
                hidden_size,
                intermediate_size,
                wqkv_q80_fused: None,
                w_gate_up_q4k_fused: None,
                ffn_peer: None,
            };
            blocks.push(block);
        }

        let qwen = Qwen35 {
            cfg: cfg.clone(),
            device: Device::Rocm(0),
            tok_embeddings: Embedding { weight: embed },
            blocks,
            output_norm: test_norm(&dev, 0, hidden_size),
            output: test_linear(&dev, 0, vocab_size, hidden_size, 999),
            hadamard_plan: None,
            nextn: None,
            loop_adapter: None,
        };

        let mut graph = qwen
            .get_or_create_decode_graph(512, 1)
            .expect("alloc graph");

        let token_id = 11u32;
        // Warmup before capture
        qwen.forward_capture(&mut graph, token_id)
            .expect("warmup 1");
        qwen.forward_capture(&mut graph, token_id)
            .expect("warmup 2");

        graph.begin_capture().expect("begin capture");
        qwen.forward_capture(&mut graph, token_id)
            .expect("forward capture");
        graph.end_capture().expect("end capture");

        qwen.forward_replay(&mut graph, token_id)
            .expect("replay token");
        dev.synchronize();

        let logits_storage = graph.logits_device_storage();
        let rocm_st = logits_storage
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("RocmStorage");
        let host_bytes = rocm_st.copy_to_host().expect("copy_to_host");
        let host_logits: &[f32] = unsafe {
            std::slice::from_raw_parts(host_bytes.as_ptr() as *const f32, host_bytes.len() / 4)
        };

        assert_eq!(host_logits.len(), cfg.vocab_size);
        for (i, &val) in host_logits.iter().enumerate() {
            assert!(val.is_finite(), "Qwen3.5 logit {i} is not finite: {val}");
        }

        // Test eager_kv_seed_sources with a session
        let session = qwen.new_session();
        let seed_sources = qwen
            .eager_kv_seed_sources(session.as_ref(), 0)
            .expect("seed sources");
        assert_eq!(seed_sources.len(), num_layers);
        // Layer 0 is recurrent -> None
        assert!(seed_sources[0].is_none());
        // Layer 1 is full attention, but empty cache with valid_rows=0 -> None
        assert!(seed_sources[1].is_none());
    }

    #[test]
    fn test_gemma2_decode_graph_capture_replay() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        unsafe {
            std::env::set_var("GRIM_DECODE_GRAPH", "1");
        }

        let vocab_size = 64;
        let hidden_size = 64;
        let intermediate_size = 128;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 16;
        let num_layers = 2;

        let cfg = crate::gemma2::Gemma2Config {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers: num_layers,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            sliding_window: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 512,
            yarn: None,
        };

        let embed = rocm_tensor(
            &dev,
            0,
            rand_vec(vocab_size * hidden_size, 42),
            Shape::new(vec![vocab_size, hidden_size]),
        );

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut layers = Vec::new();

        for l in 0..num_layers {
            let seed = (l as u64) * 1000 + 20;
            let block = Gemma2Block {
                wq: test_linear(&dev, 0, q_dim, hidden_size, seed + 1),
                wk: test_linear(&dev, 0, kv_dim, hidden_size, seed + 2),
                wv: test_linear(&dev, 0, kv_dim, hidden_size, seed + 3),
                wo: test_linear(&dev, 0, hidden_size, q_dim, seed + 4),
                input_layernorm: test_norm(&dev, 0, hidden_size),
                post_attention_layernorm: test_norm(&dev, 0, hidden_size),
                pre_feedforward_layernorm: test_norm(&dev, 0, hidden_size),
                post_feedforward_layernorm: test_norm(&dev, 0, hidden_size),
                mlp: crate::gemma2::Gemma2Mlp {
                    gate_proj: test_linear(&dev, 0, intermediate_size, hidden_size, seed + 5),
                    up_proj: test_linear(&dev, 0, intermediate_size, hidden_size, seed + 6),
                    down_proj: test_linear(&dev, 0, hidden_size, intermediate_size, seed + 7),
                },
                rope: Rope::new(head_dim, cfg.rope_theta),
                num_heads,
                num_kv_heads,
                head_dim,
                attn_logit_softcapping: cfg.attn_logit_softcapping,
            };
            layers.push(block);
        }

        let gemma = Gemma2 {
            cfg: cfg.clone(),
            device: Device::Rocm(0),
            tok_embeddings: Linear {
                weight: embed.clone(),
                bias: None,
                w_t: embed,
                quant_format: None,
            },
            layers,
            norm: test_norm(&dev, 0, hidden_size),
            output: test_linear(&dev, 0, vocab_size, hidden_size, 999),
        };

        let mut graph = gemma
            .get_or_create_decode_graph(512, 1)
            .expect("alloc graph");

        let token_id = 9u32;
        // Warmup before capture
        gemma
            .forward_capture(&mut graph, token_id)
            .expect("warmup 1");
        gemma
            .forward_capture(&mut graph, token_id)
            .expect("warmup 2");

        graph.begin_capture().expect("begin capture");
        gemma
            .forward_capture(&mut graph, token_id)
            .expect("forward capture");
        graph.end_capture().expect("end capture");

        gemma
            .forward_replay(&mut graph, token_id)
            .expect("replay token");
        dev.synchronize();

        let logits_storage = graph.logits_device_storage();
        let rocm_st = logits_storage
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("RocmStorage");
        let host_bytes = rocm_st.copy_to_host().expect("copy_to_host");
        let host_logits: &[f32] = unsafe {
            std::slice::from_raw_parts(host_bytes.as_ptr() as *const f32, host_bytes.len() / 4)
        };

        assert_eq!(host_logits.len(), cfg.vocab_size);
        for (i, &val) in host_logits.iter().enumerate() {
            assert!(val.is_finite(), "Gemma2 logit {i} is not finite: {val}");
            // Softcapping test: magnitude must be <= cap (30.0)
            if let Some(cap) = cfg.final_logit_softcapping {
                assert!(
                    val.abs() <= cap + 1e-4,
                    "Logit {val} exceeds final softcap {cap}"
                );
            }
        }
    }

    fn test_layer_norm(dev: &RocmDevice, ordinal: usize, dim: usize) -> crate::falcon::LayerNorm {
        let ones = vec![1.0f32; dim];
        let w = rocm_tensor(dev, ordinal, ones, Shape::new(vec![dim]));
        crate::falcon::LayerNorm {
            weight: w,
            bias: None,
            eps: 1e-5,
        }
    }

    #[test]
    fn test_chameleon_decode_graph_capture_replay() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        unsafe {
            std::env::set_var("GRIM_DECODE_GRAPH", "1");
        }

        let vocab_size = 64;
        let hidden_size = 64;
        let intermediate_size = 128;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 16;
        let num_layers = 2;

        let cfg = crate::chameleon::ChameleonConfig {
            vocab_size,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            num_layers,
            intermediate_size,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 512,
            swin_norm: true,
        };

        let embed = rocm_tensor(
            &dev,
            0,
            rand_vec(vocab_size * hidden_size, 7),
            Shape::new(vec![vocab_size, hidden_size]),
        );

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut layers = Vec::new();

        for l in 0..num_layers {
            let seed = (l as u64) * 1000 + 30;
            let block = ChameleonBlock {
                wq: test_linear(&dev, 0, q_dim, hidden_size, seed + 1),
                wk: test_linear(&dev, 0, kv_dim, hidden_size, seed + 2),
                wv: test_linear(&dev, 0, kv_dim, hidden_size, seed + 3),
                wo: test_linear(&dev, 0, hidden_size, q_dim, seed + 4),
                q_norm: Some(test_layer_norm(&dev, 0, head_dim)),
                k_norm: Some(test_layer_norm(&dev, 0, head_dim)),
                attn_norm: test_norm(&dev, 0, hidden_size),
                ffn_norm: test_norm(&dev, 0, hidden_size),
                w_gate: test_linear(&dev, 0, intermediate_size, hidden_size, seed + 5),
                w_up: test_linear(&dev, 0, intermediate_size, hidden_size, seed + 6),
                w_down: test_linear(&dev, 0, hidden_size, intermediate_size, seed + 7),
                rope: Rope::new(head_dim, cfg.rope_theta),
                num_heads,
                num_kv_heads,
                head_dim,
                swin_norm: cfg.swin_norm,
                wqkv_q80_fused: None,
            };
            layers.push(block);
        }

        let chameleon = Chameleon {
            cfg: cfg.clone(),
            device: Device::Rocm(0),
            tok_embeddings: Linear {
                weight: embed.clone(),
                bias: None,
                w_t: embed,
                quant_format: None,
            },
            layers,
            norm: test_norm(&dev, 0, hidden_size),
            output: test_linear(&dev, 0, vocab_size, hidden_size, 888),
        };

        let mut graph = chameleon
            .get_or_create_decode_graph(512, 1)
            .expect("alloc graph");

        let token_id = 9u32;
        // Warmup before capture
        chameleon
            .forward_capture(&mut graph, token_id)
            .expect("warmup 1");
        chameleon
            .forward_capture(&mut graph, token_id)
            .expect("warmup 2");

        graph.begin_capture().expect("begin capture");
        chameleon
            .forward_capture(&mut graph, token_id)
            .expect("forward capture");
        graph.end_capture().expect("end capture");

        chameleon
            .forward_replay(&mut graph, token_id)
            .expect("replay token");
        dev.synchronize();

        let logits_storage = graph.logits_device_storage();
        let rocm_st = logits_storage
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("RocmStorage");
        let host_bytes = rocm_st.copy_to_host().expect("copy_to_host");
        let host_logits: &[f32] = unsafe {
            std::slice::from_raw_parts(host_bytes.as_ptr() as *const f32, host_bytes.len() / 4)
        };

        assert_eq!(host_logits.len(), cfg.vocab_size);
        for (i, &val) in host_logits.iter().enumerate() {
            assert!(val.is_finite(), "Chameleon logit {i} is not finite: {val}");
        }
    }

    // ─── Thin Llama wrapper: dispatcher + capture/replay through the wrapper ───
    #[test]
    fn llama_wrapper_dispatch_and_graph_replay() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        let (llama, cfg) = make_test_llama(&dev, 0, false);

        // Dispatcher: the wrapper resolves, the inner type does not (it is
        // matched by name in run.rs before the wrapper arm).
        let wrapper = crate::olmo::Olmo {
            cfg: crate::olmo::OlmoConfig {
                vocab_size: cfg.vocab_size,
                hidden_size: cfg.hidden_size,
                num_heads: cfg.num_heads,
                num_kv_heads: cfg.num_kv_heads,
                head_dim: cfg.head_dim,
                num_layers: cfg.num_layers,
                intermediate_size: cfg.intermediate_size,
                max_seq_len: cfg.max_seq_len,
                rope_theta: cfg.rope_theta,
                rms_norm_eps: cfg.rms_norm_eps,
            },
            device: Device::Rocm(0),
            inner: llama,
        };
        let any: &dyn std::any::Any = &wrapper;
        let dg = super::llama_wrapper_graph_model(any)
            .expect("wrapper must resolve to DecodeGraphModel");

        let mut graph = dg.get_or_create_decode_graph(512, 1).expect("alloc graph");
        let token = 9u32;
        dg.forward_capture(&mut graph, token).expect("warmup 1");
        dg.forward_capture(&mut graph, token).expect("warmup 2");
        graph.begin_capture().expect("begin capture");
        dg.forward_capture(&mut graph, token).expect("capture");
        graph.end_capture().expect("end capture");
        dg.forward_replay(&mut graph, token).expect("replay");
        dev.synchronize();

        let rocm_st = graph
            .logits_device_storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("RocmStorage");
        let host = rocm_st.copy_to_host().expect("copy_to_host");
        assert!(!host.is_empty(), "no logits after replay");
    }

    fn make_test_llama_moe(dev: &RocmDevice) -> (Llama, crate::model::LlamaConfig) {
        let (mut llama, cfg) = make_test_llama(dev, 0, false);
        let num_experts = 4;
        let top_k = 2;
        let hidden_size = cfg.hidden_size;
        let intermediate_size = cfg.intermediate_size;
        for (i, layer) in llama.layers.iter_mut().enumerate() {
            layer.ffn_disabled = true;
            let seed = (i as u64) * 1000 + 40;
            let router_gate = test_linear(dev, 0, num_experts, hidden_size, seed + 20);
            let router = MoeRouter::new(
                router_gate,
                RouterKind::SoftmaxTopK,
                top_k,
                num_experts,
                None,
            );
            let mut egate = Vec::new();
            let mut eup = Vec::new();
            let mut edown = Vec::new();
            for e in 0..num_experts {
                let eseed = seed + 30 + (e as u64) * 10;
                egate.push(test_linear(
                    dev,
                    0,
                    intermediate_size,
                    hidden_size,
                    eseed + 1,
                ));
                eup.push(test_linear(
                    dev,
                    0,
                    intermediate_size,
                    hidden_size,
                    eseed + 2,
                ));
                edown.push(test_linear(
                    dev,
                    0,
                    hidden_size,
                    intermediate_size,
                    eseed + 3,
                ));
            }
            let moe_ffn = MoeFfn::new(
                router,
                ExpertBank::from_linears(egate, eup, edown),
                None,
                1.0,
            );
            llama.moe_blocks[i] = Some(MoeBlock {
                ffn_norm: test_norm(dev, 0, hidden_size),
                moe: moe_ffn,
                tp_config: layer.tp_config,
            });
        }
        (llama, cfg)
    }

    fn eager_single_token_logits(model: &Llama, dev: &RocmDevice, token_id: u32) -> Vec<f32> {
        let mut session = SessionInner::new(Device::Rocm(0));
        let input = rocm_tensor(dev, 0, vec![token_id as f32], Shape::new(vec![1, 1]));
        let positions = rocm_tensor(dev, 0, vec![0.0], Shape::new(vec![1, 1]));
        model
            .forward(&mut session, &input, &positions, &[])
            .expect("eager single-token forward")
            .to_vec_f32()
            .expect("eager logits readback")
    }

    #[test]
    fn test_llama_dense_and_moe_graph_match_eager_via_shared_contract() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        unsafe {
            std::env::set_var("GRIM_DECODE_GRAPH", "1");
        }
        let token_id = 17u32;

        let (dense, _) = make_test_llama(&dev, 0, false);
        let dense_eager = eager_single_token_logits(&dense, &dev, token_id);
        assert_graph_matches_eager_single_token(
            &dense,
            &dev,
            token_id,
            &dense_eager,
            "Llama dense",
        );

        let (moe, _) = make_test_llama_moe(&dev);
        let moe_eager = eager_single_token_logits(&moe, &dev, token_id);
        assert_graph_matches_eager_single_token(&moe, &dev, token_id, &moe_eager, "Llama MoE");
    }

    #[test]
    fn test_llama_moe_decode_graph_capture_replay() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = RocmDevice::shared(0);
        unsafe {
            std::env::set_var("GRIM_DECODE_GRAPH", "1");
        }

        let (llama, cfg) = make_test_llama_moe(&dev);

        let mut graph = llama
            .get_or_create_decode_graph(512, 1)
            .expect("alloc decode graph with MoE");
        let token_id = 17u32;

        // Warmup
        llama
            .forward_capture(&mut graph, token_id)
            .expect("warmup 1");
        llama
            .forward_capture(&mut graph, token_id)
            .expect("warmup 2");

        // Capture
        graph.begin_capture().expect("begin capture");
        llama
            .forward_capture(&mut graph, token_id)
            .expect("forward capture");
        graph.end_capture().expect("end capture");

        // Replay
        llama
            .forward_replay(&mut graph, token_id)
            .expect("replay token");
        dev.synchronize();

        let logits_storage = graph.logits_device_storage();
        let rocm_st = logits_storage
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("RocmStorage");
        let host_bytes = rocm_st.copy_to_host().expect("copy_to_host");
        let host_logits: &[f32] = unsafe {
            std::slice::from_raw_parts(host_bytes.as_ptr() as *const f32, host_bytes.len() / 4)
        };

        assert_eq!(host_logits.len(), cfg.vocab_size);
        for (i, &val) in host_logits.iter().enumerate() {
            assert!(
                val.is_finite(),
                "MoE decode graph logit {i} is not finite: {val}"
            );
        }
    }
}

// ─── Xing40 decode-graph support (appended) ───
use crate::xing40::Xing40;

type GBox = Box<dyn BackendStorage>;

fn dev_for_xing40(m: &Xing40) -> Result<Arc<Dev>> {
    match &m.device {
        Device::Rocm(o) => Ok(Dev::shared(*o)),
        _ => Err(grim_core::error::Error::Unimplemented(
            "decode graph needs ROCm device".into(),
        )),
    }
}

/// Per-layer capture-safe scratch for one Xing40 decode step. All buffers are
/// allocated once at `get_or_create_decode_graph` (never inside capture);
/// the hc gate vectors live here so `grim_mhc_gates` writes them for the
/// collapse / write-back kernels to read in the same captured stream.
pub struct Xing40GraphScratch {
    /// Stream state: layer i reads `sin[i]` (layer 0's is the seed) and
    /// writes `sout[i]`, which feeds layer i+1.
    pub sin: Vec<GBox>,
    pub sout: Vec<GBox>,
    /// hc input_norm output (`[1, flat]`).
    pub hcn: Vec<GBox>,
    /// hc_fn projection `[1, mix]`.
    pub proj: Vec<GBox>,
    /// Gate vectors, token 0 of the `[*, seq]` token-last layout.
    pub pre: Vec<GBox>,
    pub post: Vec<GBox>,
    pub comb: Vec<GBox>,
    /// Collapse scratch `[1, hidden]`.
    pub col: Vec<GBox>,
    /// q_a LoRA output `[1, q_lora_rank]`.
    pub qlora: Vec<GBox>,
    /// q_b output `[1, nh*(nope+rope_d)]`.
    pub qf: Vec<GBox>,
    /// Split planes: q_nope `[1, nh*nope]`, q_pe `[1, nh*rope_d]`.
    pub qn: Vec<GBox>,
    pub qp: Vec<GBox>,
    /// Absorbed query `[1, nh*rank]` (reused for the decode kernel's
    /// normalized-latent output when W_UV runs as the per-head GEMV).
    pub qabs: Vec<GBox>,
    /// Scale-corrected query planes: the fused MLA decode kernel hardcodes
    /// `1/sqrt(rank + rope_d)` while the model's kq_scale is
    /// Attention output latent `[1, nh * rank]`.
    ///
    /// The fused MLA decode kernel writes its result here, NEVER back into
    /// `qabs`: with `out == q_absorbed`, head `h` writes `[h*vd, h*vd+vd)`
    /// while head `h'` reads `[h'*rank, h'*rank+rank)`, and those windows
    /// overlap (vd=128, rank=512), so heads clobber each other's queries and
    /// every replayed step is garbage.
    pub qattn_latent: Vec<GBox>,
    /// Latent staging: kv_a output `[1, rank+rope_d]`, then the split
    /// c_kv / k_pe planes, then the packed row.
    pub kvstage: Vec<GBox>,
    pub ckv: Vec<GBox>,
    pub kpe: Vec<GBox>,
    pub latent: Vec<GBox>,
    /// Attention output `[1, nh*vd]`.
    pub attn: Vec<GBox>,
    /// Shared-expert scratch (MoE layers): `[1, moe_inter]` x3 + `[1, hidden]`.
    pub shg: Vec<GBox>,
    pub shu: Vec<GBox>,
    pub sha: Vec<GBox>,
    pub sho: Vec<GBox>,
    /// Head mean `[1, hidden]`.
    pub meaned: GBox,
    /// Pre-dequantized F32 hc_fn weights (attn, ffn) — hc_fn ships F16 and
    /// the graph GEMV path wants F32; dequantized once, outside capture.
    pub hc_fn_attn: Vec<grim_tensor::Tensor>,
    pub hc_fn_ffn: Vec<grim_tensor::Tensor>,
    /// Gate bias + scales on device.
    pub hc_base: Vec<GBox>,
    pub hc_scale: Vec<GBox>,
    /// The FFN branch carries its OWN gate bias/scale. Feeding it the attn
    /// branch's (what this did before) rescales every ffn gate; layer 0 hid it
    /// because its `post` gate is ~1e-7, so only the layers with a larger
    /// `post` showed the error.
    /// Snapshot of the ATTENTION branch's gates, taken inside the capture by a
    /// device-to-device copy. `post`/`comb` are overwritten by the FFN's gate
    /// call moments later and cannot be read post-replay, while the warmup
    /// computes its gates from a stale stream - so the attention gates were
    /// the one layer-0 quantity with no observable value at a real prefix.
    /// Snapshot of the attention branch's `o_proj` output, taken before the
    /// FFN reuses `norm_buf`. With the absorb and both gate sets verified,
    /// this is the last unverified input to the attention write-back.
    /// Snapshot of `sin[0]` as layer 0 sees it. Post-replay sin[0] holds the
    /// LAST layer's output, so any oracle needing layer 0's input stream must
    /// read this instead - reading sin[0] late silently produces a reference
    /// ~1900x too large.
    /// Per-layer snapshot of the router's output. `moe_route_experts` /
    /// `moe_route_weights` are single shared buffers that EVERY layer
    /// overwrites, so post-replay they hold the LAST layer's routing; reading
    /// them against an earlier layer's `norm_buf` compares two different
    /// layers and "fails" at rel ~1.6 with nothing wrong in the model.
    pub route_experts_snap: Vec<GBox>,
    pub route_weights_snap: Vec<GBox>,
    pub sin0_snap: Vec<GBox>,
    pub attn_out_snap: Vec<GBox>,
    pub attn_post_snap: Vec<GBox>,
    pub attn_comb_snap: Vec<GBox>,
    pub hc_base_ffn: Vec<GBox>,
    pub hc_scale_ffn: Vec<GBox>,
    /// The checkpoint's rope (base + YaRN), interleaved pairing.
    pub rope_cfg: RopeConfig,
    /// YaRN inv_freq table on device, uploaded once at scratch build — the
    /// capture-safe input for `grim_rope_yarn_pos0`.
    pub rope_inv_freq: Option<GBox>,
    pub mix: usize,
    pub flat: usize,
    pub rank: usize,
    pub rope_d: usize,
    pub nope: usize,
    pub vd: usize,
    pub nh: usize,
    pub hc: usize,
}

/// Build the scratch on `dev` (called once, outside capture).
impl Xing40 {
    /// M2 extraction: the head stage (hc mean, output norm, lm_head), shared
    /// verbatim by `forward_capture`'s tail and the interpreter.
    fn head_xing(
        &self,
        graph: &mut DecodeGraph,
        scratch: &mut Xing40GraphScratch,
        dev: &Dev,
        hc: usize,
    ) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        let h_shape = Shape::new(vec![batch, hidden]);
        // Head: mean the final streams, output_norm, lm_head.
        dev.launch_hc_mean_step(
            scratch.sin[0].as_ref(),
            as_rocm(scratch.meaned.as_ref())?,
            hc,
            hidden,
        )?;
        dev.rms_norm_into(
            scratch.meaned.as_ref(),
            &**self.norm.weight.storage(),
            self.norm.eps,
            as_rocm(scratch.meaned.as_ref())?,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;
        linear_into(
            dev,
            scratch.meaned.as_ref(),
            self.output.weight(),
            &graph.buffers.head_output,
            &graph.buffers.act_q81_buf[0],
        )?;
        Ok(())
    }

    /// M2 extraction: one Xing40 layer's launch body, shared verbatim by
    /// `forward_capture`'s loop and the interpreter's per-node dispatch.
    #[allow(clippy::too_many_arguments)]
    fn launch_layer_body(
        &self,
        i: usize,
        layer: &crate::xing40::Xing40Block,
        emitter: &mut Option<grim_backend_rocm::task_graph::TaskGraphBuilder>,
        capturing: bool,
        buffers: &mut DecodeGraphBuffers,
        scratch: &mut Xing40GraphScratch,
        dev: &Dev,
        stream: *mut std::ffi::c_void,
        hc: usize,
        flat: usize,
    ) -> Result<()> {
        let batch = buffers.batch.max(1);
        let hidden = self.cfg.hidden_size;
        let h_shape = Shape::new(vec![batch, hidden]);
        let cfg = &self.cfg;
        let act = &buffers.act_q81_buf[i];
        // The running stream for this layer. It MUST be sin[i]: the
        // write-back at the end of a layer publishes into sin[i+1] (and
        // the last layer into sin[0] for the head), so sin[i] is the slot
        // this layer reads. It used to read sout[i-1] here while every
        // op below used sout[i] — two different buffers for one value, and
        // sout was never written, so every layer after the first consumed
        // uninitialized memory and the last layer published that NaN back
        // into sin[0].
        let sin: &GBox = &scratch.sin[i];
        // Staging for the attention write-back (see the aliasing note
        // there): sin[i] is this layer's input, sout[i] is the stream
        // after the attention contribution has been folded in.
        let sout: &GBox = &scratch.sout[i];

        // Emitted at the TOP of the layer: the node stands for the whole
        // layer's block (hc gates + collapse + MLA + write-back) and its
        // FFN, whose kind is fixed per layer. True dataflow ends: `sin[i]`
        // is the layer input, the arenas carry its KV, `sout[i]` is the
        // post-attention staging the write-back fills.
        if emitter.is_some() && capturing {
            let ord = dev.ordinal() as u8;
            let blk = grim_backend_rocm::decode_graph_buffers::emit_node_into(
                emitter,
                grim_backend_rocm::task_graph::op::ATTENTION,
                [
                    cfg.qk_rope_head_dim as u32,
                    cfg.num_heads as u32,
                    cfg.kv_lora_rank as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                &[
                    (
                        sin.as_ref()
                            .as_any()
                            .downcast_ref::<grim_backend_rocm::RocmStorage>()
                            .map(|r| r.device_ptr_u64().unwrap_or(0))
                            .unwrap_or(0),
                        sin.as_ref()
                            .as_any()
                            .downcast_ref::<grim_backend_rocm::RocmStorage>()
                            .map(|r| r.bytes() as u64)
                            .unwrap_or(0),
                        grim_backend_rocm::task_graph::arg_role::ACT_IN,
                    ),
                    (
                        buffers.k_arena[i].device_ptr_u64().unwrap_or(0),
                        buffers.k_arena[i].bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::SCRATCH,
                    ),
                    (
                        buffers.v_arena[i].device_ptr_u64().unwrap_or(0),
                        buffers.v_arena[i].bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::SCRATCH,
                    ),
                    (
                        sout.as_ref()
                            .as_any()
                            .downcast_ref::<grim_backend_rocm::RocmStorage>()
                            .map(|r| r.device_ptr_u64().unwrap_or(0))
                            .unwrap_or(0),
                        sout.as_ref()
                            .as_any()
                            .downcast_ref::<grim_backend_rocm::RocmStorage>()
                            .map(|r| r.bytes() as u64)
                            .unwrap_or(0),
                        grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                    ),
                ],
                &[last_emitted_node(emitter)],
                ord,
            );
            let _ = if layer.moe.is_some() {
                grim_backend_rocm::decode_graph_buffers::emit_node_into(
                    emitter,
                    grim_backend_rocm::task_graph::op::MOE_DISPATCH,
                    // params[0] = the expert banks' QuantFormat (the coverage
                    // axis — the MoE's experts are a different format from the
                    // dense linears, and an axis that only saw the dense ones
                    // claimed coverage the model does not have), params[5] =
                    // num_experts, params[6] = top_k — the slots the ring's
                    // MOE binding reads. The expert counts used to sit in
                    // params[0..2], where the format belongs.
                    {
                        let mut p = [0u32; 16];
                        p[0] = layer
                            .moe
                            .as_ref()
                            .and_then(|m| m.experts.first())
                            .map(|e| gemm_quant_param(e.w1.weight()))
                            .unwrap_or(0);
                        p[5] = cfg.n_routed_experts as u32;
                        p[6] = cfg.num_experts_per_tok as u32;
                        p
                    },
                    &[
                        (
                            buffers.moe_route_experts.device_ptr_u64().unwrap_or(0),
                            buffers.moe_route_experts.bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::SCRATCH,
                        ),
                        (
                            buffers.moe_out[i].device_ptr_u64().unwrap_or(0),
                            buffers.moe_out[i].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                        ),
                    ],
                    &[blk],
                    ord,
                )
            } else {
                // The coverage table's QuantFormat axis: the dense lead
                // layers' FFN rides mlp.w2's checkpoint format.
                let ffn_q = layer
                    .mlp
                    .as_ref()
                    .map(|m| gemm_quant_param(m.w2.weight()))
                    .unwrap_or(0);
                grim_backend_rocm::decode_graph_buffers::emit_node_into(
                    emitter,
                    grim_backend_rocm::task_graph::op::GEMM,
                    [ffn_q, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    &[
                        (
                            buffers.activated_buf[i].device_ptr_u64().unwrap_or(0),
                            buffers.activated_buf[i].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::SCRATCH,
                        ),
                        (
                            buffers.norm_buf[i].device_ptr_u64().unwrap_or(0),
                            buffers.norm_buf[i].bytes() as u64,
                            grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                        ),
                    ],
                    &[blk],
                    ord,
                )
            };
        }

        // ── attn hc: gates over the raw stream state ──
        dev.rms_norm_into(
            sin.as_ref(),
            &**layer.attn_hc.input_norm.weight.storage(),
            layer.attn_hc.input_norm.eps,
            as_rocm(scratch.hcn[i].as_ref())?,
            &Shape::new(vec![batch, flat]),
        )
        .map_err(grim_core::error::Error::Tensor)?;
        linear_into(
            &dev,
            as_rocm(scratch.hcn[i].as_ref())?,
            &scratch.hc_fn_attn[i],
            as_rocm(scratch.proj[i].as_ref())?,
            act,
        )?;
        let (iters, geps, cmin, cmax) = layer.attn_hc.gate_consts();
        dev.mhc_gates_launch_into(
            as_rocm(scratch.proj[i].as_ref())?,
            scratch.hc_base[i].as_ref(),
            scratch.hc_scale[i].as_ref(),
            as_rocm(scratch.pre[i].as_ref())?,
            as_rocm(scratch.post[i].as_ref())?,
            as_rocm(scratch.comb[i].as_ref())?,
            batch,
            hc,
            iters,
            geps,
            cmin,
            cmax,
        )?;
        // Snapshot the attention gates before the FFN overwrites them.
        // Capture-safe: a device-to-device copy on the capturing stream,
        // no allocation and no sync.
        {
            let pdst = as_rocm(scratch.attn_post_snap[i].as_ref())?;
            dev.copy_slice_into(pdst, scratch.post[i].as_ref(), 0, hc * batch)?;
            let cdst = as_rocm(scratch.attn_comb_snap[i].as_ref())?;
            dev.copy_slice_into(cdst, scratch.comb[i].as_ref(), 0, hc * hc * batch)?;
        }
        // CAVEAT: this is a WARMUP pass. run.rs runs warmups on UNSEEDED
        // buffers and then re-seeds, so only values UPSTREAM of the
        // attention (embedding, collapse, attn gates, q path) are
        // comparable to an eager run. Anything downstream of the KV
        // attention reads a stale arena and legitimately differs — two
        // rounds of chasing that were wasted before this was written down.
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
            for (lbl, b) in [
                ("post", scratch.post.first()),
                ("comb", scratch.comb.first()),
            ] {
                if let Some(b) = b {
                    if let Ok(st) = as_rocm(b.as_ref()) {
                        if let Ok(v) = st.to_cpu_vec_f32() {
                            if lbl == "comb" {
                                let rows: Vec<f32> = (0..hc)
                                    .map(|h| (0..hc).map(|i| v[h * hc + i]).sum())
                                    .collect();
                                eprintln!("[xing-graph] WARM comb rowsums {rows:?}");
                            } else {
                                eprintln!("[xing-graph] WARM post {v:?}");
                            }
                        }
                    }
                }
            }
        }
        dev.launch_hc_collapse_step(
            // The attention branch reads the layer INPUT. `sout[i]` is the
            // staging buffer the attention write-back fills further down,
            // so it is still zeros at this point.
            sin.as_ref(),
            as_rocm(scratch.pre[i].as_ref())?,
            as_rocm(scratch.col[i].as_ref())?,
            hc,
            hidden,
        )?;
        dev.rms_norm_into(
            as_rocm(scratch.col[i].as_ref())?,
            &**layer.attn_norm.weight.storage(),
            layer.attn_norm.eps,
            as_rocm(scratch.col[i].as_ref())?,
            &h_shape,
        )?;
        // The FFN branch overwrites `col` later in this layer, so the
        // attention-branch value is only observable here. Dump during the
        // WARMUP pass (capturing=false => syncing is legal and the values
        // are real); during the recorded pass this buffer is stale.
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
            if let Ok(st) = as_rocm(scratch.col[0].as_ref()) {
                if let Ok(v) = st.to_cpu_vec_f32() {
                    let r = (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
                    eprintln!(
                        "[xing-graph] WARM attn_in L{i}: n {} rms {r:.4e} head {:?}",
                        v.len(),
                        &v[..v.len().min(4)]
                    );
                }
            }
        }

        if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("pre") {
            return Ok(());
        }
        // ── MLA ──
        let sa = &layer.self_attn;
        let rank = cfg.kv_lora_rank;
        let nope = cfg.qk_nope_head_dim;
        let rope_d = cfg.qk_rope_head_dim;
        let vd = cfg.v_head_dim;
        let nh = cfg.num_heads;
        if let (Some(qa), Some(qn_norm), Some(qb)) = (&sa.q_a_proj, &sa.q_a_layernorm, &sa.q_b_proj)
        {
            linear_into(
                &dev,
                scratch.col[i].as_ref(),
                qa.weight(),
                as_rocm(scratch.qlora[i].as_ref())?,
                act,
            )?;
            dev.rms_norm_into(
                as_rocm(scratch.qlora[i].as_ref())?,
                &**qn_norm.weight.storage(),
                qn_norm.eps,
                as_rocm(scratch.qlora[i].as_ref())?,
                &Shape::new(vec![batch, scratch.qlora[i].shape().dims()[1]]),
            )
            .map_err(grim_core::error::Error::Tensor)?;
            linear_into(
                &dev,
                scratch.qlora[i].as_ref(),
                qb.weight(),
                as_rocm(scratch.qf[i].as_ref())?,
                act,
            )?;
        } else if let Some(ref q_direct) = sa.q_proj_direct {
            linear_into(
                &dev,
                scratch.col[i].as_ref(),
                q_direct.weight(),
                as_rocm(scratch.qf[i].as_ref())?,
                act,
            )?;
        }
        dev.launch_xing_q_split(
            scratch.qf[i].as_ref(),
            as_rocm(scratch.qn[i].as_ref())?,
            as_rocm(scratch.qp[i].as_ref())?,
            nh,
            nope,
            rope_d,
        )?;
        // YARN-CORRECT rope: rope_dev_base_into takes only `base` — no
        // ramp, no mscale — so a YaRN checkpoint rotated by the wrong
        // angles (rms-identical, values permuted; the qrope array diff
        // measured max_abs 0.47 at identical rms). grim_rope_yarn_pos0
        // is the same rotation the eager path's verified kernel does,
        // reading the current position from pos_dev.
        {
            let inv_freq = scratch.rope_inv_freq.as_ref().ok_or_else(|| {
                grim_core::error::Error::Backend("xing40 graph: no device inv_freq table".into())
            })?;
            dev.rope_dev_yarn_pos0_into(
                as_rocm(scratch.qp[i].as_ref())?,
                &buffers.pos_dev,
                as_rocm(inv_freq.as_ref())?,
                as_rocm(scratch.qp[i].as_ref())?,
                &scratch.rope_cfg,
                &Shape::new(vec![batch, nh, rope_d]),
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }
        // A/B the q rope: the graph ropes the whole [1, nh, rope_d] slab
        // in place with rope_dev_base_into; eager ropes ONE HEAD AT A TIME
        // with dev.rope and writes each result back per head. Two
        // implementations of the same rotation - if one folds the YaRN
        // mscale and the other does not, every attention output shifts.
        // `qp` now holds the graph's ANSWER; the pre-rope bytes are
        // re-derived from `qf` through the same q_split the capture used.
        // Warmup only: allocation is capture-poison.
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
            let Ok(got) = as_rocm(scratch.qp[i].as_ref())?.to_cpu_vec_f32() else {
                return Ok(());
            };
            let pre_shape = Shape::new(vec![1, nh * rope_d]);
            let nope_shape = Shape::new(vec![1, nh * nope]);
            let t_pre = dev.zeros(&pre_shape, grim_tensor::DType::F32);
            let t_nope = dev.zeros(&nope_shape, grim_tensor::DType::F32);
            if let (Ok(t_pre), Ok(t_nope)) = (t_pre, t_nope) {
                let t_pre_r: &grim_backend_rocm::RocmStorage =
                    t_pre.as_any().downcast_ref().expect("rocm");
                let t_nope_r: &grim_backend_rocm::RocmStorage =
                    t_nope.as_any().downcast_ref().expect("rocm");
                if dev
                    .launch_xing_q_split(
                        as_rocm(scratch.qf[i].as_ref())?,
                        t_nope_r,
                        t_pre_r,
                        nh,
                        nope,
                        rope_d,
                    )
                    .is_ok()
                {
                    if let Ok(pre) = t_pre.to_cpu_vec_f32() {
                        let pos = vec![buffers.current_pos];
                        let head_shape = Shape::new(vec![1, 1, rope_d]);
                        if let Ok(mut refbuf) = dev.zeros(&pre_shape, grim_tensor::DType::F32) {
                            let mut ok = true;
                            for h in 0..nh {
                                let hs = Shape::new(vec![1, rope_d]);
                                let head_src = match dev.from_cpu(
                                    &pre[h * rope_d..(h + 1) * rope_d],
                                    &hs,
                                    grim_tensor::DType::F32,
                                ) {
                                    Ok(v) => v,
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                };
                                let mut ho = match dev.zeros(&head_shape, grim_tensor::DType::F32) {
                                    Ok(v) => v,
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                };
                                match grim_tensor::AttentionOps::rope(
                                    dev,
                                    head_src.as_ref(),
                                    &pos,
                                    &scratch.rope_cfg,
                                    &head_shape,
                                ) {
                                    Ok((t, _)) => {
                                        if dev
                                            .write_cols(
                                                refbuf.as_mut(),
                                                nh * rope_d,
                                                h * rope_d,
                                                t.as_ref(),
                                                1,
                                                rope_d,
                                            )
                                            .is_err()
                                        {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                                let _ = &mut ho;
                            }
                            if ok {
                                dev.synchronize();
                                if let Ok(b) = refbuf.to_cpu_vec_f32() {
                                    let md = got
                                        .iter()
                                        .zip(b.iter())
                                        .map(|(x, y)| (x - y).abs())
                                        .fold(0.0f32, f32::max);
                                    let rg = (got.iter().map(|x| x * x).sum::<f32>()
                                        / got.len().max(1) as f32)
                                        .sqrt();
                                    eprintln!(
                                        "[xing-graph] QROPE in_place_vs_perhead: max_abs {md:.4e} rel {:.4e} rms {rg:.4e}",
                                        md as f64 / (rg as f64).max(1e-12)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        // Absorb W_UK into the nope plane (F32 bank cache, [nh*rank, nope]).
        if let Some(w_uk) = sa.w_kc_device(0)? {
            dev.launch_xing_q_absorb(
                as_rocm(scratch.qn[i].as_ref())?,
                w_uk,
                as_rocm(scratch.qabs[i].as_ref())?,
                nh,
                rank,
                nope,
            )?;
        } else {
            return Err(grim_core::error::Error::Backend(
                "xing40 graph: no device W_UK cache".into(),
            ));
        }
        // KV latent: project, norm c_kv, rope k_pe, pack, append.
        linear_into(
            &dev,
            scratch.col[i].as_ref(),
            sa.kv_a_proj.weight(),
            as_rocm(scratch.kvstage[i].as_ref())?,
            act,
        )?;
        dev.launch_xing_q_split(
            scratch.kvstage[i].as_ref(),
            as_rocm(scratch.ckv[i].as_ref())?,
            as_rocm(scratch.kpe[i].as_ref())?,
            1,
            rank,
            rope_d,
        )?;
        dev.rms_norm_into(
            as_rocm(scratch.ckv[i].as_ref())?,
            &**sa.kv_a_layernorm.weight.storage(),
            sa.kv_a_layernorm.eps,
            as_rocm(scratch.ckv[i].as_ref())?,
            &Shape::new(vec![batch, rank]),
        )
        .map_err(grim_core::error::Error::Tensor)?;
        // Same yarn-correct rope for k_pe (see the q rope note above).
        {
            let inv_freq = scratch.rope_inv_freq.as_ref().ok_or_else(|| {
                grim_core::error::Error::Backend("xing40 graph: no device inv_freq table".into())
            })?;
            dev.rope_dev_yarn_pos0_into(
                as_rocm(scratch.kpe[i].as_ref())?,
                &buffers.pos_dev,
                as_rocm(inv_freq.as_ref())?,
                as_rocm(scratch.kpe[i].as_ref())?,
                &scratch.rope_cfg,
                &Shape::new(vec![batch, 1, rope_d]),
            )
            .map_err(grim_core::error::Error::Tensor)?;
        }
        dev.launch_xing_pack_latent(
            as_rocm(scratch.ckv[i].as_ref())?,
            as_rocm(scratch.kpe[i].as_ref())?,
            as_rocm(scratch.latent[i].as_ref())?,
            rank,
            rope_d,
        )?;
        grim_backend_rocm::launch_kv_append_batch(
            &dev,
            &buffers.k_arena[i],
            as_rocm(scratch.latent[i].as_ref())?,
            &buffers.pos_dev,
            rank + rope_d,
            1,
            batch,
            buffers.max_ctx * (rank + rope_d),
            grim_backend_rocm::KvRingPolicy::UNLIMITED,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("latent kv_append: {e}")))?;
        // Latent-space attention over the LIVE length (pos_dev + 1); the
        // normalized latent lands in qabs and W_UV runs as the per-head
        // GEMV into attn.
        // The softmax denominator is handed to the kernel rather than
        // applied by a separate elementwise pass over q. The kernel's
        // default is 1/sqrt(rank + rope_d); this model folds a YaRN
        // attention_factor^2 against the *nope + rope* width instead.
        // Issuing that extra `grim_mul_scalar` inside the capture bracket
        // hangs the capture dead - bisected with GRIM_KQ_PRESCALE: it hangs
        // even writing in place into qabs/qp (mode 4), so it is the launch
        // in the bracket, not the destination buffers.
        let mscale = cfg.rope_yarn.map(|y| y.attention_factor).unwrap_or(1.0f32);
        let inv_sqrt_d = mscale * mscale / ((nope + rope_d) as f32).sqrt();
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            eprintln!(
                "[xing-graph] SCALE mscale {mscale:.6} nope {nope} rope_d {rope_d} inv_sqrt_d {inv_sqrt_d:.6e} cfg_yarn {:?}",
                cfg.rope_yarn.is_some()
            );
        }
        if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("append") {
            return Ok(());
        }
        dev.launch_mla_absorbed_decode_scaled(
            as_rocm(scratch.qabs[i].as_ref())?,
            as_rocm(scratch.qp[i].as_ref())?,
            &buffers.k_arena[i],
            None,
            as_rocm(scratch.qattn_latent[i].as_ref())?,
            nh,
            rank,
            rope_d,
            vd,
            buffers.max_ctx.max(1),
            0,
            0,
            Some(&buffers.pos_dev),
            inv_sqrt_d,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("mla_absorbed_decode: {e}")))?;
        if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("mlaout") {
            return Ok(());
        }
        // A/B the value up-projection: `xing_q_absorb` (what the graph
        // uses) vs a per-head matmul (what eager uses) over the SAME
        // latent and the SAME w_vc. Both sides are computed here, so
        // neither depends on a buffer that has not been written yet.
        // Warmup only: allocating is capture-poison.
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            if let Some(w_vc) = sa.w_vc_device(0)? {
                let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
                let lat = as_rocm(scratch.qattn_latent[i].as_ref())?;
                let w_r = as_rocm(w_vc)?;
                let attn_shape = Shape::new(vec![1, nh * vd]);
                if let (Ok(mut mm), Ok(xg)) = (
                    dev.zeros(&attn_shape, grim_tensor::DType::F32),
                    dev.zeros(&attn_shape, grim_tensor::DType::F32),
                ) {
                    let mm_m: &mut dyn grim_tensor::BackendStorage = mm.as_mut();
                    let xg_r: &grim_backend_rocm::RocmStorage =
                        xg.as_any().downcast_ref().expect("rocm");
                    dev.launch_xing_q_absorb(lat, w_r, xg_r, nh, vd, rank).ok();
                    // Each head's [1, vd] must land at column h*vd, not
                    // overwrite the whole buffer - matmul_into writes the
                    // full `out`, so stage per head and write_cols it in.
                    let head_shape = Shape::new(vec![1, vd]);
                    let mut ok = dev.zeros(&head_shape, grim_tensor::DType::F32).is_ok();
                    if ok {
                        for h in 0..nh {
                            let tmp = match dev.zeros(&head_shape, grim_tensor::DType::F32) {
                                Ok(t) => t,
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            };
                            let tmp_r: &grim_backend_rocm::RocmStorage =
                                tmp.as_any().downcast_ref().expect("rocm");
                            let lat_h = dev.narrow_cols(
                                lat,
                                nh * rank,
                                h * rank,
                                1,
                                rank,
                                &Shape::new(vec![1, rank]),
                            );
                            let w_h =
                                dev.narrow_rows(w_r, h * vd, vd, rank, &Shape::new(vec![vd, rank]));
                            if let (Ok((l, _)), Ok((w, _))) = (lat_h, w_h) {
                                if dev.matmul_into(l.as_ref(), w.as_ref(), tmp_r).is_err() {
                                    ok = false;
                                    break;
                                }
                                if dev.write_cols(mm_m, nh * vd, h * vd, tmp_r, 1, vd).is_err() {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        dev.synchronize();
                        if let (Ok(a), Ok(b)) = (xg.to_cpu_vec_f32(), mm.to_cpu_vec_f32()) {
                            let md = a
                                .iter()
                                .zip(b.iter())
                                .map(|(x, y)| (x - y).abs())
                                .fold(0.0f32, f32::max);
                            let ra = (a.iter().map(|x| x * x).sum::<f32>() / a.len().max(1) as f32)
                                .sqrt();
                            eprintln!(
                                "[xing-graph] ABSORB xing_vs_matmul: max_abs {md:.4e} rel {:.4e} rms {ra:.4e}",
                                md / ra.max(1e-12)
                            );
                        }
                    }
                }
            }
        }
        if let Some(w_vc) = sa.w_vc_device(0)? {
            if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("mla") {
                return Ok(());
            }
            dev.launch_xing_q_absorb(
                as_rocm(scratch.qattn_latent[i].as_ref())?,
                w_vc,
                as_rocm(scratch.attn[i].as_ref())?,
                nh,
                vd,
                rank,
            )?;
        } else {
            return Err(grim_core::error::Error::Backend(
                "xing40 graph: no device W_VC cache".into(),
            ));
        }
        if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("absorb") {
            return Ok(());
        }
        linear_into(
            &dev,
            scratch.attn[i].as_ref(),
            sa.o_proj.weight(),
            &buffers.norm_buf[i],
            act,
        )?;
        // Snapshot o_proj's output before the FFN reuses norm_buf.
        {
            let dst = as_rocm(scratch.attn_out_snap[i].as_ref())?;
            dev.copy_slice_into(dst, &buffers.norm_buf[i], 0, hidden)?;
        }
        // Host oracle for the Q4_K o_proj. `fused_quant_gemm` cannot be
        // A/B'd in-process (it deadlocks the warmup), so dequantize the
        // weight on the host and compute the GEMV directly: that is ground
        // truth for BOTH paths, and tells us whether the graph's result is
        // right or merely different. First 512 outputs only - a full
        // 3584x4096 host GEMV is minutes in a debug build.
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
            let n_out = 512.min(hidden);
            if let (Ok(a), Ok(w), Ok(nb)) = (
                as_rocm(scratch.attn[i].as_ref())?.to_cpu_vec_f32(),
                sa.o_proj.weight().to_vec_f32(),
                as_rocm(&buffers.norm_buf[i]).unwrap().to_cpu_vec_f32(),
            ) {
                let k = a.len();
                let mut max_abs = 0.0f32;
                let mut ref_rms = 0.0f64;
                for j in 0..n_out {
                    let mut acc = 0.0f32;
                    for c in 0..k {
                        acc += a[c] * w[j * k + c];
                    }
                    ref_rms += (acc as f64) * (acc as f64);
                    let d = (acc - nb[j]).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                }
                ref_rms = (ref_rms / n_out as f64).sqrt();
                let got_rms =
                    (nb[..n_out].iter().map(|x| x * x).sum::<f32>() / n_out as f32).sqrt();
                eprintln!(
                    "[xing-graph] OPROJ vs HOST oracle: max_abs {max_abs:.4e} rel {:.4e} ref_rms {ref_rms:.4e} got_rms {got_rms:.4e}",
                    max_abs as f64 / ref_rms.max(1e-12)
                );
                // Same product through the fused-dequant leg, which takes
                // F32 A instead of quantizing it to Q8_1. If this lands at
                // ~1e-6 while the dot4 leg sits at ~6e-3, the Q8_1
                // ACTIVATION quantization is the entire error.
                if let (Ok(attn_r), Ok(o_ws2)) = (
                    as_rocm(scratch.attn[i].as_ref()),
                    as_rocm(sa.o_proj.weight().storage().as_ref()),
                ) {
                    if let Ok(fb) = dev.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)
                    {
                        let fb_r: &grim_backend_rocm::RocmStorage =
                            fb.as_any().downcast_ref().expect("rocm");
                        if dev
                            .launch_fused_dequant_gemm_q4k_for_ab(
                                attn_r,
                                o_ws2,
                                fb_r,
                                1,
                                hidden,
                                nh * vd,
                            )
                            .is_ok()
                        {
                            dev.synchronize();
                            if let Ok(b) = fb.to_cpu_vec_f32() {
                                let mut md2 = 0.0f32;
                                for j in 0..n_out.min(hidden) {
                                    let mut acc = 0.0f32;
                                    for c in 0..(nh * vd) {
                                        acc += a[c] * w[j * (nh * vd) + c];
                                    }
                                    let d = (acc - b[j]).abs();
                                    if d > md2 {
                                        md2 = d;
                                    }
                                }
                                eprintln!(
                                    "[xing-graph] OPROJ fused-dequant vs HOST oracle: max_abs {md2:.4e} rel {:.4e}",
                                    md2 as f64 / ref_rms.max(1e-12)
                                );
                            }
                        }
                    }
                }
            }
        }
        if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("oproj") {
            return Ok(());
        }
        // The out buffer must NOT alias the streams input. The kernel's
        // thread (h,d) writes element (h,d) while EVERY thread (i,d)
        // reads element (h,d), so in-place corrupts the row another head
        // is still reading — measured as all-NaN streams on every replay.
        // sout[i] is that staging buffer; the FFN branch below reads it.
        dev.launch_hc_write_back_step(
            &buffers.norm_buf[i],
            as_rocm(scratch.post[i].as_ref())?,
            as_rocm(scratch.comb[i].as_ref())?,
            sin.as_ref(),
            as_rocm(scratch.sout[i].as_ref())?,
            hc,
            hidden,
        )?;

        if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("attn") {
            return Ok(());
        }
        // HOST ORACLE for the attention write-back. Placed HERE on purpose:
        // `post`/`comb` are overwritten by the FFN's gate call moments
        // later, so an oracle further down compares the attention
        // write-back against the FFN's gates and reports garbage (it
        // reported rel 4.5 that way before this note existed).
        //   out[h*hidden+d] = post[h]*y[d] + sum_i comb[h*hc+i]*s[i*hidden+d]
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
            let sv = as_rocm(scratch.sin[i].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            let nb = as_rocm(&buffers.norm_buf[i]).and_then(|s| s.to_cpu_vec_f32());
            let pv = as_rocm(scratch.post[i].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            let cv = as_rocm(scratch.comb[i].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            let ov = as_rocm(scratch.sout[i].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            if let (Ok(sinv), Ok(nb), Ok(postv), Ok(combv), Ok(soutv)) = (sv, nb, pv, cv, ov) {
                let (mut md, mut rr) = (0.0f32, 0.0f64);
                for d in 0..hidden {
                    for h in 0..hc {
                        let mut acc = postv[h] * nb[d];
                        for k in 0..hc {
                            acc += combv[h * hc + k] * sinv[k * hidden + d];
                        }
                        let diff = (acc - soutv[h * hidden + d]).abs();
                        if diff > md {
                            md = diff;
                        }
                        rr += (acc as f64) * (acc as f64);
                    }
                }
                rr = (rr / (hc * hidden) as f64).sqrt();
                let rg =
                    (soutv.iter().map(|x| x * x).sum::<f32>() / soutv.len().max(1) as f32).sqrt();
                let rms = |v: &Vec<f32>| {
                    (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt()
                };
                eprintln!(
                    "[xing-graph] WB inputs rms: sin {:.4e} nb {:.4e} post {:?} comb {:.4e} sout {:.4e}",
                    rms(&sinv),
                    rms(&nb),
                    &postv[..hc.min(postv.len())],
                    rms(&combv),
                    rg
                );
                eprintln!(
                    "[xing-graph] ATTN WRITEBACK vs HOST oracle: max_abs {md:.4e} rel {:.4e} ref_rms {rr:.4e} got_rms {rg:.4e}",
                    md as f64 / rr.max(1e-12)
                );
            }
        }
        // ── ffn hc ──
        // Reads the stream the attention write-back just produced.
        dev.rms_norm_into(
            sout.as_ref(),
            &**layer.ffn_hc.input_norm.weight.storage(),
            layer.ffn_hc.input_norm.eps,
            as_rocm(scratch.hcn[i].as_ref())?,
            &Shape::new(vec![batch, flat]),
        )
        .map_err(grim_core::error::Error::Tensor)?;
        linear_into(
            &dev,
            scratch.hcn[i].as_ref(),
            &scratch.hc_fn_ffn[i],
            as_rocm(scratch.proj[i].as_ref())?,
            act,
        )?;
        let (iters, geps, cmin, cmax) = layer.ffn_hc.gate_consts();
        dev.mhc_gates_launch_into(
            as_rocm(scratch.proj[i].as_ref())?,
            // The FFN branch's OWN bias/scale, matching eager's
            // `self.ffn_hc.gates_d2d` — not the attention branch's.
            scratch.hc_base_ffn[i].as_ref(),
            scratch.hc_scale_ffn[i].as_ref(),
            as_rocm(scratch.pre[i].as_ref())?,
            as_rocm(scratch.post[i].as_ref())?,
            as_rocm(scratch.comb[i].as_ref())?,
            batch,
            hc,
            iters,
            geps,
            cmin,
            cmax,
        )?;
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
            // Same warmup caveat as above: the FFN proj reads a stream
            // built on a stale KV arena.
            if let Some(b) = scratch.proj.first() {
                if let Ok(st) = as_rocm(b.as_ref()) {
                    if let Ok(v) = st.to_cpu_vec_f32() {
                        let r =
                            (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
                        eprintln!(
                            "[xing-graph] WARMFFN proj rms {r:.4e} head {:?}",
                            &v[..6.min(v.len())]
                        );
                    }
                }
            }
            if let Some(b) = scratch.comb.first() {
                if let Ok(st) = as_rocm(b.as_ref()) {
                    if let Ok(v) = st.to_cpu_vec_f32() {
                        let rows: Vec<f32> = (0..hc)
                            .map(|h| (0..hc).map(|i| v[h * hc + i]).sum())
                            .collect();
                        eprintln!("[xing-graph] WARMFFN comb rowsums {rows:?}");
                    }
                }
            }
            if let Some(b) = scratch.post.first() {
                if let Ok(st) = as_rocm(b.as_ref()) {
                    if let Ok(v) = st.to_cpu_vec_f32() {
                        eprintln!("[xing-graph] WARMFFN post {v:?}");
                    }
                }
            }
            if let Some(b) = scratch.col.first() {
                if let Ok(st) = as_rocm(b.as_ref()) {
                    if let Ok(v) = st.to_cpu_vec_f32() {
                        let r =
                            (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
                        eprintln!(
                            "[xing-graph] WARMFFN ffn_in n {} rms {r:.4e} head {:?}",
                            v.len(),
                            &v[..4.min(v.len())]
                        );
                    }
                }
            }
        }
        // The FFN branch reads the stream the ATTENTION write-back just
        // produced (`sout[i]`), not the layer input (`sin[i]`) — a replace-all
        // had flattened both collapses onto `sin`, which the near-zero `post`
        // gate of layer 0 hid until layer 1's larger gate exposed it.
        dev.launch_hc_collapse_step(
            sout.as_ref(),
            as_rocm(scratch.pre[i].as_ref())?,
            as_rocm(scratch.col[i].as_ref())?,
            hc,
            hidden,
        )?;
        dev.rms_norm_into(
            as_rocm(scratch.col[i].as_ref())?,
            &**layer.ffn_norm.weight.storage(),
            layer.ffn_norm.eps,
            as_rocm(scratch.col[i].as_ref())?,
            &h_shape,
        )
        .map_err(grim_core::error::Error::Tensor)?;

        // ── FFN branch: dense SwiGLU or noaux_tc MoE ──
        if let Some(ref mlp) = layer.mlp {
            linear_into(
                &dev,
                scratch.col[i].as_ref(),
                mlp.w1.weight(),
                &buffers.gate_buf[i],
                act,
            )?;
            linear_into(
                &dev,
                scratch.col[i].as_ref(),
                mlp.w3.weight(),
                &buffers.up_buf[i],
                act,
            )?;
            dev.silu_mul_into(
                &buffers.gate_buf[i],
                &buffers.up_buf[i],
                &buffers.activated_buf[i],
            )
            .map_err(grim_core::error::Error::Tensor)?;
            linear_into(
                &dev,
                &buffers.activated_buf[i],
                mlp.w2.weight(),
                &buffers.norm_buf[i],
                act,
            )?;
        } else if let Some(ref moe) = layer.moe {
            linear_into(
                &dev,
                as_rocm(scratch.col[i].as_ref())?,
                moe.gate.weight(),
                &buffers.moe_gate_logits[i],
                act,
            )?;
            let bias = moe.correction_bias_dev.as_ref().and_then(|b| {
                b.storage()
                    .as_any()
                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
            });
            dev.moe_route_topk_on_device(
                &buffers.moe_gate_logits[i],
                bias,
                &buffers.moe_route_tokens,
                &buffers.moe_route_experts,
                &buffers.moe_route_weights,
                batch,
                cfg.n_routed_experts,
                moe.num_experts_per_tok,
                2,    // sigmoid + e_score_correction_bias (noaux_tc)
                true, // xing4_0.expert_weights_norm
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("moe route: {e}")))?;

            // Snapshot this layer's routing before the next layer
            // overwrites the shared buffers.
            {
                let n = batch * moe.num_experts_per_tok;
                let e = as_rocm(scratch.route_experts_snap[i].as_ref())?;
                dev.copy_slice_into(e, &buffers.moe_route_experts, 0, n)?;
                let w = as_rocm(scratch.route_weights_snap[i].as_ref())?;
                dev.copy_slice_into(w, &buffers.moe_route_weights, 0, n)?;
            }
            // HOST ORACLE for the noaux_tc routing, at the first MoE
            // layer. Independent of the device kernel: sigmoid the gate
            // logits, select the top-k on (sigmoid + correction bias),
            // and normalise the selected sigmoid scores. If the graph
            // picks different experts than eager, nothing downstream can
            // agree - and layers 2..39 are all moe+shared, so this is the
            // first thing to check once layer 0 is oracle-verified.
            if i == 2 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
                let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
                let gl = as_rocm(&buffers.moe_gate_logits[i]).and_then(|s| s.to_cpu_vec_f32());
                let bs = match bias {
                    Some(b) => match as_rocm(b) {
                        Ok(r) => r.to_cpu_vec_f32().ok(),
                        Err(_) => None,
                    },
                    None => None,
                };
                // u32, NOT f32: reading it with to_cpu_vec_f32 reports
                // zeros and looks exactly like a routing bug.
                let de = as_rocm(&buffers.moe_route_experts).and_then(|s| s.to_cpu_vec_u32());
                let dw = as_rocm(&buffers.moe_route_weights).and_then(|s| s.to_cpu_vec_f32());
                eprintln!(
                    "[xing-graph] ROUTING probe L2: logits_ok {} bias_ok {} experts_ok {:?} w_ok {}",
                    gl.is_ok(),
                    bs.is_some(),
                    de.as_ref().map(|v| &v[..4.min(v.len())]),
                    dw.is_ok()
                );
                if let (Ok(gl), Some(bs), Ok(de), Ok(dw)) = (gl, bs, de, dw) {
                    let ne = gl.len();
                    let sig: Vec<f32> = gl.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
                    let mut order: Vec<usize> = (0..ne).collect();
                    order.sort_by(|a, b| {
                        (sig[*b] + bs[*b])
                            .partial_cmp(&(sig[*a] + bs[*a]))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let sel: Vec<usize> = order
                        .iter()
                        .take(moe.num_experts_per_tok)
                        .copied()
                        .collect();
                    let sum: f32 = sel.iter().map(|j| sig[*j]).sum();
                    let dev_sel: Vec<usize> = de
                        .iter()
                        .take(moe.num_experts_per_tok)
                        .map(|v| *v as usize)
                        .collect();
                    let _ = &dev_sel;
                    let devs: Vec<f32> = dw.iter().take(moe.num_experts_per_tok).copied().collect();
                    let same_set = sel.iter().filter(|j| dev_sel.contains(j)).count();
                    eprintln!(
                        "[xing-graph] ROUTING oracle: dev_experts {dev_sel:?} dev_w {:?} | host_experts {sel:?} host_w {:?} | overlap {same_set}/{}",
                        devs.iter().map(|w| format!("{w:.4}")).collect::<Vec<_>>(),
                        sel.iter()
                            .map(|j| format!("{:.4}", sig[*j] / sum))
                            .collect::<Vec<_>>(),
                        moe.num_experts_per_tok
                    );
                }
            }
            // Arm 1 — native K-quant (zero extra VRAM): PEEK the pointer
            // arrays prewarmed at pool build; a miss must not upload
            // inside the capture bracket.
            let kq = crate::shared_moe::peek_kq_native(&moe.charon_cache);
            // Arm 2 — WhiteCrow stacks (budget-gated). PEEK, never ensure:
            // a miss here must not convert (D2H inside the capture
            // bracket poisons it).
            let wc = crate::shared_moe::peek_whitecrow_stacks(&moe.charon_cache);
            if let Some(kq) = kq {
                let g_ptrs = kq
                    .gate_ptrs
                    .as_any()
                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("kq gate ptrs not RocmStorage".into())
                    })?;
                let u_ptrs = kq
                    .up_ptrs
                    .as_any()
                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("kq up ptrs not RocmStorage".into())
                    })?;
                let d_ptrs = kq
                    .down_ptrs
                    .as_any()
                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("kq down ptrs not RocmStorage".into())
                    })?;
                let col_r = as_rocm(scratch.col[i].as_ref())?;
                dev.moe_fused_dispatch_kq_native_into(
                    col_r,
                    g_ptrs,
                    u_ptrs,
                    d_ptrs,
                    &buffers.moe_route_tokens,
                    &buffers.moe_route_experts,
                    &buffers.moe_route_weights,
                    batch * moe.num_experts_per_tok,
                    &buffers.moe_out[i],
                    hidden,
                    cfg.moe_intermediate_size,
                    moe.routed_scaling_factor,
                    kq.gate_bytes / cfg.moe_intermediate_size as u64,
                    kq.down_bytes / hidden as u64,
                    i32::from(kq.down_q4k),
                )?;
            } else if let Some(wc) = wc {
                let g_wc = wc
                    .gate
                    .as_any()
                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("wc gate not RocmStorage".into())
                    })?;
                let u_wc = wc
                    .up
                    .as_any()
                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("wc up not RocmStorage".into())
                    })?;
                let d_wc = wc
                    .down
                    .as_any()
                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
                    .ok_or_else(|| {
                        grim_core::error::Error::Backend("wc down not RocmStorage".into())
                    })?;
                let col_r = as_rocm(scratch.col[i].as_ref())?;
                dev.moe_fused_dispatch_whitecrow_grouped_into(
                    col_r,
                    g_wc,
                    u_wc,
                    d_wc,
                    &buffers.moe_route_tokens,
                    &buffers.moe_route_experts,
                    &buffers.moe_route_weights,
                    batch * moe.num_experts_per_tok,
                    &buffers.moe_out[i],
                    hidden,
                    cfg.moe_intermediate_size,
                    moe.routed_scaling_factor,
                    wc.gate_stride,
                    wc.down_stride,
                )?;
            } else {
                let experts: Vec<crate::shared_moe::MoeExpert> = moe
                    .experts
                    .iter()
                    .map(|e| crate::shared_moe::MoeExpert {
                        gate: e.w1.clone(),
                        up: e.w3.clone(),
                        down: e.w2.clone(),
                    })
                    .collect();
                let (_, _, _, g, u, d) = crate::shared_moe::ensure_charon_scratch(
                    dev.ordinal(),
                    batch,
                    moe.num_experts_per_tok,
                    &experts,
                    &moe.charon_cache,
                )?;
                let col_r = as_rocm(scratch.col[i].as_ref())?;
                dev.moe_fused_dispatch_resident_routing_into(
                    col_r,
                    g.as_ref(),
                    u.as_ref(),
                    d.as_ref(),
                    &buffers.moe_route_tokens,
                    &buffers.moe_route_experts,
                    &buffers.moe_route_weights,
                    batch * moe.num_experts_per_tok,
                    &buffers.moe_out[i],
                    hidden,
                    cfg.moe_intermediate_size,
                    moe.routed_scaling_factor,
                )?;
            }
            // Shared expert (dense SwiGLU at the shared width) added on top.
            if let Some(ref shared) = moe.shared_experts {
                linear_into(
                    &dev,
                    scratch.col[i].as_ref(),
                    shared.w1.weight(),
                    as_rocm(scratch.shg[i].as_ref())?,
                    act,
                )?;
                linear_into(
                    &dev,
                    scratch.col[i].as_ref(),
                    shared.w3.weight(),
                    as_rocm(scratch.shu[i].as_ref())?,
                    act,
                )?;
                dev.silu_mul_into(
                    scratch.shg[i].as_ref(),
                    scratch.shu[i].as_ref(),
                    as_rocm(scratch.sha[i].as_ref())?,
                )
                .map_err(grim_core::error::Error::Tensor)?;
                linear_into(
                    &dev,
                    scratch.sha[i].as_ref(),
                    shared.w2.weight(),
                    as_rocm(scratch.sho[i].as_ref())?,
                    act,
                )?;
                add_graph(
                    &buffers.moe_out[i],
                    scratch.sho[i].as_ref(),
                    &buffers.norm_buf[i],
                    &dev,
                )?;
            } else {
                publish_into(&dev, &buffers.norm_buf[i], &buffers.moe_out[i])?;
            }
        } else {
            return Err(grim_core::error::Error::Backend(format!(
                "xing40 graph: layer {i} has neither mlp nor moe"
            )));
        }

        if std::env::var("GRIM_XING_STOP").ok().as_deref() == Some("ffn") {
            return Ok(());
        }
        // HOST ORACLE for the dense FFN's w2 GEMV — the last unverified
        // link in layer 0. Every other stage is now either bit-identical
        // to eager or checked against a host oracle, but this one feeds
        // norm_buf straight into the FFN write-back.
        //   out[j] = sum_c activated[c] * w2[j, c]
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            if let Some(mlp) = &layer.mlp {
                let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
                let act = as_rocm(&buffers.activated_buf[i]).and_then(|s| s.to_cpu_vec_f32());
                let w = mlp.w2.weight().to_vec_f32();
                let nb = as_rocm(&buffers.norm_buf[i]).and_then(|s| s.to_cpu_vec_f32());
                if let (Ok(act), Ok(w), Ok(nb)) = (act, w, nb) {
                    let k = act.len();
                    let n_out = 512.min(hidden);
                    let (mut md, mut rr) = (0.0f32, 0.0f64);
                    for jx in 0..n_out {
                        let mut acc = 0.0f32;
                        for c in 0..k {
                            acc += act[c] * w[jx * k + c];
                        }
                        let d = (acc - nb[jx]).abs();
                        if d > md {
                            md = d;
                        }
                        rr += (acc as f64) * (acc as f64);
                    }
                    rr = (rr / n_out as f64).sqrt();
                    let rg = (nb[..n_out].iter().map(|x| x * x).sum::<f32>() / n_out as f32).sqrt();
                    eprintln!(
                        "[xing-graph] DENSE W2 vs HOST oracle: max_abs {md:.4e} rel {:.4e} ref_rms {rr:.4e} got_rms {rg:.4e}",
                        md as f64 / rr.max(1e-12)
                    );
                }
            }
        }
        // ── ffn write-back: streams carry to the next layer ──
        let n_layers = buffers.layer_input.len();
        let dst: &GBox = if i + 1 < n_layers {
            &scratch.sin[i + 1]
        } else {
            &scratch.sin[0] // last layer publishes into the seed slot
        };
        dev.launch_hc_write_back_step(
            &buffers.norm_buf[i],
            as_rocm(scratch.post[i].as_ref())?,
            as_rocm(scratch.comb[i].as_ref())?,
            sout.as_ref(),
            as_rocm(dst.as_ref())?,
            hc,
            hidden,
        )?;
        // HOST ORACLE for the FFN write-back, i.e. sin[1] — the value the
        // per-layer ratio table has tracked since the first session (graph
        // 3.9997e-3 vs eager 4.03218e-3). Same formula as the attention
        // write-back, over sout[i] and the FFN's own gates.
        if i == 0 && !capturing && std::env::var_os("GRIM_XING_TRACE").is_some() {
            let _ = grim_backend_rocm::device::helpers::hip_stream_synchronize(stream);
            let sv = as_rocm(scratch.sout[i].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            let nb = as_rocm(&buffers.norm_buf[i]).and_then(|s| s.to_cpu_vec_f32());
            let pv = as_rocm(scratch.post[i].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            let cv = as_rocm(scratch.comb[i].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            let ov = as_rocm(scratch.sin[1].as_ref()).and_then(|s| s.to_cpu_vec_f32());
            if let (Ok(sinv), Ok(nb), Ok(postv), Ok(combv), Ok(outv)) = (sv, nb, pv, cv, ov) {
                let (mut md, mut rr) = (0.0f32, 0.0f64);
                for d in 0..hidden {
                    for h in 0..hc {
                        let mut acc = postv[h] * nb[d];
                        for k2 in 0..hc {
                            acc += combv[h * hc + k2] * sinv[k2 * hidden + d];
                        }
                        let diff = (acc - outv[h * hidden + d]).abs();
                        if diff > md {
                            md = diff;
                        }
                        rr += (acc as f64) * (acc as f64);
                    }
                }
                rr = (rr / (hc * hidden) as f64).sqrt();
                let rg =
                    (outv.iter().map(|x| x * x).sum::<f32>() / outv.len().max(1) as f32).sqrt();
                let rms = |v: &Vec<f32>| {
                    (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt()
                };
                eprintln!(
                    "[xing-graph] FFNWB inputs rms: sout {:.4e} nb {:.4e} post {:?} comb {:.4e} sin1 {:.4e}",
                    rms(&sinv),
                    rms(&nb),
                    &postv[..hc.min(postv.len())],
                    rms(&combv),
                    rg
                );
                eprintln!(
                    "[xing-graph] FFN WRITEBACK vs HOST oracle: max_abs {md:.4e} rel {:.4e} ref_rms {rr:.4e} got_rms {rg:.4e}",
                    md as f64 / rr.max(1e-12)
                );
            }
        }
        Ok(())
    }
}

fn last_emitted_node(emitter: &Option<grim_backend_rocm::task_graph::TaskGraphBuilder>) -> u32 {
    emitter
        .as_ref()
        .and_then(|b| (b.len() as u32).checked_sub(1))
        .unwrap_or(u32::MAX)
}

fn build_xing_scratch(model: &Xing40, dev: &Dev, batch: usize) -> Result<Xing40GraphScratch> {
    let cfg = &model.cfg;
    let hc = cfg.hc_mult;
    let hidden = cfg.hidden_size;
    let flat = hc * hidden;
    let rank = cfg.kv_lora_rank;
    let rope_d = cfg.qk_rope_head_dim;
    let nope = cfg.qk_nope_head_dim;
    let vd = cfg.v_head_dim;
    let nh = cfg.num_heads;
    let mix = (2 + hc) * hc;
    let n_layers = model.layers.len();
    let moe_inter = cfg.moe_intermediate_size;
    let mut s = Xing40GraphScratch {
        sin: Vec::with_capacity(n_layers),
        sout: Vec::with_capacity(n_layers),
        hcn: Vec::with_capacity(n_layers),
        proj: Vec::with_capacity(n_layers),
        pre: Vec::with_capacity(n_layers),
        post: Vec::with_capacity(n_layers),
        comb: Vec::with_capacity(n_layers),
        col: Vec::with_capacity(n_layers),
        qlora: Vec::with_capacity(n_layers),
        qf: Vec::with_capacity(n_layers),
        qn: Vec::with_capacity(n_layers),
        qp: Vec::with_capacity(n_layers),
        qabs: Vec::with_capacity(n_layers),
        qattn_latent: Vec::with_capacity(n_layers),
        kvstage: Vec::with_capacity(n_layers),
        ckv: Vec::with_capacity(n_layers),
        kpe: Vec::with_capacity(n_layers),
        latent: Vec::with_capacity(n_layers),
        attn: Vec::with_capacity(n_layers),
        shg: Vec::with_capacity(n_layers),
        shu: Vec::with_capacity(n_layers),
        sha: Vec::with_capacity(n_layers),
        sho: Vec::with_capacity(n_layers),
        meaned: dev.zeros(&Shape::new(vec![batch, hidden]), grim_tensor::DType::F32)?,
        hc_fn_attn: Vec::with_capacity(n_layers),
        hc_fn_ffn: Vec::with_capacity(n_layers),
        hc_base: Vec::with_capacity(n_layers),
        hc_scale: Vec::with_capacity(n_layers),
        route_experts_snap: Vec::with_capacity(n_layers),
        route_weights_snap: Vec::with_capacity(n_layers),
        sin0_snap: Vec::with_capacity(1),
        attn_out_snap: Vec::with_capacity(n_layers),
        attn_post_snap: Vec::with_capacity(n_layers),
        attn_comb_snap: Vec::with_capacity(n_layers),
        hc_base_ffn: Vec::with_capacity(n_layers),
        hc_scale_ffn: Vec::with_capacity(n_layers),
        rope_cfg: {
            let mut rc = RopeConfig::new(rope_d, model.layers[0].self_attn.rope.config.base);
            rc.yarn = model.layers[0].self_attn.rope.config.yarn;
            // INTERLEAVED — the pairing every verified path uses (the d2d
            // k_pe NeoX defect is exactly what this must not reintroduce).
            rc.interleaved = true;
            rc
        },
        // YaRN frequency table for the capture-safe `grim_rope_yarn_pos0`
        // launch, uploaded ONCE here (outside capture, stable address). The
        // eager path computes this table per call; the graph path cannot.
        rope_inv_freq: {
            let rope_cfg = &model.layers[0].self_attn.rope.config;
            let (inv_freq, _) = grim_backend_rocm::RocmDevice::yarn_inv_freq_and_mscale(rope_cfg);
            let boxed = dev.from_cpu(
                &inv_freq,
                &Shape::new(vec![inv_freq.len()]),
                grim_tensor::DType::F32,
            )?;
            Some(boxed)
        },
        mix,
        flat,
        rank,
        rope_d,
        nope,
        vd,
        nh,
        hc,
    };
    for layer in &model.layers {
        s.sin
            .push(dev.zeros(&Shape::new(vec![batch, flat]), grim_tensor::DType::F32)?);
        s.sout
            .push(dev.zeros(&Shape::new(vec![batch, flat]), grim_tensor::DType::F32)?);
        s.hcn
            .push(dev.zeros(&Shape::new(vec![batch, flat]), grim_tensor::DType::F32)?);
        s.proj
            .push(dev.zeros(&Shape::new(vec![batch, mix]), grim_tensor::DType::F32)?);
        s.pre
            .push(dev.zeros(&Shape::new(vec![hc, batch]), grim_tensor::DType::F32)?);
        s.post
            .push(dev.zeros(&Shape::new(vec![hc, batch]), grim_tensor::DType::F32)?);
        s.sin0_snap
            .push(dev.zeros(&Shape::new(vec![batch, flat]), grim_tensor::DType::F32)?);
        s.route_experts_snap.push(dev.zeros(
            &Shape::new(vec![batch * cfg.n_routed_experts.max(1)]),
            grim_tensor::DType::U32,
        )?);
        s.route_weights_snap.push(dev.zeros(
            &Shape::new(vec![batch * cfg.n_routed_experts.max(1)]),
            grim_tensor::DType::F32,
        )?);
        s.attn_out_snap
            .push(dev.zeros(&Shape::new(vec![batch, hidden]), grim_tensor::DType::F32)?);
        s.attn_post_snap
            .push(dev.zeros(&Shape::new(vec![hc, batch]), grim_tensor::DType::F32)?);
        s.attn_comb_snap
            .push(dev.zeros(&Shape::new(vec![hc * hc, batch]), grim_tensor::DType::F32)?);
        s.comb
            .push(dev.zeros(&Shape::new(vec![hc * hc, batch]), grim_tensor::DType::F32)?);
        s.col
            .push(dev.zeros(&Shape::new(vec![batch, hidden]), grim_tensor::DType::F32)?);
        let qlora_w = layer
            .self_attn
            .q_a_proj
            .as_ref()
            .map(|p| p.weight.shape().dim(0).unwrap_or(0))
            .unwrap_or(0);
        s.qlora.push(dev.zeros(
            &Shape::new(vec![batch, qlora_w.max(1)]),
            grim_tensor::DType::F32,
        )?);
        s.qf.push(dev.zeros(
            &Shape::new(vec![batch, nh * (nope + rope_d)]),
            grim_tensor::DType::F32,
        )?);
        s.qn.push(dev.zeros(&Shape::new(vec![batch, nh * nope]), grim_tensor::DType::F32)?);
        s.qp.push(dev.zeros(
            &Shape::new(vec![batch, nh * rope_d]),
            grim_tensor::DType::F32,
        )?);
        s.qabs
            .push(dev.zeros(&Shape::new(vec![batch, nh * rank]), grim_tensor::DType::F32)?);
        s.qattn_latent
            .push(dev.zeros(&Shape::new(vec![batch, nh * rank]), grim_tensor::DType::F32)?);
        s.kvstage.push(dev.zeros(
            &Shape::new(vec![batch, rank + rope_d]),
            grim_tensor::DType::F32,
        )?);
        s.ckv
            .push(dev.zeros(&Shape::new(vec![batch, rank]), grim_tensor::DType::F32)?);
        s.kpe
            .push(dev.zeros(&Shape::new(vec![batch, rope_d]), grim_tensor::DType::F32)?);
        s.latent.push(dev.zeros(
            &Shape::new(vec![batch, rank + rope_d]),
            grim_tensor::DType::F32,
        )?);
        s.attn
            .push(dev.zeros(&Shape::new(vec![batch, nh * vd]), grim_tensor::DType::F32)?);
        s.shg
            .push(dev.zeros(&Shape::new(vec![batch, moe_inter]), grim_tensor::DType::F32)?);
        s.shu
            .push(dev.zeros(&Shape::new(vec![batch, moe_inter]), grim_tensor::DType::F32)?);
        s.sha
            .push(dev.zeros(&Shape::new(vec![batch, moe_inter]), grim_tensor::DType::F32)?);
        s.sho
            .push(dev.zeros(&Shape::new(vec![batch, hidden]), grim_tensor::DType::F32)?);
        // Pre-dequant the F16 hc_fn weights to F32 device tensors (once).
        for (hc_mod, sink) in [
            (&layer.attn_hc, &mut s.hc_fn_attn),
            (&layer.ffn_hc, &mut s.hc_fn_ffn),
        ] {
            let w = hc_mod.hc_fn_weight();
            let v = w.to_vec_f32()?;
            let st = dev.from_cpu(&v, w.shape(), grim_tensor::DType::F32)?;
            sink.push(grim_tensor::Tensor::new(
                Arc::from(st),
                w.shape().clone(),
                grim_tensor::DType::F32,
                w.provenance().clone(),
                w.device().clone(),
            ));
        }
        let (base, scale) = layer.attn_hc.gate_params();
        s.hc_base.push(dev.from_cpu(
            base,
            &Shape::new(vec![base.len()]),
            grim_tensor::DType::F32,
        )?);
        s.hc_scale
            .push(dev.from_cpu(scale, &Shape::new(vec![3]), grim_tensor::DType::F32)?);
        let (fbase, fscale) = layer.ffn_hc.gate_params();
        s.hc_base_ffn.push(dev.from_cpu(
            fbase,
            &Shape::new(vec![fbase.len()]),
            grim_tensor::DType::F32,
        )?);
        s.hc_scale_ffn
            .push(dev.from_cpu(fscale, &Shape::new(vec![3]), grim_tensor::DType::F32)?);
    }
    Ok(s)
}

impl DecodeGraphModel for Xing40 {
    fn get_or_create_decode_graph(&self, max_ctx: usize, batch: usize) -> Result<DecodeGraph> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled by env".into(),
            ));
        }
        let dev = dev_for_xing40(self)?;
        let stream = dev
            .get_stream_from_pool(0)
            .ok_or_else(|| grim_core::error::Error::Backend("no stream in pool".into()))?;
        let cfg = &self.cfg;
        let latent_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        // The latent cache rides the k_arena slot (width = latent_dim) so the
        // generic eager-kv seeding works unmodified; v_arena is dead weight.
        let buffers = DecodeGraphBuffers::allocate_with_mla(
            &dev,
            self.layers.len(),
            cfg.hidden_size,
            cfg.num_heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim),
            cfg.num_heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim),
            latent_dim,
            latent_dim,
            cfg.intermediate_size,
            max_ctx.max(1),
            cfg.vocab_size.max(1),
            cfg.num_heads,
            batch,
            cfg.n_routed_experts,
            cfg.num_experts_per_tok,
            0,
            0,
            latent_dim,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("graph pool alloc: {e}")))?;
        // Capture retries call this again; the scratch is reusable as-is.
        if self.graph_scratch.get().is_none() {
            let built = std::sync::Mutex::new(build_xing_scratch(self, &dev, batch)?);
            let _ = self.graph_scratch.set(built);
        }
        if std::env::var_os("GRIM_XING_TRACE").is_some() {
            let kinds: Vec<String> = self
                .layers
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    let k = if l.mlp.is_some() {
                        "dense"
                    } else if l.moe.is_some() {
                        if l.moe.as_ref().unwrap().shared_experts.is_some() {
                            "moe+shared"
                        } else {
                            "moe"
                        }
                    } else {
                        "none"
                    };
                    format!("{i}:{k}")
                })
                .collect();
            eprintln!("[xing-graph] layer kinds {}", kinds.join(" "));
        }
        // Prewarm the MoE native K-quant pointer arrays (zero weight VRAM;
        // the per-expert banks ARE the model's own weights). Tiny H2D of
        // host-owned data — done here, outside capture.
        for layer in &self.layers {
            if let Some(ref moe) = layer.moe {
                let experts: Vec<crate::shared_moe::MoeExpert> = moe
                    .experts
                    .iter()
                    .map(|e| crate::shared_moe::MoeExpert {
                        gate: e.w1.clone(),
                        up: e.w3.clone(),
                        down: e.w2.clone(),
                    })
                    .collect();
                if let Err(e) =
                    crate::shared_moe::ensure_kq_native(dev.ordinal(), &experts, &moe.charon_cache)
                {
                    eprintln!("[xing40-graph] kq-native prewarm failed: {e}");
                }
            }
        }
        // Prewarm the MoE WhiteCrow stacks (GRIM_MOE_NATIVE_WHITECROW) OUTSIDE
        // any capture bracket: the conversion D2Hs, which would poison a
        // capture. The stacks are PER LAYER and must ALL be resident during a
        // replay, so the whole batch has to fit in free VRAM — measure the
        // first build, extrapolate over the MoE layer count, and refuse (fail
        // closed to the f32 path / eager) when it cannot. Building all 38
        // xing40 layers needs ~12.9 GiB beside a 13.3 GiB model: it does not
        // fit on this card, and half-building would fault mid-replay.
        let mut moe_layers: Vec<&crate::xing40::Xing40Block> =
            self.layers.iter().filter(|l| l.moe.is_some()).collect();
        let n_moe = moe_layers.len();
        if n_moe > 0 {
            let first = moe_layers.remove(0);
            if let Some(ref moe) = first.moe {
                let experts: Vec<crate::shared_moe::MoeExpert> = moe
                    .experts
                    .iter()
                    .map(|e| crate::shared_moe::MoeExpert {
                        gate: e.w1.clone(),
                        up: e.w3.clone(),
                        down: e.w2.clone(),
                    })
                    .collect();
                match crate::shared_moe::ensure_whitecrow_scratch(
                    dev.ordinal(),
                    &experts,
                    &moe.charon_cache,
                ) {
                    Ok(first_stacks) => {
                        // Per-layer resident bytes: (gate + up + down) blobs,
                        // each (stride x n_routed_experts); gate and up share
                        // a stride.
                        let per_layer = (first_stacks.gate_stride * 2 + first_stacks.down_stride)
                            * self.cfg.n_routed_experts as u64;
                        let projected = per_layer * n_moe as u64;
                        let free =
                            grim_backend_rocm::device::capability_profiler::free_device_memory(
                                dev.ordinal(),
                            )
                            .unwrap_or(0);
                        if projected > free {
                            eprintln!(
                                "[xing40-graph] whitecrow stacks need {projected:.0} B across {n_moe} MoE layers, {free} B free; skipping prewarm (fail closed)"
                            );
                        } else {
                            for layer in moe_layers {
                                if let Some(ref moe) = layer.moe {
                                    let experts: Vec<crate::shared_moe::MoeExpert> = moe
                                        .experts
                                        .iter()
                                        .map(|e| crate::shared_moe::MoeExpert {
                                            gate: e.w1.clone(),
                                            up: e.w3.clone(),
                                            down: e.w2.clone(),
                                        })
                                        .collect();
                                    let _ = crate::shared_moe::ensure_whitecrow_scratch(
                                        dev.ordinal(),
                                        &experts,
                                        &moe.charon_cache,
                                    );
                                }
                            }
                        }
                    }
                    Err(e) => eprintln!(
                        "[xing40-graph] whitecrow prewarm unavailable ({e}); capture will use the f32 path or fail closed"
                    ),
                }
            }
        }
        Ok(DecodeGraph::new(&dev, buffers, stream))
    }

    fn forward_capture(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !decode_graph_enabled() {
            return Err(grim_core::error::Error::Backend(
                "decode graph disabled".into(),
            ));
        }
        let dev = dev_for_xing40(self)?;
        if !graph.capturing {
            crate::lfm2_graph::write_embedding_to_buffer(
                &dev,
                &graph.buffers.token_ids_dev,
                token_id,
            )?;
        }
        let mut scratch_guard = self
            .graph_scratch
            .get()
            .ok_or_else(|| grim_core::error::Error::Backend("xing40 graph scratch missing".into()))?
            .lock()
            .map_err(|_| {
                grim_core::error::Error::Backend("xing40 graph scratch poisoned".into())
            })?;
        let scratch = &mut *scratch_guard;
        let buffers = &mut graph.buffers;
        let batch = buffers.batch.max(1);
        let hidden = self.cfg.hidden_size;
        let hc = scratch.hc;
        let flat = scratch.flat;

        // Aliasing probe (env-gated): the graph writes NaN over sin[0] on every
        // replay, and sin is read-only in this body. A pool buffer that OVERLAPS
        // sin[0] would explain it — the node writing that buffer lands in sin.
        if std::env::var_os("GRIM_XING_TRACE").is_some() {
            let mut spans: Vec<(u64, u64, String)> = Vec::new();
            let mut add = |st: &dyn BackendStorage, name: String| {
                if let Some(r) = st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    if let Some(p) = r.device_ptr_u64() {
                        let n = r.shape().elem_count().max(1) as u64 * 4;
                        spans.push((p, p + n, name));
                    }
                }
            };
            macro_rules! pool {
                ($v:expr, $n:literal) => {
                    if let Some(b) = $v.first() {
                        add(b, format!("{}[0]", $n));
                    }
                };
            }
            macro_rules! scr {
                ($v:expr, $n:literal) => {
                    if let Some(b) = $v.first() {
                        add(b.as_ref(), format!("{}[0]", $n));
                    }
                };
            }
            pool!(buffers.layer_input, "pool.layer_input");
            pool!(buffers.layer_output, "pool.layer_output");
            pool!(buffers.q_buf, "pool.q_buf");
            pool!(buffers.k_buf, "pool.k_buf");
            pool!(buffers.v_buf, "pool.v_buf");
            pool!(buffers.attn_out_buf, "pool.attn_out_buf");
            pool!(buffers.gate_up_buf, "pool.gate_up_buf");
            pool!(buffers.gate_buf, "pool.gate_buf");
            pool!(buffers.up_buf, "pool.up_buf");
            pool!(buffers.activated_buf, "pool.activated_buf");
            pool!(buffers.norm_buf, "pool.norm_buf");
            pool!(buffers.act_q81_buf, "pool.act_q81_buf");
            pool!(buffers.k_arena, "pool.k_arena");
            scr!(scratch.sin, "scratch.sin");
            scr!(scratch.sout, "scratch.sout");
            scr!(scratch.hcn, "scratch.hcn");
            scr!(scratch.proj, "scratch.proj");
            scr!(scratch.pre, "scratch.pre");
            scr!(scratch.col, "scratch.col");
            scr!(scratch.attn, "scratch.attn");
            scr!(scratch.qabs, "scratch.qabs");
            let mut overlaps = Vec::new();
            for i in 0..spans.len() {
                for j in i + 1..spans.len() {
                    let (a0, a1, an) = &spans[i];
                    let (b0, b1, bn) = &spans[j];
                    if a0 < b1 && b0 < a1 {
                        overlaps.push(format!(
                            "{an} [{a0:#x},{a1:#x}) OVERLAPS {bn} [{b0:#x},{b1:#x})"
                        ));
                    }
                }
            }
            eprintln!(
                "[xing-graph] span count {}; OVERLAPS: {}",
                spans.len(),
                overlaps.len()
            );
            for o in overlaps.iter().take(12) {
                eprintln!("[xing-graph]   {o}");
            }
        }

        // Embedding gather → seed streams of layer 0.
        let w_emb = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
        dev.launch_embedding_gather_dev_idx(
            w_emb,
            &buffers.layer_input[0],
            &buffers.token_ids_dev,
            hidden,
            batch * hidden,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("embedding gather: {e}")))?;
        // Broadcast the gathered row across the hc streams (the same column
        // writes seed_streams_device performs; write_cols is a pure kernel).
        for h in 0..hc {
            dev.write_cols(
                scratch.sin[0].as_mut(),
                flat,
                h * hidden,
                &buffers.layer_input[0],
                batch,
                hidden,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("hc seed: {e}")))?;
        }
        // Snapshot layer 0's input stream before the last layer overwrites it.
        {
            let dst = as_rocm(scratch.sin0_snap[0].as_ref())?;
            dev.copy_slice_into(dst, scratch.sin[0].as_ref(), 0, flat)?;
        }
        // PM-4 emitter (condition 1b): one node per model-level launch, only
        // inside the capture bracket. Xing40 is the MoE+MLA proof vehicle, so
        // its walk emits ATTENTION nodes for the MLA blocks and — per layer's
        // FFN kind — either GEMM (dense SwiGLU) or MOE_DISPATCH (noaux_tc
        // route + dispatch). Emitted through the free fn because this body
        // holds `buffers` (a `&mut graph.buffers` reborrow) across the walk;
        // emitter and buffers are disjoint fields.
        if graph.emitter.is_some() && graph.capturing {
            let seg0 = graph
                .segments
                .first()
                .map(|s| s.device)
                .unwrap_or(dev.ordinal());
            let _ = grim_backend_rocm::decode_graph_buffers::emit_node_into(
                &mut graph.emitter,
                grim_backend_rocm::task_graph::op::ELEMENTWISE,
                [
                    hidden as u32,
                    hc as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                &[
                    (
                        buffers.token_ids_dev.device_ptr_u64().unwrap_or(0),
                        buffers.token_ids_dev.bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_IN,
                    ),
                    (
                        buffers.layer_input[0].device_ptr_u64().unwrap_or(0),
                        buffers.layer_input[0].bytes() as u64,
                        grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                    ),
                ],
                &[],
                seg0 as u8,
            );
        }
        // Fault bisection: capture only the first N layers (default: all).
        // With 0 the graph holds just the embedding gather + hc fan-out.
        let cap_layers: usize = std::env::var("GRIM_XING_CAPTURE_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        let capturing = graph.capturing;
        let stream = graph.stream;
        // Take the emitter out for the loop: the body needs `&mut buffers`
        // and `&mut emitter` simultaneously, and the compiler cannot split
        // those borrows through the call. Restored immediately after; a
        // failure inside the loop kills the capture whole, so a lost emitter
        // on that path costs nothing.
        let mut emitter = graph.emitter.take();
        for (i, layer) in self.layers.iter().enumerate().take(cap_layers) {
            self.launch_layer_body(
                i,
                layer,
                &mut emitter,
                capturing,
                &mut *buffers,
                scratch,
                &dev,
                stream,
                hc,
                flat,
            )?;
        }
        graph.emitter = emitter;
        if cap_layers < self.layers.len() {
            return Ok(());
        }

        // Take the emitter for the tail: the block needs `&mut graph.emitter`
        // while the live `buffers` reborrow of `graph.buffers` is in scope.
        let mut tail_emitter = graph.emitter.take();
        if tail_emitter.is_some() && capturing {
            let ord = dev.ordinal() as u8;
            let layer_last = last_emitted_node(&tail_emitter);
            // The head GEMM consumes what the NORM writes, so it must DEPEND on
            // the NORM node — chaining both off the last layer's node left two
            // sinks and told a scheduler it may run the head before the norm.
            // (Llama's emitter reassigns `emit_last` from its NORM emit; this
            // one ignored the returned index.)
            let norm_node = grim_backend_rocm::decode_graph_buffers::emit_node_into(
                &mut tail_emitter,
                grim_backend_rocm::task_graph::op::NORM,
                [hidden as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                &[(
                    {
                        let r = scratch.meaned.as_ref().as_any();
                        r.downcast_ref::<grim_backend_rocm::RocmStorage>()
                            .map(|s| s.device_ptr_u64().unwrap_or(0))
                            .unwrap_or(0)
                    },
                    {
                        let r = scratch.meaned.as_ref().as_any();
                        r.downcast_ref::<grim_backend_rocm::RocmStorage>()
                            .map(|s| s.bytes() as u64)
                            .unwrap_or(0)
                    },
                    grim_backend_rocm::task_graph::arg_role::ACT_IN,
                )],
                &[layer_last],
                ord,
            );
            let _ = grim_backend_rocm::decode_graph_buffers::emit_node_into(
                &mut tail_emitter,
                grim_backend_rocm::task_graph::op::GEMM,
                gemm_params(
                    gemm_quant_param(self.output.weight()),
                    self.cfg.vocab_size as u32,
                ),
                &[(
                    buffers.head_output.device_ptr_u64().unwrap_or(0),
                    buffers.head_output.bytes() as u64,
                    grim_backend_rocm::task_graph::arg_role::ACT_OUT,
                )],
                &[norm_node],
                ord,
            );
        }

        self.head_xing(graph, scratch, &dev, hc)?;
        graph.emitter = tail_emitter;

        Ok(())
    }

    /// M2 interpreter (Xing40): per-node dispatch through the same launchers
    /// capture records. ELEMENTWISE -> embedding gather + hc stream seed;
    /// ATTENTION -> the layer body; GEMM / MOE_DISPATCH / NORM are SERVED by
    /// the layer bodies and the head stage. FALLBACK in the IR invokes the
    /// fallback contract: the whole step through the ordinary launcher path.
    fn forward_interpret_ir(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        let Some(ir) = graph.buffers.emitted_task_graph.clone() else {
            return Err(grim_core::error::Error::Backend(
                "interpret: no published task graph; capture first".into(),
            ));
        };
        let dev = dev_for_xing40(self)?;
        if ir
            .caps
            .opcodes
            .contains(&grim_backend_rocm::task_graph::op::FALLBACK)
        {
            return self.forward_capture(graph, token_id);
        }
        let pos = graph.buffers.current_pos;
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        let mut scratch_guard = self
            .graph_scratch
            .get()
            .ok_or_else(|| grim_core::error::Error::Backend("xing40 graph scratch missing".into()))?
            .lock()
            .map_err(|_| {
                grim_core::error::Error::Backend("xing40 graph scratch poisoned".into())
            })?;
        let scratch = &mut *scratch_guard;
        let hc = scratch.hc;
        let flat = scratch.flat;
        let hidden = self.cfg.hidden_size;
        let batch = graph.buffers.batch.max(1);
        let stream = graph.stream;
        // Interpret must not RE-emit: dispatch runs with a dead emitter.
        let mut no_emit: Option<grim_backend_rocm::task_graph::TaskGraphBuilder> = None;
        let mut next_layer = 0usize;
        let n_layers = self.layers.len();
        let trace = std::env::var_os("GRIM_IR_TRACE").is_some();
        grim_backend_rocm::task_graph_exec::execute(&ir, |_idx, node| {
            match node.opcode {
                grim_backend_rocm::task_graph::op::ELEMENTWISE => {
                    // Feed THIS step's token, exactly as `forward_replay` does
                    // — the gather reads `token_ids_dev` and capture is the
                    // only thing that had ever written it. Without this the
                    // interpreter re-embedded whatever token the last capture
                    // recorded: bit-exact on step 0, wrong on every step after.
                    // Placed AFTER `write_pos_all_segments` on purpose; hoisting
                    // it above that write faults the interpret arm (see the
                    // Llama interpreter's note).
                    crate::lfm2_graph::write_embedding_to_buffer(
                        &dev,
                        &graph.buffers.token_ids_dev,
                        token_id,
                    )?;
                    let w_emb = dst_downcast(self.tok_embeddings.weight.storage().as_ref())?;
                    dev.launch_embedding_gather_dev_idx(
                        w_emb,
                        &graph.buffers.layer_input[0],
                        &graph.buffers.token_ids_dev,
                        hidden,
                        batch * hidden,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Backend(format!("interpret embed: {e}"))
                    })?;
                    for h in 0..hc {
                        dev.write_cols(
                            scratch.sin[0].as_mut(),
                            flat,
                            h * hidden,
                            &graph.buffers.layer_input[0],
                            batch,
                            hidden,
                        )
                        .map_err(|e| {
                            grim_core::error::Error::Backend(format!("interpret hc seed: {e}"))
                        })?;
                    }
                    let dst = as_rocm(scratch.sin0_snap[0].as_ref())?;
                    dev.copy_slice_into(dst, scratch.sin[0].as_ref(), 0, flat)?;
                    Ok(())
                }
                grim_backend_rocm::task_graph::op::ATTENTION => {
                    let i = next_layer;
                    next_layer += 1;
                    if i >= n_layers {
                        return Err(grim_core::error::Error::Backend(format!(
                            "interpret: IR has more ATTENTION nodes ({}) than layers ({n_layers})",
                            i + 1
                        )));
                    }
                    self.launch_layer_body(
                        i,
                        &self.layers[i],
                        &mut no_emit,
                        false,
                        &mut graph.buffers,
                        scratch,
                        &dev,
                        stream,
                        hc,
                        flat,
                    )?;
                    Ok(())
                }
                grim_backend_rocm::task_graph::op::GEMM
                | grim_backend_rocm::task_graph::op::MOE_DISPATCH
                | grim_backend_rocm::task_graph::op::NORM => Ok(()),
                other => Err(grim_core::error::Error::Backend(format!(
                    "interpret: Xing40 cannot dispatch opcode {other} per node"
                ))),
            }?;
            // Same attribution aid as the Llama interpreter: a device fault is
            // reported asynchronously, so a node boundary is only a location if
            // the queue is drained at it.
            if trace {
                dev.synchronize();
            }
            Ok(())
        })?;
        if next_layer != n_layers {
            return Err(grim_core::error::Error::Backend(format!(
                "interpret: dispatched {next_layer} layers but the model has {n_layers} \
                 — the IR does not describe this model's walk"
            )));
        }
        self.head_xing(graph, scratch, &dev, hc)?;
        // Same seam `forward_replay` closes: no D2H may race these launches.
        dev.synchronize();
        Ok(())
    }

    fn forward_replay(&self, graph: &mut DecodeGraph, token_id: u32) -> Result<()> {
        if !graph.is_captured {
            return Err(grim_core::error::Error::Backend(
                "forward_replay before capture".into(),
            ));
        }
        let dev = dev_for_xing40(self)?;
        crate::lfm2_graph::write_embedding_to_buffer(&dev, &graph.buffers.token_ids_dev, token_id)?;
        let pos = graph.buffers.current_pos;
        // Decode-step token feed, position by position: compare against
        // eager's EAGERFEED line to find the FIRST step where the two runs
        // diverge - after which every cross-path comparison is a different
        // context.
        if std::env::var_os("GRIM_XING_TRACE").is_some() {
            eprintln!("[xing-graph] GRAPHFEED pos {pos} token {token_id}");
        }
        // A5b: every segment's pos scalar starts the replay at `pos`, each
        // written on its own device's stream. Single-device models have no
        // replicas, so this writes the primary exactly as before.
        graph
            .buffers
            .write_pos_all_segments(pos)
            .map_err(|e| grim_core::error::Error::Backend(format!("write pos: {e}")))?;
        graph
            .replay()
            .map_err(|e| grim_core::error::Error::Backend(format!("replay: {e}")))?; // Diagnostics: join BOTH streams before any readback.
        if std::env::var_os("GRIM_XING_TRACE").is_some() {
            dev.synchronize();
            if let Some(scratch) = self.graph_scratch.get() {
                if let Ok(g) = scratch.lock() {
                    let dump = |label: &str, buf: &GBox| {
                        if let Ok(st) = as_rocm(buf.as_ref()) {
                            if let Ok(v) = st.to_cpu_vec_f32() {
                                let rms = (v.iter().map(|x| x * x).sum::<f32>()
                                    / v.len().max(1) as f32)
                                    .sqrt();
                                let nan = v.iter().filter(|x| x.is_nan()).count();
                                eprintln!(
                                    "[xing-graph] {label}: len {} rms {rms:.4e} nan {nan} head {:?}",
                                    v.len(),
                                    &v[..v.len().min(3)]
                                );
                            }
                        }
                    };
                    for (label, buf) in [
                        ("sin0", g.sin.first()),
                        ("hcn0", g.hcn.first()),
                        ("proj0", g.proj.first()),
                        ("pre0", g.pre.first()),
                        ("post0", g.post.first()),
                        ("comb0", g.comb.first()),
                        ("col0", g.col.first()),
                        ("qlora0", g.qlora.first()),
                        ("qf0", g.qf.first()),
                        ("qn0", g.qn.first()),
                        ("qp0", g.qp.first()),
                        ("qabs0", g.qabs.first()),
                        ("ckv0", g.ckv.first()),
                        ("kpe0", g.kpe.first()),
                        ("qattn0", g.qattn_latent.first()),
                        ("attn0", g.attn.first()),
                        ("shg0", g.shg.first()),
                        ("shu0", g.shu.first()),
                    ] {
                        if let Some(b) = buf {
                            dump(label, b);
                        }
                    }
                    if let Some(sb) = g.sout.first().map(|x| x.as_ref()) {
                        let Ok(b) = as_rocm(sb) else { return Ok(()) };
                        if let Ok(v) = b.to_cpu_vec_f32() {
                            let nan = v.iter().filter(|x| x.is_nan()).count();
                            eprintln!("[xing-graph] sout0: len {} nan {nan}", v.len());
                        }
                    }
                    if let Some(nb) = graph.buffers.norm_buf.first() {
                        if let Ok(v) = nb.to_cpu_vec_f32() {
                            let nan = v.iter().filter(|x| x.is_nan()).count();
                            let rms = (v.iter().map(|x| x * x).sum::<f32>()
                                / v.len().max(1) as f32)
                                .sqrt();
                            eprintln!(
                                "[xing-graph] norm_buf0: len {} nan {nan} rms {rms:.4e}",
                                v.len()
                            );
                        }
                    }
                    // The gathered embedding row: the graph uses
                    // launch_embedding_gather_dev_idx (IQ3_S kernel) where
                    // eager uses grim_nn::embedding_gather_on_device.
                    if let Some(li) = graph.buffers.layer_input.first() {
                        if let Ok(v) = li.to_cpu_vec_f32() {
                            let r = (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32)
                                .sqrt();
                            eprintln!(
                                "[xing-graph] embedding row: n {} rms {r:.4e} head {:?}",
                                v.len(),
                                &v[..v.len().min(4)]
                            );
                        }
                    }
                    // Per-layer attn-branch input rms (post attn_norm), the
                    // direct counterpart of eager's "attn_in" trace.
                    {
                        let parts: Vec<String> = g
                            .col
                            .iter()
                            .enumerate()
                            .take(6)
                            .filter_map(|(i, b)| {
                                as_rocm(b.as_ref()).ok().and_then(|st| {
                                    st.to_cpu_vec_f32().ok().map(|v| {
                                        let r = (v.iter().map(|x| x * x).sum::<f32>()
                                            / v.len().max(1) as f32)
                                            .sqrt();
                                        format!("L{i}:{r:.4e}")
                                    })
                                })
                            })
                            .collect();
                        eprintln!("[xing-graph] col rms {}", parts.join(" "));
                    }
                    // Layer 0 vs layer 1 internals: which stage diverges.
                    for li in 0..2usize {
                        for (lbl, buf) in [
                            ("sout", g.sout.get(li)),
                            ("col", g.col.get(li)),
                            ("attn", g.attn.get(li)),
                            ("hcn", g.hcn.get(li)),
                        ] {
                            if let Some(b) = buf {
                                dump(&format!("L{li} {lbl}"), b);
                            }
                        }
                        if let Some(nb) = graph.buffers.norm_buf.get(li) {
                            if let Ok(v) = nb.to_cpu_vec_f32() {
                                let r = (v.iter().map(|x| x * x).sum::<f32>()
                                    / v.len().max(1) as f32)
                                    .sqrt();
                                eprintln!("[xing-graph] L{li} norm_buf rms {r:.4e}");
                            }
                        }
                    }
                    // Per-layer stream rms: compare against the eager path's
                    // "L{i} in" trace to find the first diverging layer.
                    {
                        let parts: Vec<String> = g
                            .sin
                            .iter()
                            .enumerate()
                            .filter_map(|(i, b)| {
                                as_rocm(b.as_ref()).ok().and_then(|st| {
                                    st.to_cpu_vec_f32().ok().map(|v| {
                                        let r = (v.iter().map(|x| x * x).sum::<f32>()
                                            / v.len().max(1) as f32)
                                            .sqrt();
                                        format!("L{i}:{r:.4e}")
                                    })
                                })
                            })
                            .collect();
                        eprintln!("[xing-graph] sin rms {}", parts.join(" "));
                        // ATTENTION WRITE-BACK oracle at the real prefix. Every
                        // input is now individually verified (absorb exact, attn
                        // gates exact, o_proj exact) and all three survive the
                        // replay via the snapshots, so this checks the write-back
                        // itself: sout[h*hidden+d] = post[h]*y[d] +
                        // sum_k comb[h*hc+k]*sin[k*hidden+d].
                        {
                            let sv = g
                                .sin0_snap
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let nb = g
                                .attn_out_snap
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let pv = g
                                .attn_post_snap
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let cv = g
                                .attn_comb_snap
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let ov = g
                                .sout
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            if let (Some(sinv), Some(nbv), Some(pv), Some(cv), Some(ov)) =
                                (sv, nb, pv, cv, ov)
                            {
                                let hid = self.cfg.hidden_size;
                                let hc4 = self.cfg.hc_mult;
                                let (mut md, mut rr) = (0.0f32, 0.0f64);
                                for d in 0..hid {
                                    for h in 0..hc4 {
                                        let mut acc = pv[h] * nbv[d];
                                        for k in 0..hc4 {
                                            acc += cv[h * hc4 + k] * sinv[k * hid + d];
                                        }
                                        let diff = (acc - ov[h * hid + d]).abs();
                                        if diff > md {
                                            md = diff;
                                        }
                                        rr += (acc as f64) * (acc as f64);
                                    }
                                }
                                rr = (rr / (hc4 * hid) as f64).sqrt();
                                let rg = (ov.iter().map(|x| x * x).sum::<f32>()
                                    / ov.len().max(1) as f32)
                                    .sqrt();
                                eprintln!(
                                    "[xing-graph] ATTNWB post-replay vs HOST: max_abs {md:.4e} rel {:.4e} ref_rms {rr:.4e} got_rms {rg:.4e}",
                                    md as f64 / rr.max(1e-12)
                                );
                            }
                        }

                        // The PRE-scale query, held unscaled here (the ratio is folded into
                        // `inv_sqrt_d`). This is the quantity eager dumps as QABS/QROPE
                        // and the comparison that locates the divergence upstream of
                        // the W_UV, which the fused/absorb alignment ruled out.
                        for (nm, buf) in [("QABS", &g.qabs), ("QROPE", &g.qp)] {
                            if let Some(b) = buf.first() {
                                if let Ok(st) = as_rocm(b.as_ref()) {
                                    if let Ok(v) = st.to_cpu_vec_f32() {
                                        let r = (v.iter().map(|x| x * x).sum::<f32>()
                                            / v.len().max(1) as f32)
                                            .sqrt();
                                        eprintln!(
                                            "[xing-graph] {nm} pos {} rms {r:.6e} head {:?}",
                                            graph.buffers.current_pos,
                                            &v[..4.min(v.len())]
                                        );
                                    }
                                }
                            }
                        }

                        // The o_proj output the graph fed to the attention
                        // write-back, snapshotted in-graph at the real prefix.
                        if let Some(nb) = g
                            .attn_out_snap
                            .first()
                            .and_then(|b| as_rocm(b.as_ref()).ok())
                            .and_then(|b| b.to_cpu_vec_f32().ok())
                        {
                            let r = (nb.iter().map(|x| x * x).sum::<f32>()
                                / nb.len().max(1) as f32)
                                .sqrt();
                            eprintln!(
                                "[xing-graph] ATTNOUT pos {} rms {r:.6e} head {:?}",
                                graph.buffers.current_pos,
                                &nb[..4.min(nb.len())]
                            );
                        }

                        // OPROJ oracle against the SNAPSHOT taken in-graph at the
                        // real prefix: attn[0] x o_proj^T. attn[0] is exact, the
                        // attention gates are exact, so if this fails the whole
                        // attention write-back is explained.
                        {
                            let a = g
                                .attn
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let nb = g
                                .attn_out_snap
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let w = self.layers[0].self_attn.o_proj.weight().to_vec_f32().ok();
                            if let (Some(a), Some(nb), Some(w)) = (a, nb, w) {
                                let k = a.len();
                                let n_out = 512.min(nb.len());
                                let (mut md, mut rr) = (0.0f32, 0.0f64);
                                for j in 0..n_out {
                                    let mut acc = 0.0f32;
                                    for c in 0..k {
                                        acc += a[c] * w[j * k + c];
                                    }
                                    let d = (acc - nb[j]).abs();
                                    if d > md {
                                        md = d;
                                    }
                                    rr += (acc as f64) * (acc as f64);
                                }
                                rr = (rr / n_out as f64).sqrt();
                                let rg = (nb[..n_out].iter().map(|x| x * x).sum::<f32>()
                                    / n_out as f32)
                                    .sqrt();
                                eprintln!(
                                    "[xing-graph] OPROJ post-replay vs HOST: max_abs {md:.4e} rel {:.4e} ref_rms {rr:.4e} got_rms {rg:.4e}",
                                    md as f64 / rr.max(1e-12)
                                );
                            }
                        }

                        // The ATTENTION branch's gates, snapshotted in-graph at a
                        // real prefix. Directly comparable with eager's
                        // position-tagged ATTNGATES line.
                        {
                            let hc4 = self.cfg.hc_mult;
                            let pv = g
                                .attn_post_snap
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let cv = g
                                .attn_comb_snap
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            if let (Some(pv), Some(cv)) = (pv, cv) {
                                let rows: Vec<f32> = (0..hc4)
                                    .map(|h| (0..hc4).map(|k| cv[h * hc4 + k]).sum())
                                    .collect();
                                eprintln!(
                                    "[xing-graph] ATTNGATES pos {} comb_rowsums {:?} post {:?}",
                                    graph.buffers.current_pos,
                                    rows,
                                    &pv[..hc4.min(pv.len())]
                                );
                            }
                        }

                        // MLA latent-attention ORACLE, post-replay, over the real
                        // arena prefix. qattn_latent feeds the absorb, which feeds
                        // o_proj, which feeds the write-back — and attn_out has just
                        // been measured DIFFERING between the paths while every
                        // stage below it is host-exact, so this is the last link.
                        {
                            let rank = self.cfg.kv_lora_rank;
                            let rope_d = self.cfg.qk_rope_head_dim;
                            let nh = self.cfg.num_heads;
                            let mscale = self
                                .cfg
                                .rope_yarn
                                .map(|y| y.attention_factor)
                                .unwrap_or(1.0);
                            let inv = mscale * mscale
                                / ((self.cfg.qk_nope_head_dim + rope_d) as f32).sqrt();
                            let qa = g
                                .qabs
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let qr =
                                g.qp.first()
                                    .and_then(|b| as_rocm(b.as_ref()).ok())
                                    .and_then(|b| b.to_cpu_vec_f32().ok());
                            let kv = graph
                                .buffers
                                .k_arena
                                .first()
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let got = g
                                .qattn_latent
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            if let (Some(qa), Some(qr), Some(kv), Some(got)) = (qa, qr, kv, got) {
                                let row = rank + rope_d;
                                let slen = ((graph.buffers.current_pos as usize) + 1)
                                    .min(kv.len() / row.max(1));
                                let mut scores = vec![0.0f32; slen];
                                let (mut md, mut rr) = (0.0f32, 0.0f64);
                                for h in 0..nh {
                                    for t in 0..slen {
                                        let mut sc = 0.0f32;
                                        for c in 0..rank {
                                            sc += qa[h * rank + c] * kv[t * row + c];
                                        }
                                        for r in 0..rope_d {
                                            sc += qr[h * rope_d + r] * kv[t * row + rank + r];
                                        }
                                        scores[t] = sc * inv;
                                    }
                                    let mx =
                                        scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                    let mut ex = vec![0.0f32; slen];
                                    let mut sum = 0.0f32;
                                    for t in 0..slen {
                                        ex[t] = (scores[t] - mx).exp();
                                        sum += ex[t];
                                    }
                                    let iv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                                    for c in 0..rank {
                                        let mut acc = 0.0f32;
                                        for t in 0..slen {
                                            acc += ex[t] * iv * kv[t * row + c];
                                        }
                                        let d = (acc - got[h * rank + c]).abs();
                                        if d > md {
                                            md = d;
                                        }
                                        rr += (acc as f64) * (acc as f64);
                                    }
                                }
                                rr = (rr / (nh * rank) as f64).sqrt();
                                let n = nh * rank;
                                let rg =
                                    (got[..n].iter().map(|x| x * x).sum::<f32>() / n as f32).sqrt();
                                eprintln!(
                                    "[xing-graph] QATTN post-replay vs HOST (slen {slen}): max_abs {md:.4e} rel {:.4e} ref_rms {rr:.4e} got_rms {rg:.4e}",
                                    md as f64 / rr.max(1e-12)
                                );
                            }
                        }

                        // Value-absorb ORACLE, post-replay: attn[h,v] =
                        // sum_c qattn_latent[h,c] * w_vc[h,v,c]. Both inputs
                        // survive the replay, so this checks the absorb at the
                        // real prefix rather than the warmup's slen=1.
                        {
                            let w = self.layers[0]
                                .self_attn
                                .w_vc_device(0)
                                .ok()
                                .flatten()
                                .and_then(|w| as_rocm(w).ok())
                                .and_then(|w| w.to_cpu_vec_f32().ok());
                            let q = g
                                .qattn_latent
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            let a = g
                                .attn
                                .first()
                                .and_then(|b| as_rocm(b.as_ref()).ok())
                                .and_then(|b| b.to_cpu_vec_f32().ok());
                            if let (Some(w), Some(q), Some(a)) = (w, q, a) {
                                let nh = self.cfg.num_heads;
                                let vd = self.cfg.v_head_dim;
                                let rank = self.cfg.kv_lora_rank;
                                let (mut md, mut rr) = (0.0f32, 0.0f64);
                                for h in 0..nh {
                                    for v in 0..vd {
                                        let mut acc = 0.0f32;
                                        for c in 0..rank {
                                            acc += q[h * rank + c] * w[(h * vd + v) * rank + c];
                                        }
                                        let d = (acc - a[h * vd + v]).abs();
                                        if d > md {
                                            md = d;
                                        }
                                        rr += (acc as f64) * (acc as f64);
                                    }
                                }
                                rr = (rr / (nh * vd) as f64).sqrt();
                                let rg = (a.iter().map(|x| x * x).sum::<f32>()
                                    / a.len().max(1) as f32)
                                    .sqrt();
                                eprintln!(
                                    "[xing-graph] ABSORB post-replay vs HOST: max_abs {md:.4e} rel {:.4e} ref_rms {rr:.4e} got_rms {rg:.4e}",
                                    md as f64 / rr.max(1e-12)
                                );
                            }
                        }

                        // Post-attention stream (sout[0]) - the other input to the
                        // FFN write-back, and the product of the attention branch.
                        if let Some(sb) = g.sout.first() {
                            if let Ok(st) = as_rocm(sb.as_ref()) {
                                if let Ok(v) = st.to_cpu_vec_f32() {
                                    let r = (v.iter().map(|x| x * x).sum::<f32>()
                                        / v.len().max(1) as f32)
                                        .sqrt();
                                    eprintln!(
                                        "[xing-graph] STREAMATTN pos {} rms {r:.6e} head {:?}",
                                        graph.buffers.current_pos,
                                        &v[..4]
                                    );
                                }
                            }
                        }
                        // IN-SITU MoE ORACLE for layer 2 (the first moe+shared
                        // layer). The dispatch has a bit-identical UNIT test but has
                        // never been checked on the real routing: norm_buf[i] is
                        // only ever an INPUT to the write-back oracle, which passes
                        // regardless of whether the dispatch itself was right.
                        // Routing comes from the PER-LAYER snapshot - the shared
                        // buffers hold the last layer's routing post-replay.
                        if std::env::var_os("GRIM_XING_TRACE").is_some() {
                            const ML: usize = 2;
                            const NOUT: usize = 256;
                            if let Some(moe) = &self.layers.get(ML).and_then(|l| l.moe.as_ref()) {
                                let col = g
                                    .col
                                    .get(ML)
                                    .and_then(|b| as_rocm(b.as_ref()).ok())
                                    .and_then(|s| s.to_cpu_vec_f32().ok());
                                let nb = graph
                                    .buffers
                                    .norm_buf
                                    .get(ML)
                                    .and_then(|s| s.to_cpu_vec_f32().ok());
                                let sel = g
                                    .route_experts_snap
                                    .get(ML)
                                    .and_then(|b| as_rocm(b.as_ref()).ok())
                                    .and_then(|s| s.to_cpu_vec_u32().ok());
                                let wts = g
                                    .route_weights_snap
                                    .get(ML)
                                    .and_then(|b| as_rocm(b.as_ref()).ok())
                                    .and_then(|s| s.to_cpu_vec_f32().ok());
                                if let (Some(col), Some(nb), Some(sel), Some(wts)) =
                                    (col, nb, sel, wts)
                                {
                                    let hidden = col.len();
                                    let topk = sel.len().min(wts.len());
                                    let mut acc = vec![0.0f32; NOUT.min(hidden)];
                                    let mut ok = true;
                                    for t in 0..topk {
                                        let e = sel[t] as usize;
                                        let w = wts[t] * moe.routed_scaling_factor;
                                        let Some(x) = moe.experts.get(e) else {
                                            ok = false;
                                            break;
                                        };
                                        let (Ok(g1), Ok(u1), Ok(d1)) = (
                                            x.w1.weight().to_vec_f32(),
                                            x.w3.weight().to_vec_f32(),
                                            x.w2.weight().to_vec_f32(),
                                        ) else {
                                            ok = false;
                                            break;
                                        };
                                        let inter = g1.len() / hidden.max(1);
                                        let mut act = vec![0.0f32; inter];
                                        for j in 0..inter {
                                            let (mut ga, mut ua) = (0.0f32, 0.0f32);
                                            for c in 0..hidden.min(g1.len() / inter.max(1)) {
                                                ga += col[c] * g1[j * hidden + c];
                                                ua += col[c] * u1[j * hidden + c];
                                            }
                                            act[j] = (ga / (1.0 + (-ga).exp())) * ua;
                                        }
                                        for (j, o) in
                                            acc.iter_mut().enumerate().take(NOUT.min(hidden))
                                        {
                                            let mut v = 0.0f32;
                                            for c in 0..inter.min(act.len()) {
                                                v += act[c] * d1[j * inter + c];
                                            }
                                            *o += w * v;
                                        }
                                    }
                                    if ok {
                                        if let Some(sh) = &moe.shared_experts {
                                            if let (Ok(s1), Ok(s3), Ok(s2)) = (
                                                sh.w1.weight().to_vec_f32(),
                                                sh.w3.weight().to_vec_f32(),
                                                sh.w2.weight().to_vec_f32(),
                                            ) {
                                                let sinter = s1.len() / hidden.max(1);
                                                let mut act = vec![0.0f32; sinter];
                                                for j in 0..sinter {
                                                    let (mut ga, mut ua) = (0.0f32, 0.0f32);
                                                    for c in 0..hidden.min(s1.len() / sinter.max(1))
                                                    {
                                                        ga += col[c] * s1[j * hidden + c];
                                                        ua += col[c] * s3[j * hidden + c];
                                                    }
                                                    act[j] = (ga / (1.0 + (-ga).exp())) * ua;
                                                }
                                                for (j, o) in acc
                                                    .iter_mut()
                                                    .enumerate()
                                                    .take(NOUT.min(hidden))
                                                {
                                                    let mut v = 0.0f32;
                                                    for c in 0..sinter.min(act.len()) {
                                                        v += act[c] * s2[j * sinter + c];
                                                    }
                                                    *o += v;
                                                }
                                            }
                                        }
                                        let n = acc.len().min(nb.len());
                                        let md = acc[..n]
                                            .iter()
                                            .zip(nb[..n].iter())
                                            .map(|(x, y)| (x - y).abs())
                                            .fold(0.0f32, f32::max);
                                        let rr = (acc[..n].iter().map(|x| x * x).sum::<f32>()
                                            / n.max(1) as f32)
                                            .sqrt();
                                        let rg = (nb[..n].iter().map(|x| x * x).sum::<f32>()
                                            / n.max(1) as f32)
                                            .sqrt();
                                        eprintln!(
                                            "[xing-graph] MOE-ORACLE L{ML} (first {n} outs, top{topk}): max_abs {md:.4e} rel {:.4e} host_rms {rr:.4e} dev_rms {rg:.4e}",
                                            md as f64 / (rr as f64).max(1e-12)
                                        );
                                    }
                                }
                            }
                        }

                        // FFN WRITE-BACK ORACLE ACROSS DEPTH, post-replay. Every
                        // input survives the replay for EVERY layer (sout[i] is
                        // written once by the attention branch, norm_buf[i] by the
                        // FFN, post[i]/comb[i] by the FFN's gate call, and the
                        // result lands in sin[i+1]). Running it per layer turns it
                        // into a depth scan: the first layer whose oracles fail
                        // localises the residual, which layer 0 alone cannot do.
                        {
                            let hid = self.cfg.hidden_size;
                            let hc4 = self.cfg.hc_mult;
                            let n_l = self.layers.len();
                            let mut bad: Vec<String> = Vec::new();
                            for li in 0..n_l {
                                let dst = if li + 1 < n_l {
                                    g.sin.get(li + 1)
                                } else {
                                    g.sin.first()
                                };
                                let (Some(sv), Some(nv), Some(pv), Some(cv), Some(ov)) = (
                                    g.sout.get(li),
                                    graph.buffers.norm_buf.get(li),
                                    g.post.get(li),
                                    g.comb.get(li),
                                    dst,
                                ) else {
                                    continue;
                                };
                                fn rd<E>(
                                    r: std::result::Result<&grim_backend_rocm::RocmStorage, E>,
                                ) -> Option<Vec<f32>> {
                                    r.ok().and_then(|x| x.to_cpu_vec_f32().ok())
                                }
                                let got = (
                                    rd(as_rocm(sv.as_ref())),
                                    rd(as_rocm(nv)),
                                    rd(as_rocm(pv.as_ref())),
                                    rd(as_rocm(cv.as_ref())),
                                    rd(as_rocm(ov.as_ref())),
                                );
                                if let (
                                    Some(sinv),
                                    Some(nbv),
                                    Some(postv),
                                    Some(combv),
                                    Some(outv),
                                ) = got
                                {
                                    let (mut md, mut rr) = (0.0f32, 0.0f64);
                                    for d in 0..hid {
                                        for h in 0..hc4 {
                                            let mut acc = postv[h] * nbv[d];
                                            for k in 0..hc4 {
                                                acc += combv[h * hc4 + k] * sinv[k * hid + d];
                                            }
                                            let diff = (acc - outv[h * hid + d]).abs();
                                            if diff > md {
                                                md = diff;
                                            }
                                            rr += (acc as f64) * (acc as f64);
                                        }
                                    }
                                    rr = (rr / (hc4 * hid) as f64).sqrt();
                                    let rg = (outv.iter().map(|x| x * x).sum::<f32>()
                                        / outv.len().max(1) as f32)
                                        .sqrt();
                                    let rel = md as f64 / rr.max(1e-12);
                                    if rel > 1e-5 {
                                        bad.push(format!(
                                            "L{li} rel {rel:.3e} (max_abs {md:.3e}, rms {rg:.3e})"
                                        ));
                                    }
                                }
                            }
                            if bad.is_empty() {
                                eprintln!("[xing-graph] FFWB-DEPTH: all {n_l} layers pass (<1e-5)");
                            } else {
                                eprintln!(
                                    "[xing-graph] FFWB-DEPTH: {} of {n_l} layers FAIL: {}",
                                    bad.len(),
                                    bad.iter().take(6).cloned().collect::<Vec<_>>().join(" | ")
                                );
                            }
                        }

                        // Layer 0's FFN hc gates, post-replay: the FFN gate call
                        // is the last writer of comb[0]/post[0], so these survive
                        // and are directly comparable with eager's FFNGATES line.
                        if let Some(c) = g.comb.first() {
                            if let Ok(st) = as_rocm(c.as_ref()) {
                                if let Ok(v) = st.to_cpu_vec_f32() {
                                    let hc4 = self.cfg.hc_mult;
                                    let rows: Vec<f32> = (0..hc4)
                                        .map(|h| (0..hc4).map(|k| v[h * hc4 + k]).sum())
                                        .collect();
                                    eprintln!(
                                        "[xing-graph] FFNGATES pos {} comb_rowsums {:?}",
                                        graph.buffers.current_pos, rows
                                    );
                                }
                            }
                        }
                        // Layer 0's INPUT streams at this replay: the step-start
                        // state. Comparable with eager's "[xing-trace] block_in"
                        // for the same position — if these differ, the divergence
                        // is in the replay's step-start state, not in any layer.
                        if let Some(b) = g.sin.first() {
                            if let Ok(st) = as_rocm(b.as_ref()) {
                                if let Ok(v) = st.to_cpu_vec_f32() {
                                    let r = (v.iter().map(|x| x * x).sum::<f32>()
                                        / v.len().max(1) as f32)
                                        .sqrt();
                                    eprintln!(
                                        "[xing-graph] SIN0 pos {} rms {r:.6e} head {:?}",
                                        graph.buffers.current_pos,
                                        &v[..v.len().min(4)]
                                    );
                                }
                            }
                        }
                        // Layer 0's OUTPUT stream at this replay, tagged with the
                        // position so it can be matched against eager's "L1 in".
                        if let Some(b) = g.sin.get(1) {
                            if let Ok(st) = as_rocm(b.as_ref()) {
                                if let Ok(v) = st.to_cpu_vec_f32() {
                                    let r = (v.iter().map(|x| x * x).sum::<f32>()
                                        / v.len().max(1) as f32)
                                        .sqrt();
                                    eprintln!(
                                        "[xing-graph] SIN1 pos {} rms {r:.6e} head {:?}",
                                        graph.buffers.current_pos,
                                        &v[..v.len().min(4)]
                                    );
                                }
                            }
                        }
                    }
                    // GRIM_XING_DUMP=<prefix>: full per-layer attention
                    // inputs/outputs at pos 41, matching eager's dumps —
                    // qabs/qrope/kv (inputs) and qattn (decode-kernel output).
                    if let Ok(prefix) = std::env::var("GRIM_XING_DUMP") {
                        if graph.buffers.current_pos == 41 {
                            // The enclosing trace block already holds the
                            // scratch lock; `g` below IS that guard. Re-locking
                            // here deadlocked the trace (deterministically).
                            {
                                let gx = &*g;
                                let save = |name: String, v: &[f32]| {
                                    let bytes: Vec<u8> =
                                        v.iter().flat_map(|f| f.to_le_bytes()).collect();
                                    let _ = std::fs::write(name, bytes);
                                };
                                for li in 0..3
                                    .min(gx.qabs.len().min(gx.qp.len()).min(gx.qattn_latent.len()))
                                {
                                    if let Ok(v) = as_rocm(gx.qabs[li].as_ref())
                                        .and_then(|s| s.to_cpu_vec_f32())
                                    {
                                        save(format!("{prefix}_graph_qabs_L{li}.f32"), &v);
                                    }
                                    if let Ok(v) =
                                        as_rocm(gx.qp[li].as_ref()).and_then(|s| s.to_cpu_vec_f32())
                                    {
                                        save(format!("{prefix}_graph_qrope_L{li}.f32"), &v);
                                    }
                                    if let Some(ka) = graph.buffers.k_arena.get(li) {
                                        // Full-arena readback hangs here; the
                                        // eager side already proves the arena
                                        // rows match, so skip the kv dump.
                                        let _ = ka;
                                    }
                                    if let Ok(v) = as_rocm(gx.qattn_latent[li].as_ref())
                                        .and_then(|s| s.to_cpu_vec_f32())
                                    {
                                        save(format!("{prefix}_graph_qattn_L{li}.f32"), &v);
                                    }
                                }
                            }
                        }
                    }
                    // Top-5 of the head output: the direct comparison point
                    // against eager's --logprobs line for the same step.
                    if let Ok(v) = graph.buffers.head_output.to_cpu_vec_f32() {
                        {
                            let last = &v[v.len().saturating_sub(self.cfg.vocab_size)..];
                            let mx = last.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let lse = mx as f64
                                + last
                                    .iter()
                                    .map(|x| ((x - mx) as f64).exp())
                                    .sum::<f64>()
                                    .ln();
                            let mut idx: Vec<u32> = (0..last.len() as u32).collect();
                            idx.sort_by(|a, b| last[*b as usize].total_cmp(&last[*a as usize]));
                            idx.truncate(5);
                            let parts: Vec<String> = idx
                                .iter()
                                .map(|i| format!("{}:{:.4}", i, last[*i as usize] as f64 - lse))
                                .collect();
                            let nonzero = last.iter().filter(|x| **x != 0.0).count();
                            let within = last.iter().filter(|x| (**x - mx).abs() < 1e-3).count();
                            eprintln!(
                                "[xing-graph] head stats: n {} nonzero {nonzero} within1e-3-of-max {within} max {mx:.4} min {:.4}",
                                last.len(),
                                last.iter().copied().fold(f32::INFINITY, f32::min)
                            );
                            // KV arena rows around the replay position: the seed
                            // is the one input the graph does not recompute, so
                            // an off-by-one there is invisible everywhere else.
                            let kvr = match graph.buffers.k_arena.first() {
                                Some(k) => k.to_cpu_vec_f32(),
                                None => return Ok(()),
                            };
                            let row = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;
                            let p = graph.buffers.current_pos as usize;
                            for (li, ka) in graph.buffers.k_arena.iter().enumerate().take(3) {
                                if let Ok(kv) = ka.to_cpu_vec_f32() {
                                    if p * row + row <= kv.len() {
                                        let seg = &kv[p * row..p * row + row];
                                        eprintln!(
                                            "[xing-graph] ARENAROW L{li} pos {p} rms {:.6e} head {:?}",
                                            (seg.iter().map(|x| x * x).sum::<f32>() / row as f32)
                                                .sqrt(),
                                            &seg[..4]
                                        );
                                    }
                                }
                            }
                            if let Ok(kv) = kvr {
                                let row = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;
                                let p = graph.buffers.current_pos as usize;
                                // Include a SEEDED row (not one this replay
                                // appended): rows 0..p-1 come from the eager
                                // session, and a single stale one out of ~36 is
                                // exactly the magnitude of the residual.
                                for r in [10usize, p.saturating_sub(2), p - 1, p] {
                                    if r * row + row <= kv.len() {
                                        let seg = &kv[r * row..r * row + row];
                                        eprintln!(
                                            "[xing-graph] ARENA row {r}: rms {:.4e} head {:?}",
                                            (seg.iter().map(|x| x * x).sum::<f32>() / row as f32)
                                                .sqrt(),
                                            &seg[..4]
                                        );
                                    }
                                }
                            }
                            eprintln!(
                                "[xing-graph] REPLAY at kv_pos {} head top5 [{}]",
                                graph.buffers.current_pos,
                                parts.join(" ")
                            );
                        }
                    }
                    if let Ok(b) = as_rocm(g.meaned.as_ref()) {
                        if let Ok(v) = b.to_cpu_vec_f32() {
                            let rms = (v.iter().map(|x| x * x).sum::<f32>()
                                / v.len().max(1) as f32)
                                .sqrt();
                            eprintln!(
                                "[xing-graph] HEADINPUT pos {} rms {rms:.6e} head {:?}",
                                graph.buffers.current_pos,
                                &v[..v.len().min(4)]
                            );
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn eager_kv_seed_sources<'a>(
        &self,
        session: &'a dyn grim_core::session::SessionT,
        valid_rows: u32,
    ) -> Result<Vec<Option<EagerKvSource<'a>>>> {
        let caches = session
            .model_state()
            .and_then(|s| {
                s.downcast_ref::<Vec<Option<(grim_tensor::Tensor, grim_tensor::Tensor)>>>()
            })
            .ok_or_else(|| {
                grim_core::error::Error::Backend(
                    "xing40 seed: session state must be the per-layer latent kv vec".into(),
                )
            })?;
        let latent_dim = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;
        let mut out: Vec<Option<EagerKvSource<'a>>> = Vec::with_capacity(self.layers.len());
        for c in caches.iter() {
            match c {
                Some((latent, _)) => {
                    let storage = latent.storage().as_ref();
                    let k_dev = storage
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .and_then(|r| r.device_ptr())
                        .ok_or_else(|| {
                            grim_core::error::Error::Backend(
                                "xing40 seed: latent cache has no device ptr".into(),
                            )
                        })? as *const f32;
                    // Clamp to the rows the cache actually holds. run.rs
                    // seeds BEFORE the step's eager forward runs, so the
                    // caller's `valid_rows` is routinely one ahead of the
                    // session's real row count; honouring it copied one
                    // uninitialized row into the arena, and the replay then
                    // attended over a latent whose c_kv half was zeros while
                    // eager attended over the real one. Measured: arena row
                    // 35 head [0,0,0,0] while every eager row's c_kv rms
                    // was ~1.33.
                    let have = latent.shape().dim(0).unwrap_or(0) as u32;
                    let rows = valid_rows.min(have);
                    if rows != valid_rows {
                        eprintln!(
                            "[xing40-graph] kv seed: clamped valid_rows {valid_rows} -> {rows} \
                             (cache holds {have} rows)"
                        );
                    }
                    out.push(Some(EagerKvSource {
                        k_dev,
                        v_dev: k_dev,
                        prefill_len: rows,
                        kv_stride: latent_dim,
                        src_elem_bytes: if storage.dtype().arith == grim_tensor::ArithType::F16 {
                            2
                        } else {
                            4
                        },
                        // MLA latent cache: no int8 scale sidecar.
                        k_scales_dev: None,
                        v_scales_dev: None,
                        gdl_state: None,
                        device_ordinal: 0,
                        _anchor: std::marker::PhantomData,
                    }));
                }
                None => out.push(None),
            }
        }
        eprintln!(
            "[xing40-graph] kv seed: {} of {} layers have an eager latent cache (valid_rows {valid_rows}, latent_dim {latent_dim})",
            out.iter().filter(|x| x.is_some()).count(),
            out.len()
        );
        Ok(out)
    }
}

/// Eager-path Hadamard transform for a single activation tensor (prefill).
/// Mirrors the per-linear transform in `linear_into_named_dedup` but operates
/// on a `Tensor` instead of a `Storage`, so the prefill path can stay in the
/// rotated domain. Returns `x` unchanged when no plan is active or the
/// (layer, what) pair is not folded.
pub fn hadamard_transform_tensor(x: &grim_tensor::Tensor, layer: usize, what: &str) -> Result<grim_tensor::Tensor> {
    if std::env::var_os("GRIM_EAGER_HADAMARD").as_deref() == Some(std::ffi::OsStr::new("0")) { return Ok(x.clone()); }
    let Some(plan) = current_hadamard_plan() else { return Ok(x.clone()); };
    let canonical = match what {
        "attn.wo_out" | "attn_out" | "wo" => "attn_output",
        "kda.attn_qkv" => "attn_qkv",
        "kda.attn_gate" => "attn_gate",
        "kda.attn_q" => "attn_q",
        "kda.attn_k" => "attn_k",
        "kda.attn_v" => "attn_v",
        other => other,
    };
    if !plan.linear_folded(layer, canonical) {
        return Ok(x.clone());
    }
    let in_dim = x.shape().dims().last().copied().unwrap_or(0) as usize;
    if in_dim == 0 { return Ok(x.clone()); }
    let batch = x.shape().elem_count() / in_dim;
    let n_blk = (in_dim / plan.block_size as usize) as u32;

    // `GRIM_HADAMARD_CPU=1` forces the FWHT to run on the host via
    // `fwht_signed_f32` — the same butterfly the reference llama-prism runs on
    // CPU (`ggml_compute_forward_fwht`). This makes the transform bit-identical
    // to the reference, eliminating the GPU-vs-CPU rounding drift that
    // compounds across 64 layers x decode steps and flips near-tie logits
    // (Gate D t18 flip). Slower than the GPU kernel (D2H/H2D per transform) but
    // used only for parity verification.
    let use_cpu_fwht = std::env::var_os("GRIM_HADAMARD_CPU").is_some();

    match x.device() {
        grim_tensor::Device::Rocm(ord) => {
            if use_cpu_fwht {
                return hadamard_transform_tensor_cpu(x, &plan, canonical, batch, in_dim, n_blk);
            }
            let dev = grim_backend_rocm::RocmDevice::shared(*ord);
            let out_shape = grim_tensor::Shape::new(vec![batch, in_dim]);
            let out_storage = dev.zeros(&out_shape, grim_tensor::DType::F32)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            let out = grim_tensor::Tensor::new(
                std::sync::Arc::from(out_storage),
                out_shape,
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                x.device().clone(),
            );
            let src = grim_backend_rocm::device::util::as_rocm(x.storage().as_ref())
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            let dst = grim_backend_rocm::device::util::as_rocm(out.storage().as_ref())
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            if canonical == "ssm_out" {
                if let Some((hd, nk, rep)) = plan.ssm_perm {
                    let scratch_storage = dev.zeros(
                        &grim_tensor::Shape::new(vec![batch * in_dim]),
                        grim_tensor::DType::F32,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
                    let scratch_s = grim_backend_rocm::device::util::as_rocm(scratch_storage.as_ref())
                        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
                    grim_backend_rocm::device::hadamard_launch::launch_gdn_perm(
                        &dev, src, scratch_s, batch, hd, nk, rep,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("hadamard gdn_perm: {e}")))?;
                    let signs = plan.signs_for(&dev, in_dim)
                        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                        .ok_or_else(|| grim_core::error::Error::Backend(format!("prism.hadamard has no sign vector for width {in_dim}")))?;
                    grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                        &dev, scratch_s, dst, Some(&*signs), 1024, n_blk, batch,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("hadamard fwht: {e}")))?;
                } else {
                    let signs = plan.signs_for(&dev, in_dim)
                        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                        .ok_or_else(|| grim_core::error::Error::Backend(format!("prism.hadamard has no sign vector for width {in_dim}")))?;
                    grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                        &dev, src, dst, Some(&*signs), 1024, n_blk, batch,
                    )
                    .map_err(|e| grim_core::error::Error::Backend(format!("hadamard fwht: {e}")))?;
                }
            } else {
                let signs = plan.signs_for(&dev, in_dim)
                    .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                    .ok_or_else(|| grim_core::error::Error::Backend(format!("prism.hadamard has no sign vector for width {in_dim}")))?;
                grim_backend_rocm::device::hadamard_launch::launch_fwht_signed_tiled(
                    &dev, src, dst, Some(&*signs), 1024, n_blk, batch,
                )
                .map_err(|e| grim_core::error::Error::Backend(format!("hadamard fwht: {e}")))?;
            }
            dev.synchronize();
            Ok(out)
        }
        grim_tensor::Device::Cpu => {
            let signs = plan.signs.get(&in_dim).ok_or_else(|| {
                grim_core::error::Error::Backend(format!("prism.hadamard has no sign vector for width {in_dim}"))
            })?;
            let mut xv = x.to_vec_f32()?;
            if canonical == "ssm_out" {
                if let Some((hd, nk, rep)) = plan.ssm_perm {
                    for b in 0..batch {
                        let base = b * in_dim;
                        let mut tmp = vec![0.0f32; in_dim];
                        for off in 0..in_dim {
                            let i0 = off % hd;
                            let i1 = (off / hd) % nk;
                            let i2 = off / (hd * nk);
                            let new_off = i0 + i2 * hd + i1 * hd * rep;
                            tmp[new_off] = xv[base + off];
                        }
                        xv[base..base + in_dim].copy_from_slice(&tmp);
                    }
                }
            }
            for b in 0..batch {
                let base = b * in_dim;
                for blk in 0..n_blk as usize {
                    let off = base + blk * 1024;
                    let mut slice = xv[off..off + 1024].to_vec();
                    let si: Vec<i32> = signs[blk * 1024..(blk + 1) * 1024].to_vec();
                    grim_quant::hadamard::fwht_signed_f32(&mut slice, &si);
                    xv[off..off + 1024].copy_from_slice(&slice);
                }
            }
            Ok(grim_backend_cpu::cpu_tensor(xv, x.shape().clone()))
        }
        _ => Ok(x.clone()),
    }
}

/// CPU-based FWHT for a ROCm-resident activation tensor. Copies the tensor to
/// the host, runs `fwht_signed_f32` (the same butterfly the reference
/// llama-prism runs on CPU via `ggml_compute_forward_fwht`), and copies the
/// result back to the device. Used with `GRIM_HADAMARD_CPU=1` to eliminate
/// GPU-vs-CPU rounding drift in the Hadamard transform.
fn hadamard_transform_tensor_cpu(
    x: &grim_tensor::Tensor,
    plan: &HadamardPlan,
    canonical: &str,
    batch: usize,
    in_dim: usize,
    n_blk: u32,
) -> Result<grim_tensor::Tensor> {
    let signs = plan.signs.get(&in_dim).ok_or_else(|| {
        grim_core::error::Error::Backend(format!("prism.hadamard has no sign vector for width {in_dim}"))
    })?;

    let dev = match x.device() {
        grim_tensor::Device::Rocm(ord) => grim_backend_rocm::RocmDevice::shared(*ord),
        _ => return Ok(x.clone()),
    };

    // Copy GPU tensor to host
    let src = grim_backend_rocm::device::util::as_rocm(x.storage().as_ref())
        .map_err(|e| grim_core::error::Error::Backend(format!("hadamard cpu src: {e}")))?;
    dev.synchronize();
    let bytes = src.copy_to_host().map_err(|e| grim_core::error::Error::Backend(format!("hadamard cpu d2h: {e}")))?;
    let mut xv: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    // Apply GDN perm for ssm_out (same as the CPU path above)
    if canonical == "ssm_out" {
        if let Some((hd, nk, rep)) = plan.ssm_perm {
            for b in 0..batch {
                let base = b * in_dim;
                let mut tmp = vec![0.0f32; in_dim];
                for off in 0..in_dim {
                    let i0 = off % hd;
                    let i1 = (off / hd) % nk;
                    let i2 = off / (hd * nk);
                    let new_off = i0 + i2 * hd + i1 * hd * rep;
                    tmp[new_off] = xv[base + off];
                }
                xv[base..base + in_dim].copy_from_slice(&tmp);
            }
        }
    }

    // Apply signs + FWHT per 1024-bit block — same as the reference CPU path.
    for b in 0..batch {
        let base = b * in_dim;
        for blk in 0..n_blk as usize {
            let off = base + blk * 1024;
            let mut slice = xv[off..off + 1024].to_vec();
            let si: Vec<i32> = signs[blk * 1024..(blk + 1) * 1024].to_vec();
            grim_quant::hadamard::fwht_signed_f32(&mut slice, &si);
            xv[off..off + 1024].copy_from_slice(&slice);
        }
    }

    // Copy result back to GPU
    dev.synchronize();
    let out_storage = dev.from_cpu(&xv, &grim_tensor::Shape::new(vec![batch, in_dim]), grim_tensor::DType::F32)
        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
    let out = grim_tensor::Tensor::new(
        std::sync::Arc::from(out_storage),
        grim_tensor::Shape::new(vec![batch, in_dim]),
        grim_tensor::DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        x.device().clone(),
    );
    Ok(out)
}

/// Inverse Hadamard transform for token embeddings (FWHT then signs).
pub fn hadamard_inverse_token_embd(x: &grim_tensor::Tensor, hidden: usize) -> Result<grim_tensor::Tensor> {
    if std::env::var_os("GRIM_EAGER_HADAMARD").as_deref() == Some(std::ffi::OsStr::new("0")) { return Ok(x.clone()); }
    let Some(plan) = current_hadamard_plan() else { return Ok(x.clone()); };
    if !plan.inverse.contains("token_embd.weight") {
        return Ok(x.clone());
    }
    let batch = x.shape().elem_count() / hidden;
    let n_blk = (hidden / plan.block_size as usize) as u32;
    match x.device() {
        grim_tensor::Device::Rocm(ord) => {
            let dev = grim_backend_rocm::RocmDevice::shared(*ord);
            let signs = plan.signs_for(&dev, hidden)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                .ok_or_else(|| grim_core::error::Error::Backend(format!("prism.hadamard has no sign vector for width {hidden}")))?;
            let sign_vec: Vec<i32> = {
                let b = signs.copy_to_host().map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
                let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
                v.iter().map(|&x| if x < 0.0 { -1 } else { 1 }).collect()
            };
            let batch = x.shape().elem_count() / hidden;
            let n_blk = hidden / plan.block_size as usize;
            let src = grim_backend_rocm::device::util::as_rocm(x.storage().as_ref())
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            let bytes = src.copy_to_host().map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            let mut xv: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
            for b in 0..batch {
                let base = b * hidden;
                for blk in 0..n_blk {
                    let off = base + blk * 1024;
                    let mut slice = xv[off..off + 1024].to_vec();
                    grim_quant::hadamard::fwht_f32(&mut slice);
                    for i in 0..1024 {
                        slice[i] *= sign_vec[blk * 1024 + i] as f32;
                    }
                    xv[off..off + 1024].copy_from_slice(&slice);
                }
            }
            let out_shape = grim_tensor::Shape::new(vec![batch, hidden]);
            let out_storage = dev.from_cpu(&xv, &out_shape, grim_tensor::DType::F32)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            let out = grim_tensor::Tensor::new(
                std::sync::Arc::from(out_storage),
                out_shape,
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                x.device().clone(),
            );
            Ok(out)
        }
        grim_tensor::Device::Cpu => {
            let signs = plan.signs.get(&hidden).ok_or_else(|| {
                grim_core::error::Error::Backend(format!("prism.hadamard has no sign vector for width {hidden}"))
            })?;
            let mut xv = x.to_vec_f32()?;
            for b in 0..batch {
                let base = b * hidden;
                for blk in 0..n_blk as usize {
                    let off = base + blk * 1024;
                    let mut slice = xv[off..off + 1024].to_vec();
                    // FWHT then signs
                    grim_quant::hadamard::fwht_f32(&mut slice);
                    for i in 0..1024 {
                        slice[i] *= signs[blk * 1024 + i] as f32;
                    }
                    xv[off..off + 1024].copy_from_slice(&slice);
                }
            }
            Ok(grim_backend_cpu::cpu_tensor(xv, x.shape().clone()))
        }
        _ => Ok(x.clone()),
    }
}

impl crate::inkling2_loop::Inkling2Loop {
    pub fn inkling2_run_mn_graph_step(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        tokens: &[u32],
        pos: u32,
        real_seq: usize,
    ) -> Result<grim_tensor::Tensor> {
        let seq = tokens.len().max(1);
        let real_seq = real_seq.min(seq).max(1);
        // GRIM_INKLING2_GRAPH_DBG localization state: warmup 1's per-application
        // hidden states (eager execution of this exact walk), compared against
        // the replay's below. Empty unless the debug env is set.
        let mut warm_dbg: Vec<Option<Vec<f32>>> = Vec::new();
        if graph_slot.is_none() {
            let (free_b, _q, total_b) = grim_backend_rocm::vram_info_detailed(0);
            let (f1, _q1, t1) = grim_backend_rocm::vram_info_detailed(1);
            eprintln!(
                "[inkling2 m=n] pre-alloc VRAM: gpu0 {}/{} MiB free, gpu1 {}/{} MiB free",
                free_b / (1024 * 1024), total_b / (1024 * 1024),
                f1 / (1024 * 1024), t1 / (1024 * 1024),
            );
            let kv_cap = std::env::var("GRIM_KV_CACHE_LEN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 64)
                .unwrap_or(4096);
            let cap_seq = std::env::var("GRIM_INKLING2_GRAPH_M")
                .or_else(|_| std::env::var("GRIM_DFLASH2_GRAPH_M"))
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .map(|n| n.max(seq))
                .unwrap_or_else(|| (crate::native_mtp::MtpDepthProvider::mtp_depth(self) + 1).max(seq).min(8));
            let mut cap_tokens = tokens.to_vec();
            cap_tokens.resize(cap_seq, *tokens.last().unwrap_or(&0));
            let mut g = self.get_or_create_decode_graph(kv_cap, cap_seq)?;
            self.inkling2_attach_graph(session, g.buffers.max_ctx)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            // Two executed warmups (kernel modules resolved; ring taps restored
            // by the walk's snapshot). The appended KV rows at pos..pos+seq are
            // overwritten identically by the first replay.
            self.inkling2_forward_capture_step_n(&mut g, &cap_tokens, true)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                self.inkling2_debug_tap_digest("warmup1");
            }
            // Snapshot warmup 1's dbg banks NOW: warmup 2 and the replay
            // overwrite the same buffers. Warmup 1 runs eagerly at the same
            // position as the first replay, so it is the apples-to-apples
            // reference for the captured walk.
            if std::env::var_os("GRIM_INKLING2_GRAPH_DBG").is_some() {
                for o in 0..2 {
                    warm_dbg.push(self.inkling2_read_dbg(o));
                }
            }
            self.inkling2_forward_capture_step_n(&mut g, &cap_tokens, true)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                self.inkling2_debug_tap_digest("warmup2");
            }
            // M0 phase markers (GRIM_VRAM_PHASES=1): free VRAM at each graph
            // phase, so a peak can be attributed without sampling.
            let vram_phase = |tag: &str| {
                if std::env::var("GRIM_VRAM_PHASES").as_deref() == Ok("1") {
                    let (f0, _q0, t0) = grim_backend_rocm::vram_info_detailed(0);
                    let (f1, _q1, t1) = grim_backend_rocm::vram_info_detailed(1);
                    eprintln!(
                        "[vram-phase] {tag}: free gpu0 {} MiB / {} MiB, gpu1 {} MiB / {} MiB",
                        f0 / (1 << 20), t0 / (1 << 20), f1 / (1 << 20), t1 / (1 << 20)
                    );
                }
            };
            vram_phase("warmups done");
            if let Err(e) = g.begin_capture() {
                let _ = g.abort_capture();
                return Err(grim_core::error::Error::Backend(format!(
                    "inkling2 m=n: begin_capture failed: {e}"
                )));
            }
            // Keep the inner error: collapsing both results into one "capture
            // failed" hid the actual cause at the exact moment it mattered.
            if let Err(e) = self.inkling2_forward_capture_step_n(&mut g, &cap_tokens, false) {
                let _ = g.abort_capture();
                return Err(grim_core::error::Error::Backend(format!(
                    "inkling2 m=n: capture walk failed: {e}"
                )));
            }
            if let Err(e) = g.end_capture() {
                let _ = g.abort_capture();
                return Err(grim_core::error::Error::Backend(format!(
                    "inkling2 m=n: end_capture failed: {e}"
                )));
            }
            g.buffers.current_pos = pos;
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                self.inkling2_debug_tap_digest("capture");
            }
            vram_phase("captured");
            *graph_slot = Some(Box::new(g));
        }
        let g = graph_slot
            .as_mut()
            .and_then(|a| a.downcast_mut::<DecodeGraph>())
            .ok_or_else(|| grim_core::error::Error::Backend("inkling2 m=n: bad graph slot".into()))?;
        let captured_batch = g.buffers.head_output.shape().dims().first().copied().unwrap_or(seq);
        // A LONGER window than the captured batch cannot be served: the
        // `resize` below would truncate the token list while the logits slice
        // still assumes `seq` rows (garbage rows, no error). Refuse loudly;
        // the MTP adapter turns this into an eager-verify fallback.
        if seq > captured_batch {
            return Err(grim_core::error::Error::Backend(format!(
                "inkling2 m=n: verify window {seq} longer than captured batch {captured_batch} \
                 (recapture unsupported)"
            )));
        }
        // Multi-row verify is allowed by default; set GRIM_INKLING2_PAD_REPLAY=0 to force per-row verify.
        if seq > 1 && inkling2_multi_row_verify_refused() {
            return Err(grim_core::error::Error::Backend(format!(
                "inkling2 m=n: multi-row verify ({seq} rows) disabled by GRIM_INKLING2_PAD_REPLAY=0"
            )));
        }
        let mut stage_tokens = tokens.to_vec();
        stage_tokens.resize(captured_batch, *tokens.last().unwrap_or(&0));
        g.buffers.current_pos = pos;
        self.inkling2_write_replay_scalars_n(g, captured_batch, real_seq)?;
        {
            let ord = g
                .buffers
                .inkling_step_scratch
                .as_ref()
                .map(|st| st.device_ordinal())
                .unwrap_or(0);
            grim_backend_rocm::decode_graph_buffers::write_embeddings_to_buffer_batch(
                &grim_backend_rocm::RocmDevice::shared(ord),
                &g.buffers.token_ids_dev,
                &stage_tokens,
            )
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        }
        if std::env::var_os("GRIM_MTP_TRACE").is_some() {
            if let Some((kv_len, k_len, v_len)) = self.inkling2_trace_slot0() {
                eprintln!(
                    "[mtp-trace] stage=state(graph-replay) pos={pos} kv_len={kv_len} k_len={k_len} v_len={v_len}"
                );
            }
        }
        g.replay().map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            self.inkling2_debug_tap_digest("replay");
        }

        // GRIM_INKLING2_GRAPH_DBG: diff warmup 1 (eager) vs replay (graph),
        // application by application, and name the FIRST divergent slot.
        if !warm_dbg.is_empty() {
            let hidden = self.cfg.hidden_size;
            let rows = captured_batch * hidden;
            // Debug-only tolerance: default 1e-3, lowered via GRIM_INKLING2_DBG_EPS
            // to find the first app that differs bitwise between eager warmup and
            // graph replay.
            let dbg_eps: f32 = std::env::var("GRIM_INKLING2_DBG_EPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1e-3);
            for ord in 0..warm_dbg.len() {
                let Some(w) = warm_dbg[ord].as_ref() else { continue };
                let Some(r) = self.inkling2_read_dbg(ord) else { continue };
                let napp = self.total_slots();
                if rows == 0 || w.len() != r.len() || w.len() < (napp + 4) * rows {
                    eprintln!(
                        "[mn-dbg] gpu{ord}: bank len {} vs {} (need {}) - skip",
                        w.len(),
                        r.len(),
                        (napp + 4) * rows
                    );
                    continue;
                }
                let mut first: Option<(usize, usize, f32)> = None;
                let mut bad_apps = 0usize;
                for a in 0..napp {
                    let mut app_bad = false;
                    let mut app_max = 0.0f32;
                    let mut app_row = 0usize;
                    let mut d0 = 0.0f32;
                    for row in 0..captured_batch {
                        let off = a * rows + row * hidden;
                        let mut d = 0.0f32;
                        for i in 0..hidden {
                            d = d.max((w[off + i] - r[off + i]).abs());
                        }
                        if row == 0 {
                            d0 = d;
                        }
                        if !d.is_finite() {
                            eprintln!("[mn-dbg] gpu{ord} app {a} row {row}: NON-FINITE diff");
                            app_bad = true;
                        } else if d > dbg_eps {
                            app_bad = true;
                            if d > app_max {
                                app_max = d;
                                app_row = row;
                            }
                            if first.is_none() {
                                first = Some((a, row, d));
                            }
                        }
                    }
                    if app_bad {
                        bad_apps += 1;
                        if std::env::var_os("GRIM_INKLING2_GRAPH_PERAPP").is_some() {
                            eprintln!(
                                "[mn-dbg] gpu{ord} app {a}: row0={d0:.2e} max={app_max:.2e} row {app_row} r0=[{:.5} {:.5}]",
                                r[a * rows], r[a * rows + 1]
                            );
                        }
                    }
                }
                match first {
                    Some((a, row, d)) => eprintln!(
                        "[mn-dbg] gpu{ord}: FIRST DIVERGENT app {a} row {row}: max|warmup-replay| = {d:.3e} ({bad_apps}/{napp} apps diverge)"
                    ),
                    None => eprintln!("[mn-dbg] gpu{ord}: all {napp} apps match (<={dbg_eps:e})"),
                }
                // Sub-stage taps of layer 0 (spare app slots napp..napp+4):
                // 0 = attention+conv out, 1 = MoE raw out.
                for sub in 0..4 {
                    let off0 = (napp + sub) * rows;
                    let mut worst = 0.0f32;
                    let mut worst_row = 0usize;
                    for row in 0..captured_batch {
                        for i in 0..hidden {
                            let off = off0 + row * hidden + i;
                            let d = (w[off] - r[off]).abs();
                            if d > worst {
                                worst = d;
                                worst_row = row;
                            }
                        }
                    }
                    if worst > dbg_eps {
                        let mut rowd = String::new();
                        for row in 0..captured_batch {
                            let mut d = 0.0f32;
                            for i in 0..hidden {
                                let off = off0 + row * hidden + i;
                                d = d.max((w[off] - r[off]).abs());
                            }
                            rowd.push_str(&format!("{d:.2e} "));
                        }
                        eprintln!(
                            "[mn-dbg] gpu{ord} sub{sub} (worst row {worst_row}) per-row max|warmup-replay| = [{rowd}]"
                        );
                    }
                }
            }
        }

        // Logits readout: head_output is [batch, unpadded_vocab] (softcapped);
        // serve only the real rows. B4 extension (2026-12-23): with
        // `inkling2_logits_stay_on_device()` (GRIM_INKLING2_DEVLOGITS kill
        // switch, default on) the real rows stay on the GPU — one D2D copy
        // into a fresh [seq, vocab] storage, no host round trip — so the
        // wrapper's device-verify route can consume them directly. The host
        // copy remains the fallback (dumps/debug tooling reads it).
        let vocab = self.cfg.unpadded_vocab_size;
        let logits: grim_tensor::Tensor = if crate::inkling2_loop::inkling2_logits_stay_on_device() {
            let Device::Rocm(dev_ord) = self.device else {
                return Err(grim_core::error::Error::Backend(
                    "inkling2 m=n: device logits requested on a non-ROCm device".into(),
                ));
            };
            let rocm = grim_backend_rocm::RocmDevice::shared(dev_ord as usize);
            let out = grim_backend_rocm::RocmStorage::alloc_gpu(
                &grim_tensor::Shape::new(vec![seq, vocab]),
                grim_tensor::DType::F32,
                &rocm.allocator_handle(),
                dev_ord,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("inkling2 m=n logits dev: {e}")))?;
            use grim_tensor::backend::MemoryOps as _;
            rocm.copy_bytes_into(
                &out,
                0,
                g.buffers.head_output.as_ref(),
                0,
                seq * vocab * std::mem::size_of::<f32>(),
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("inkling2 m=n logits d2d: {e}")))?;
            grim_tensor::Tensor::new(
                std::sync::Arc::new(out) as std::sync::Arc<dyn grim_tensor::BackendStorage>,
                grim_tensor::Shape::new(vec![seq, vocab]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
                Device::Rocm(dev_ord),
            )
        } else {
            let logits_v = g
                .buffers
                .head_output
                .to_cpu_vec_f32()
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            let logits_v = logits_v.into_iter().take(seq * vocab).collect::<Vec<f32>>();
            grim_backend_cpu::cpu_tensor(logits_v, grim_tensor::Shape::new(vec![seq, vocab]))
        };

        if self.inkling2_dev_taps_only() {
            // Device taps are consumed via `inkling2_dflash2_taps_dev_ptrs`;
            // skip the 4 redundant blocking tap D2Hs per replay (the GPU replay
            // is still drained by the verify decision readback).
            // `GRIM_INKLING2_PUBLISH_TAPS=1` restores the host publish.
            self.inkling2_publish_taps_meta(pos as usize, seq);
        } else {
            self.inkling2_publish_mn_taps(pos as usize, seq);
        }
        Ok(logits)
    }

}

/// True when multi-row Inkling verify is explicitly disabled.
/// Multi-row verify is allowed by default; set `GRIM_INKLING2_PAD_REPLAY=0`
/// (or `false`/`off`) to force per-row verify.
pub fn inkling2_multi_row_verify_refused() -> bool {
    inkling2_multi_row_verify_refused_for(
        std::env::var("GRIM_INKLING2_PAD_REPLAY").ok().as_deref(),
    )
}

/// Pure form of the refusal predicate (testable without mutating the
/// process environment): multi-row verify is enabled by default now that
/// per-row causal scalars and sconv ring clamping pass all 13 parity gates;
/// `GRIM_INKLING2_PAD_REPLAY=0|false|off` opts out to per-row verify.
pub fn inkling2_multi_row_verify_refused_for(pad_replay: Option<&str>) -> bool {
    matches!(pad_replay, Some("0" | "false" | "off"))
}

#[cfg(test)]
mod multi_row_verify_refusal_tests {
    use super::inkling2_multi_row_verify_refused_for;

    /// The M=n refusal and the MTP per-row verify guard both read this
    /// predicate; this pins its contract.
    #[test]
    fn pad_replay_opt_out_only_when_explicitly_disabled() {
        assert!(!inkling2_multi_row_verify_refused_for(None));
        assert!(!inkling2_multi_row_verify_refused_for(Some("1")));
        assert!(!inkling2_multi_row_verify_refused_for(Some("true")));
        assert!(inkling2_multi_row_verify_refused_for(Some("0")));
        assert!(inkling2_multi_row_verify_refused_for(Some("false")));
        assert!(inkling2_multi_row_verify_refused_for(Some("off")));
    }
}
