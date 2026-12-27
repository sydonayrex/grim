//! Per-family small-M (decode m=1, MTP/verify m=2..8) dispatch policy.
//!
//! Two layers:
//! - [`FamilyParams`] - knobs that are genuinely model-family-specific
//!   (KV arena, MTP window/width, GDN chunk minimum, QSA gather, ...).
//! - [`FormatParams`] - per-format GEMV arm choice. The caller keys these by
//!   `(format, m, n, k)`; the family table only seeds the defaults.
//!
//! [`ModelFlavor`] identifies the family from the architecture plus checkpoint
//! geometry. See `plans/PLAN-small-m-remaining.md` (the surviving record; the
//! earlier `PLAN-small-m-autotune-knobs.md` was never written to disk).

use serde::{Deserialize, Serialize};

use crate::architecture::ModelArchitecture;

/// Model family identity for the small-M policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFlavor {
    Qwen35Dense,
    Qwen35Moe,
    Qwen38FlashNext,
    Qwen4,
    Inkling2Mini,
}

impl ModelFlavor {
    pub const ALL: [ModelFlavor; 5] = [
        ModelFlavor::Qwen35Dense,
        ModelFlavor::Qwen35Moe,
        ModelFlavor::Qwen38FlashNext,
        ModelFlavor::Qwen4,
        ModelFlavor::Inkling2Mini,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ModelFlavor::Qwen35Dense => "qwen35_dense",
            ModelFlavor::Qwen35Moe => "qwen35_moe",
            ModelFlavor::Qwen38FlashNext => "qwen38_flash_next",
            ModelFlavor::Qwen4 => "qwen4",
            ModelFlavor::Inkling2Mini => "inkling2_mini",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "qwen35" | "qwen35_dense" | "qwen35-dense" | "qwen3.5" | "qwen3_5" => {
                Some(ModelFlavor::Qwen35Dense)
            }
            "qwen35_moe" | "qwen35-moe" => Some(ModelFlavor::Qwen35Moe),
            "qwen38" | "qwen38_flash_next" | "qwen38-flash-next" | "flash_next" | "qwen3.8" => {
                Some(ModelFlavor::Qwen38FlashNext)
            }
            "qwen4" | "qwen4_moe" | "qwen4-moe" | "qwen4_exp" | "qwen4.0" => Some(ModelFlavor::Qwen4),
            "inkling2" | "inkling2_mini" | "inkling2-mini" | "inkling2_loop" => {
                Some(ModelFlavor::Inkling2Mini)
            }
            _ => None,
        }
    }

    /// Map an architecture plus checkpoint geometry.
    ///
    /// Flash-Next and Qwen 4 share one trunk, so they are separated by
    /// geometry: Flash-Next is 48 layers / 512 experts, Qwen 4 is 40 / 256
    /// (`models/Qwen4MoE/config.json`). The cutoff is deliberately between the
    /// two known checkpoints; `GRIM_MODEL_FLAVOR` overrides it.
    pub fn resolve(arch: ModelArchitecture, num_layers: usize, num_experts: usize) -> Option<Self> {
        match arch {
            ModelArchitecture::Qwen35 => Some(ModelFlavor::Qwen35Dense),
            ModelArchitecture::Qwen35Moe => Some(ModelFlavor::Qwen35Moe),
            ModelArchitecture::Qwen38FlashNext => {
                if num_layers >= 44 || num_experts >= 512 {
                    Some(ModelFlavor::Qwen38FlashNext)
                } else {
                    Some(ModelFlavor::Qwen4)
                }
            }
            ModelArchitecture::Inkling2Loop => Some(ModelFlavor::Inkling2Mini),
            _ => None,
        }
    }

    /// Resolve with `GRIM_MODEL_FLAVOR` as the highest-precedence override.
    pub fn resolve_with_env(
        arch: ModelArchitecture,
        num_layers: usize,
        num_experts: usize,
        env: impl Fn(&str) -> Option<String>,
    ) -> Option<Self> {
        env("GRIM_MODEL_FLAVOR")
            .and_then(|v| Self::from_name(&v))
            .or_else(|| Self::resolve(arch, num_layers, num_experts))
    }

    pub fn resolve_from_env(arch: ModelArchitecture, num_layers: usize, num_experts: usize) -> Option<Self> {
        Self::resolve_with_env(arch, num_layers, num_experts, |k| std::env::var(k).ok())
    }
}

impl std::fmt::Display for ModelFlavor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// KV cache representation requested by the policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvArenaChoice {
    /// Keep the family's current resolution unchanged.
    Auto,
    Kv4,
    K8V4,
    F32,
}

/// Multi-row verify kernel mode for the MTP window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MtpWindowMode {
    /// Keep the current family/heuristic choice.
    Auto,
    /// Shared weight-read window (`GRIM_MTP_WINDOW_SHARED`).
    Shared,
    /// Multi-row window (`GRIM_MTP_WINDOW_MULTI`).
    Multi,
    /// Bitwise rowwise replay (`GRIM_MTP_ROWWISE_BLOCK`).
    Rowwise,
}

/// Q6_K LM-head window form (`GRIM_Q6K_HEAD_PATH`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Q6kHeadPath {
    /// Keep the current env/heuristic resolution.
    Auto,
    /// Measured form table.
    Table,
    /// Per-row bitwise window.
    Rowwise,
    /// Shared weight read.
    Shared,
    /// Shared read plus fused argmax.
    SharedArgmax,
    /// Bound screen.
    Screen,
    /// Bit-plane monotone bound with exact rescoring.
    Plane,
    /// Shared read + bound screen + fused argmax.
    Unified,
}

/// Family-specific small-M knobs. Every seed reproduces today's effective
/// default; nothing changes until a paired measurement accepts a new value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FamilyParams {
    pub kv_arena: KvArenaChoice,
    pub mtp_window_mode: MtpWindowMode,
    pub q6k_head_path: Q6kHeadPath,
    pub mtp_max_verify_width: u8,
    pub spec_width: bool,
    /// m at which the GDN prefill/verify path switches from per-step to the
    /// chunked scan. `0` = family has no GDN.
    pub gdn_chunk_min_m: u8,
    pub qsa_device_gather: bool,
    pub attn_deterministic_under_mtp: bool,
    /// Split-K arms for small-M attention (F16 / Q8_1 / GQA).
    pub attn_splitk: bool,
    /// Row count at which the MoE prefill switches from the per-pair kernel to
    /// the dequant-once GEMM.
    pub moe_prefill_gemm_min_rows: u8,
}

impl Default for FamilyParams {
    fn default() -> Self {
        Self {
            kv_arena: KvArenaChoice::Auto,
            mtp_window_mode: MtpWindowMode::Auto,
            q6k_head_path: Q6kHeadPath::Auto,
            mtp_max_verify_width: 8,
            spec_width: false,
            gdn_chunk_min_m: 0,
            qsa_device_gather: true,
            attn_deterministic_under_mtp: true,
            attn_splitk: true,
            moe_prefill_gemm_min_rows: 32,
        }
    }
}

impl FamilyParams {
    /// Per-family seed. These mirror today's effective defaults.
    pub fn seed(flavor: ModelFlavor) -> Self {
        let mut p = Self::default();
        match flavor {
            ModelFlavor::Qwen35Dense => {
                // Hybrid KDA-GDN + GQA; scan path from m>=3 (fused step at m=2).
                p.gdn_chunk_min_m = 3;
            }
            ModelFlavor::Qwen35Moe => {
                // Plain GQA, F32 KV, no GDN, no MTP head.
                p.kv_arena = KvArenaChoice::F32;
                p.gdn_chunk_min_m = 0;
            }
            ModelFlavor::Qwen38FlashNext => {
                // K8V4 at head_dim 256; chunked GDN scan from m>=4.
                p.kv_arena = KvArenaChoice::K8V4;
                p.gdn_chunk_min_m = 4;
            }
            ModelFlavor::Qwen4 => {
                p.kv_arena = KvArenaChoice::K8V4;
                p.gdn_chunk_min_m = 4;
            }
            ModelFlavor::Inkling2Mini => {
                // F32 default, K8V4 opt-in; looped attention has no GDN.
                p.kv_arena = KvArenaChoice::F32;
                p.gdn_chunk_min_m = 0;
            }
        }
        p
    }

    /// Apply the documented env escape hatches on top of a seed. Injected
    /// lookup keeps this testable without touching the process env.
    pub fn apply_env(&mut self, env: impl Fn(&str) -> Option<String>) {
        if let Some(v) = env("GRIM_KV_ARENA") {
            match v.trim().to_ascii_lowercase().as_str() {
                "k8v4" => self.kv_arena = KvArenaChoice::K8V4,
                "kv4" | "k4v4" => self.kv_arena = KvArenaChoice::Kv4,
                "f32" | "fp32" => self.kv_arena = KvArenaChoice::F32,
                _ => {}
            }
        }
        if truthy(env("GRIM_MTP_WINDOW_SHARED").as_deref()) {
            self.mtp_window_mode = MtpWindowMode::Shared;
        } else if truthy(env("GRIM_MTP_WINDOW_MULTI").as_deref()) {
            self.mtp_window_mode = MtpWindowMode::Multi;
        } else if truthy(env("GRIM_MTP_ROWWISE_BLOCK").as_deref()) {
            self.mtp_window_mode = MtpWindowMode::Rowwise;
        }
        if let Some(v) = env("GRIM_SPEC_WIDTH") {
            self.spec_width = truthy(Some(&v));
        }
        if let Some(v) = env("GRIM_QSA_DEVICE_GATHER") {
            self.qsa_device_gather = !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            );
        }
        if let Some(v) = env("GRIM_ATTN_DETERMINISTIC") {
            self.attn_deterministic_under_mtp = truthy(Some(&v));
        }
        if let Some(v) = env("GRIM_MOE_PREFILL_GEMM") {
            self.moe_prefill_gemm_min_rows = if truthy(Some(&v)) { 32 } else { u8::MAX };
        }
    }
}

/// Per-format small-M GEMV arms. Keyed by `(format, m, n, k)` at the call site.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FormatParams {
    pub dot4: bool,
    /// Lowest m that selects the dual-row arm (`u8::MAX` = never).
    pub rows_r2_min_m: u8,
    /// Lowest m that selects the four-row arm (`u8::MAX` = never).
    pub rows_r4_min_m: u8,
    pub sub_v3_at_m1: bool,
    pub q81_shared_prequant: bool,
    pub decode_w4a4: bool,
    pub exact_decode_gemv: bool,
    pub dot4_max_m: u8,
    pub wmma_max_m: u32,
}

impl Default for FormatParams {
    fn default() -> Self {
        Self {
            dot4: true,
            rows_r2_min_m: 2,
            rows_r4_min_m: 3,
            sub_v3_at_m1: true,
            q81_shared_prequant: true,
            decode_w4a4: false,
            exact_decode_gemv: false,
            dot4_max_m: 4,
            wmma_max_m: 16384,
        }
    }
}

impl FormatParams {
    /// The family only seeds; the measured per-format table overrides.
    pub fn seed(_flavor: ModelFlavor) -> Self {
        Self::default()
    }

    pub fn apply_env(&mut self, env: impl Fn(&str) -> Option<String>) {
        if let Some(v) = env("GRIM_DOT_GEMV") {
            self.dot4 = truthy(Some(&v));
        }
        if let Some(v) = env("GRIM_Q4K_ROWS_R2") {
            self.rows_r2_min_m = if truthy(Some(&v)) { 2 } else { u8::MAX };
        }
        if let Some(v) = env("GRIM_SUB_ROWS") {
            self.sub_v3_at_m1 = truthy(Some(&v));
        }
        if let Some(v) = env("GRIM_EAGER_Q81_CACHE") {
            self.q81_shared_prequant = truthy(Some(&v));
        }
        if let Some(v) = env("GRIM_DECODE_W4A4") {
            self.decode_w4a4 = truthy(Some(&v));
        }
        if let Some(v) = env("GRIM_DECODE_EXACT_GEMV") {
            self.exact_decode_gemv = truthy(Some(&v));
        }
        if let Some(v) = env("GRIM_PREFILL_DOT4_M_MAX").and_then(|v| v.parse::<u8>().ok()) {
            self.dot4_max_m = v;
        }
        if let Some(v) = env("GRIM_WMM_MAX_M").and_then(|v| v.parse::<u32>().ok()) {
            self.wmma_max_m = v;
        }
    }
}

fn truthy(v: Option<&str>) -> bool {
    match v {
        None => false,
        Some(s) => !matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
    }
}

/// Resolved policy for one loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmallMPolicy {
    pub flavor: ModelFlavor,
    pub family: FamilyParams,
    pub format: FormatParams,
}

impl SmallMPolicy {
    pub fn seed(flavor: ModelFlavor) -> Self {
        Self {
            flavor,
            family: FamilyParams::seed(flavor),
            format: FormatParams::seed(flavor),
        }
    }

    /// Seed, then env overrides (the highest-precedence layer).
    pub fn resolve(flavor: ModelFlavor, env: impl Fn(&str) -> Option<String>) -> Self {
        let mut p = Self::seed(flavor);
        p.family.apply_env(&env);
        p.format.apply_env(&env);
        p
    }

    pub fn resolve_from_env(flavor: ModelFlavor) -> Self {
        Self::resolve(flavor, |k| std::env::var(k).ok())
    }
}

/// On-disk small-M policy sidecar, kept separate from the Autotuner snapshot:
/// `.autotune_cache/{gpu_target}-{flavor}.small_m.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmallMSidecar {
    pub schema: u32,
    pub gpu_target: String,
    pub flavor: ModelFlavor,
    pub family: FamilyParams,
    pub format: FormatParams,
}

pub const SMALL_M_SIDECAR_SCHEMA: u32 = 1;

impl SmallMSidecar {
    pub fn new(policy: &SmallMPolicy, gpu_target: impl Into<String>) -> Self {
        Self {
            schema: SMALL_M_SIDECAR_SCHEMA,
            gpu_target: gpu_target.into(),
            flavor: policy.flavor,
            family: policy.family,
            format: policy.format,
        }
    }

    pub fn path(
        cache_dir: &std::path::Path,
        gpu_target: &str,
        flavor: ModelFlavor,
    ) -> std::path::PathBuf {
        cache_dir.join(format!("{gpu_target}-{flavor}.small_m.json"))
    }

    /// `Ok(None)` when the file does not exist.
    pub fn load(path: &std::path::Path) -> crate::Result<Option<Self>> {
        match std::fs::read(path) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).map_err(|e| {
                crate::Error::Config(format!("small-M sidecar {}: {e}", path.display()))
            })?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(crate::Error::Config(format!(
                "small-M sidecar {}: {e}",
                path.display()
            ))),
        }
    }

    pub fn save(&self, path: &std::path::Path) -> crate::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| {
                crate::Error::Config(format!("small-M sidecar dir {}: {e}", dir.display()))
            })?;
        }
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| crate::Error::Config(format!("small-M sidecar encode: {e}")))?;
        std::fs::write(path, bytes)
            .map_err(|e| crate::Error::Config(format!("small-M sidecar {}: {e}", path.display())))
    }

    /// Merge onto a policy, rejecting a flavor mismatch.
    pub fn apply_to(&self, policy: &mut SmallMPolicy) -> crate::Result<()> {
        if self.flavor != policy.flavor {
            return Err(crate::Error::Config(format!(
                "small-M sidecar flavor {} does not match policy flavor {}",
                self.flavor, policy.flavor
            )));
        }
        policy.family = self.family;
        policy.format = self.format;
        Ok(())
    }
}

/// Layered resolution: family seed < `grim.toml` `[small_m]` < policy sidecar < `GRIM_*` env.
pub fn resolve_layered(
    flavor: ModelFlavor,
    toml: Option<&SmallMPolicy>,
    sidecar: Option<&SmallMSidecar>,
    env: impl Fn(&str) -> Option<String>,
) -> crate::Result<SmallMPolicy> {
    let mut p = SmallMPolicy::seed(flavor);
    if let Some(t) = toml {
        p.family = t.family;
        p.format = t.format;
    }
    if let Some(s) = sidecar {
        s.apply_to(&mut p)?;
    }
    p.family.apply_env(&env);
    p.format.apply_env(&env);
    Ok(p)
}

/// Shared, installed policy for one loaded model. The model registry entry
/// owns one; forward passes push it onto the thread-local stack.
pub type SmallMPolicyHandle = std::sync::Arc<SmallMPolicyCell>;

/// Interior-mutable policy cell so a later load can re-install without
/// rebuilding the device.
#[derive(Debug)]
pub struct SmallMPolicyCell {
    policy: std::sync::RwLock<SmallMPolicy>,
}

impl SmallMPolicyCell {
    pub fn new(policy: SmallMPolicy) -> Self {
        Self {
            policy: std::sync::RwLock::new(policy),
        }
    }

    pub fn read(&self) -> SmallMPolicy {
        *self.policy.read().unwrap_or_else(|e| e.into_inner())
    }

    pub fn replace(&self, policy: SmallMPolicy) {
        *self.policy.write().unwrap_or_else(|e| e.into_inner()) = policy;
    }
}

thread_local! {
    static POLICY_STACK: std::cell::RefCell<Vec<SmallMPolicyHandle>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with `handle` as the calling context's policy. Nested calls stack,
/// and the previous handle is restored on exit (including on panic).
pub fn with_small_m_policy<R>(handle: &SmallMPolicyHandle, f: impl FnOnce() -> R) -> R {
    let _guard = enter_small_m_policy(handle);
    f()
}

/// Guard keeping a policy on this thread's stack until dropped.
pub struct SmallMPolicyGuard;

impl Drop for SmallMPolicyGuard {
    fn drop(&mut self) {
        POLICY_STACK.with(|s| {
            s.borrow_mut().pop();
        });
    }
}

/// Push `handle` for the current thread; the returned guard pops it on drop.
/// Use this instead of [`with_small_m_policy`] when the scope is a long-running
/// loop rather than a closure (e.g. the CLI decode loop).
pub fn enter_small_m_policy(handle: &SmallMPolicyHandle) -> SmallMPolicyGuard {
    POLICY_STACK.with(|s| s.borrow_mut().push(handle.clone()));
    SmallMPolicyGuard
}

/// The calling context's policy handle, or `None` outside a model forward.
pub fn current_small_m_policy() -> Option<SmallMPolicyHandle> {
    POLICY_STACK.with(|s| s.borrow().last().cloned())
}

/// The calling context's per-format tuning, read cheaply for hot dispatch sites.
pub fn current_format_params() -> Option<FormatParams> {
    POLICY_STACK.with(|s| s.borrow().last().map(|h| h.read().format))
}

/// The calling context's family-level knobs.
pub fn current_family_params() -> Option<FamilyParams> {
    POLICY_STACK.with(|s| s.borrow().last().map(|h| h.read().family))
}

/// The calling context's policy, or `seed` when no handle is installed
/// (tuning commands and server startup probes).
pub fn current_small_m_policy_or(seed: SmallMPolicy) -> SmallMPolicy {
    current_small_m_policy()
        .map(|h| h.read())
        .unwrap_or(seed)
}

/// Verdict for one candidate seed change under the paired protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedVerdict {
    Accept,
    Rollback,
}

fn median_ms(samples: &[f64]) -> f64 {
    let mut v = samples.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if v.is_empty() {
        return f64::NAN;
    }
    v[v.len() / 2]
}

/// Paired accept/rollback rule: same-session runs of the baseline and the
/// candidate, median ms/token, accept only on a >= 3% improvement with parity
/// green; otherwise roll back to the family seed.
pub fn judge_seed_change(
    baseline_ms: &[f64],
    candidate_ms: &[f64],
    parity_green: bool,
) -> SeedVerdict {
    if !parity_green || baseline_ms.is_empty() || candidate_ms.is_empty() {
        return SeedVerdict::Rollback;
    }
    let b = median_ms(baseline_ms);
    let c = median_ms(candidate_ms);
    if !(b > 0.0) || !c.is_finite() {
        return SeedVerdict::Rollback;
    }
    if (b - c) / b >= 0.03 {
        SeedVerdict::Accept
    } else {
        SeedVerdict::Rollback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn flavor_names_round_trip() {
        for f in ModelFlavor::ALL {
            assert_eq!(ModelFlavor::from_name(f.name()), Some(f));
        }
        assert_eq!(ModelFlavor::from_name("nope"), None);
    }

    #[test]
    fn architecture_maps_to_flavor() {
        assert_eq!(
            ModelFlavor::resolve(ModelArchitecture::Qwen35, 65, 0),
            Some(ModelFlavor::Qwen35Dense)
        );
        assert_eq!(
            ModelFlavor::resolve(ModelArchitecture::Qwen35Moe, 24, 64),
            Some(ModelFlavor::Qwen35Moe)
        );
        assert_eq!(
            ModelFlavor::resolve(ModelArchitecture::Inkling2Loop, 24, 128),
            Some(ModelFlavor::Inkling2Mini)
        );
    }

    #[test]
    fn flash_next_and_qwen4_split_by_geometry() {
        assert_eq!(
            ModelFlavor::resolve(ModelArchitecture::Qwen38FlashNext, 48, 512),
            Some(ModelFlavor::Qwen38FlashNext)
        );
        assert_eq!(
            ModelFlavor::resolve(ModelArchitecture::Qwen38FlashNext, 40, 256),
            Some(ModelFlavor::Qwen4)
        );
    }

    #[test]
    fn model_flavor_env_overrides_geometry() {
        let env = |k: &str| {
            (k == "GRIM_MODEL_FLAVOR").then(|| "qwen4".to_string())
        };
        assert_eq!(
            ModelFlavor::resolve_with_env(ModelArchitecture::Qwen38FlashNext, 48, 512, env),
            Some(ModelFlavor::Qwen4)
        );
    }

    #[test]
    fn seeds_reproduce_current_family_defaults() {
        // The documented per-family matrix: KV arena and the GDN chunk
        // threshold are the only fields that differ between families today.
        let matrix = [
            (ModelFlavor::Qwen35Dense, KvArenaChoice::Auto, 3u8),
            (ModelFlavor::Qwen35Moe, KvArenaChoice::F32, 0),
            (ModelFlavor::Qwen38FlashNext, KvArenaChoice::K8V4, 4),
            (ModelFlavor::Qwen4, KvArenaChoice::K8V4, 4),
            (ModelFlavor::Inkling2Mini, KvArenaChoice::F32, 0),
        ];
        for (flavor, kv, chunk) in matrix {
            let p = FamilyParams::seed(flavor);
            assert_eq!(p.kv_arena, kv, "{flavor} kv_arena");
            assert_eq!(p.gdn_chunk_min_m, chunk, "{flavor} gdn_chunk_min_m");
            // Shared defaults.
            assert_eq!(p.mtp_window_mode, MtpWindowMode::Auto, "{flavor}");
            assert_eq!(p.q6k_head_path, Q6kHeadPath::Auto, "{flavor}");
            assert!(p.attn_splitk, "{flavor}");
            assert!(p.attn_deterministic_under_mtp, "{flavor}");
            assert_eq!(p.moe_prefill_gemm_min_rows, 32, "{flavor}");
            assert_eq!(p.mtp_max_verify_width, 8, "{flavor}");
            assert!(!p.spec_width, "{flavor}");
            assert!(p.qsa_device_gather, "{flavor}");
        }
    }

    #[test]
    fn env_overrides_seed() {
        let env = |k: &str| match k {
            "GRIM_KV_ARENA" => Some("f32".to_string()),
            "GRIM_DOT_GEMV" => Some("0".to_string()),
            "GRIM_PREFILL_DOT4_M_MAX" => Some("8".to_string()),
            _ => None,
        };
        let p = SmallMPolicy::resolve(ModelFlavor::Qwen4, env);
        assert_eq!(p.family.kv_arena, KvArenaChoice::F32);
        assert!(!p.format.dot4);
        assert_eq!(p.format.dot4_max_m, 8);
    }

    #[test]
    fn no_env_keeps_seed() {
        let p = SmallMPolicy::resolve(ModelFlavor::Qwen4, no_env);
        assert_eq!(p, SmallMPolicy::seed(ModelFlavor::Qwen4));
    }

    #[test]
    fn seeds_never_enable_lossy_w4a4() {
        for f in ModelFlavor::ALL {
            assert!(!FormatParams::seed(f).decode_w4a4, "{f} seed enables w4a4");
        }
    }

    #[test]
    fn paired_protocol_accepts_only_real_wins_with_green_parity() {
        use super::{judge_seed_change, SeedVerdict};
        let base = [35.0, 35.4, 34.8, 35.1, 35.2];
        // 5% faster, parity green -> accept.
        let better = [33.2, 33.5, 33.0, 33.4, 33.3];
        assert_eq!(judge_seed_change(&base, &better, true), SeedVerdict::Accept);
        // 2% faster -> inside noise -> rollback.
        let marginal = [34.4, 34.7, 34.2, 34.6, 34.5];
        assert_eq!(judge_seed_change(&base, &marginal, true), SeedVerdict::Rollback);
        // Slower -> rollback.
        let worse = [36.0, 36.4, 35.8, 36.1, 36.2];
        assert_eq!(judge_seed_change(&base, &worse, true), SeedVerdict::Rollback);
        // Parity red vetoes even a huge win.
        let huge = [10.0; 5];
        assert_eq!(judge_seed_change(&base, &huge, false), SeedVerdict::Rollback);
        // Missing data -> rollback.
        assert_eq!(judge_seed_change(&[], &better, true), SeedVerdict::Rollback);
        assert_eq!(judge_seed_change(&base, &[], true), SeedVerdict::Rollback);
    }

    #[test]
    fn sidecar_round_trips_and_overrides_seed() {
        let dir = tempfile::tempdir().unwrap();
        let path = SmallMSidecar::path(dir.path(), "gfx1201", ModelFlavor::Qwen4);
        let mut policy = SmallMPolicy::seed(ModelFlavor::Qwen4);
        policy.family.gdn_chunk_min_m = 8;
        let sc = SmallMSidecar::new(&policy, "gfx1201");
        sc.save(&path).unwrap();

        let loaded = SmallMSidecar::load(&path).unwrap().unwrap();
        assert_eq!(loaded, sc);
        let resolved = resolve_layered(ModelFlavor::Qwen4, None, Some(&loaded), no_env).unwrap();
        assert_eq!(resolved.family.gdn_chunk_min_m, 8);
    }

    #[test]
    fn missing_sidecar_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = SmallMSidecar::path(dir.path(), "gfx1201", ModelFlavor::Qwen4);
        assert_eq!(SmallMSidecar::load(&path).unwrap(), None);
    }

    #[test]
    fn sidecar_flavor_mismatch_is_rejected() {
        let policy = SmallMPolicy::seed(ModelFlavor::Qwen4);
        let sc = SmallMSidecar::new(&policy, "gfx1201");
        let mut other = SmallMPolicy::seed(ModelFlavor::Inkling2Mini);
        assert!(sc.apply_to(&mut other).is_err());
    }

    #[test]
    fn precedence_env_over_sidecar_over_toml_over_seed() {
        let mut toml_policy = SmallMPolicy::seed(ModelFlavor::Qwen4);
        toml_policy.family.gdn_chunk_min_m = 5;
        toml_policy.family.kv_arena = KvArenaChoice::F32;

        let mut side = SmallMPolicy::seed(ModelFlavor::Qwen4);
        side.family.gdn_chunk_min_m = 8;
        side.family.kv_arena = KvArenaChoice::Kv4;
        let sc = SmallMSidecar::new(&side, "gfx1201");

        // Seed < toml < sidecar.
        let p = resolve_layered(ModelFlavor::Qwen4, Some(&toml_policy), Some(&sc), no_env).unwrap();
        assert_eq!(p.family.gdn_chunk_min_m, 8);
        assert_eq!(p.family.kv_arena, KvArenaChoice::Kv4);

        // Env wins over the sidecar.
        let env = |k: &str| (k == "GRIM_KV_ARENA").then(|| "k8v4".to_string());
        let p = resolve_layered(ModelFlavor::Qwen4, Some(&toml_policy), Some(&sc), env).unwrap();
        assert_eq!(p.family.kv_arena, KvArenaChoice::K8V4);
    }

    #[test]
    fn thread_local_handle_is_per_thread_and_restores() {
        let a = std::sync::Arc::new(SmallMPolicyCell::new(SmallMPolicy::seed(
            ModelFlavor::Qwen4,
        )));
        let b = std::sync::Arc::new(SmallMPolicyCell::new(SmallMPolicy::seed(
            ModelFlavor::Inkling2Mini,
        )));

        assert!(current_small_m_policy().is_none());
        assert_eq!(
            current_small_m_policy_or(SmallMPolicy::seed(ModelFlavor::Qwen35Dense)).flavor,
            ModelFlavor::Qwen35Dense
        );

        let ha = a.clone();
        let t = std::thread::spawn(move || {
            with_small_m_policy(&ha, || current_small_m_policy().unwrap().read().flavor)
        });

        let hb = b.clone();
        let u = std::thread::spawn(move || {
            with_small_m_policy(&hb, || {
                let inner = std::sync::Arc::new(SmallMPolicyCell::new(SmallMPolicy::seed(
                    ModelFlavor::Qwen38FlashNext,
                )));
                let nested =
                    with_small_m_policy(&inner, || current_small_m_policy().unwrap().read().flavor);
                assert_eq!(nested, ModelFlavor::Qwen38FlashNext);
                // The outer handle is restored after the nested scope.
                current_small_m_policy().unwrap().read().flavor
            })
        });

        assert_eq!(t.join().unwrap(), ModelFlavor::Qwen4);
        assert_eq!(u.join().unwrap(), ModelFlavor::Inkling2Mini);
        // The main thread never saw a handle.
        assert!(current_small_m_policy().is_none());
    }
}

/// Independent paired verdict for the C2 A/B: per-pair relative deltas,
/// an exact two-sided sign test and a bootstrap 95% CI on the median delta.
///
/// Accept only when parity is green, the sign test rejects the no-effect
/// hypothesis at 0.05 in the improving direction, AND the CI's lower bound is
/// above zero. This deliberately does not reuse [`judge_seed_change`]'s 3%
/// median rule - it is the independent cross-check of it (arms are chosen far
/// from the 3% threshold, since near it the two legitimately disagree).
pub fn paired_seed_verdict(
    baseline_ms: &[f64],
    candidate_ms: &[f64],
    parity_green: bool,
) -> SeedVerdict {
    if !parity_green || baseline_ms.is_empty() || baseline_ms.len() != candidate_ms.len() {
        return SeedVerdict::Rollback;
    }
    // Positive delta = candidate faster.
    let deltas: Vec<f64> = baseline_ms
        .iter()
        .zip(candidate_ms)
        .filter_map(|(b, c)| (b.is_finite() && c.is_finite() && *b > 0.0).then(|| (b - c) / b))
        .collect();
    if deltas.len() < 6 {
        return SeedVerdict::Rollback; // a two-sided sign test needs >= 6 pairs
    }
    let wins = deltas.iter().filter(|d| **d > 0.0).count();
    let losses = deltas.iter().filter(|d| **d < 0.0).count();
    let n = wins + losses;
    if n == 0 || wins <= losses {
        return SeedVerdict::Rollback;
    }
    // Exact two-sided binomial tail at p = 0.5.
    let tail: f64 = (wins..=n)
        .map(|i| {
            let mut c = 1.0f64;
            for j in 0..(i.min(n - i)) {
                c = c * (n - j) as f64 / (j + 1) as f64;
            }
            c / (2f64).powi(n as i32)
        })
        .sum::<f64>();
    if (2.0 * tail).min(1.0) >= 0.05 {
        return SeedVerdict::Rollback;
    }
    // Deterministic bootstrap of the median delta (xorshift, fixed seed).
    let mut state = 0x9E3779B97F4A7C15u64;
    let median = |xs: &mut Vec<f64>| {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        xs[xs.len() / 2]
    };
    let mut meds = Vec::with_capacity(2000);
    for _ in 0..2000 {
        let mut sample = Vec::with_capacity(n);
        for _ in 0..n {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            sample.push(deltas[(state % n as u64) as usize]);
        }
        meds.push(median(&mut sample));
    }
    meds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = meds[(0.025 * meds.len() as f64) as usize];
    if lo > 0.0 {
        SeedVerdict::Accept
    } else {
        SeedVerdict::Rollback
    }
}

#[cfg(test)]
mod policy_guard_tests {
    use super::{
        current_format_params, current_small_m_policy, enter_small_m_policy, ModelFlavor,
        SmallMPolicy, SmallMPolicyCell,
    };

    /// C2: the independent verdict must separate known-better from
    /// known-worse arms, refuse no-effect / mixed / parity-red / short input,
    /// and never depend on judge_seed_change's 3% rule.
    #[test]
    fn paired_verdict_is_an_independent_cross_check() {
        use super::{paired_seed_verdict, SeedVerdict};
        let base = [10.0f64; 12];
        let better = [8.0f64; 12]; // 20% faster, every pair
        let worse = [12.0f64; 12];
        let same = [10.0f64; 12];
        let mixed = [8.0, 12.0, 8.0, 12.0, 8.0, 12.0, 8.0, 12.0, 8.0, 12.0, 8.0, 12.0];
        assert_eq!(paired_seed_verdict(&base, &better, true), SeedVerdict::Accept);
        assert_eq!(paired_seed_verdict(&base, &worse, true), SeedVerdict::Rollback);
        assert_eq!(paired_seed_verdict(&base, &same, true), SeedVerdict::Rollback);
        assert_eq!(paired_seed_verdict(&base, &mixed, true), SeedVerdict::Rollback);
        assert_eq!(paired_seed_verdict(&base, &better, false), SeedVerdict::Rollback);
        assert_eq!(paired_seed_verdict(&base[..5], &better[..5], true), SeedVerdict::Rollback);
        assert_eq!(paired_seed_verdict(&base, &better[..10], true), SeedVerdict::Rollback);
        assert_eq!(paired_seed_verdict(&[], &[], true), SeedVerdict::Rollback);
        // A 2% consistent gain is accepted by the independent test (it is not
        // the 3% rule) - which is why the A/B harness picks arms far from 3%.
        let slight = [9.8f64; 12];
        assert_eq!(paired_seed_verdict(&base, &slight, true), SeedVerdict::Accept);
    }

    /// The guard is what the CLI decode loop relies on: dispatch reads the
    /// thread-local stack, and dropping the guard restores the previous scope.
    #[test]
    fn enter_small_m_policy_scopes_the_thread_stack() {
        assert!(current_small_m_policy().is_none());
        let mut p = SmallMPolicy::seed(ModelFlavor::Inkling2Mini);
        p.format.dot4 = false;
        let handle = std::sync::Arc::new(SmallMPolicyCell::new(p));
        {
            let _g = enter_small_m_policy(&handle);
            assert!(!current_format_params().unwrap().dot4);
        }
        assert!(current_small_m_policy().is_none());
    }
}
