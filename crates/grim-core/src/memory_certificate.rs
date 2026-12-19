//! Output-exact memory-sovereign certificates and semantic-demand bounds.
//! Implements formal certificate tuples $\mathcal{C} = (I, B, A, E, L)$ based on Stepanek (arXiv:2608.23805),.

use crate::architecture::ModelArchitecture;
use crate::error::{Error, Result};
use crate::hyperparams::ArchHyperparameters;

/// Authority tier specifying the enforcement grade of a memory boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AuthorityGrade {
    /// Hard-enforced OS/cgroup limit (e.g. cgroup v2 memory.max, OOM killer active).
    HardEnforced,
    /// Physical whole-board capacity ceiling (e.g. total physical VRAM).
    PhysicalCapacity,
    /// High-water mark from continuous runtime telemetry / profiler.
    InstrumentedHighWaterMark,
    /// Sampled audit observation.
    SampledAudit,
}

/// Boundary vector defining hardware and software capacity limits by tier.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BoundaryVector {
    /// Available host memory allowance in bytes (cgroup v2 process limit or host hard limit).
    pub host_allowance_bytes: u64,
    /// Total physical GPU board capacity in bytes per device.
    pub device_capacity_bytes: u64,
    /// Operator reserve policy margin in bytes (must remain unallocated).
    pub operator_reserve_bytes: u64,
    /// Authority grade for host boundary.
    pub host_authority: AuthorityGrade,
    /// Authority grade for device boundary.
    pub device_authority: AuthorityGrade,
}

impl BoundaryVector {
    /// Standard boundary vector for single or multi-GPU environments.
    pub fn standard(
        host_allowance_bytes: u64,
        device_capacity_bytes: u64,
        reserve_bytes: u64,
    ) -> Self {
        Self {
            host_allowance_bytes,
            device_capacity_bytes,
            operator_reserve_bytes: reserve_bytes,
            host_authority: AuthorityGrade::HardEnforced,
            device_authority: AuthorityGrade::PhysicalCapacity,
        }
    }

    /// Resolves live host memory allowance: honors an explicit `override_gb`
    /// (e.g. `GRIM_HOST_ALLOWANCE_GB`), otherwise probes cgroup v2 and
    /// `/proc/meminfo` via [`probe_host_ram_budget`].
    pub fn live_host_allowance(override_gb: Option<u64>) -> (u64, AuthorityGrade) {
        if let Some(gb) = override_gb {
            return (
                gb.saturating_mul(1024 * 1024 * 1024),
                AuthorityGrade::HardEnforced,
            );
        }
        let budget = probe_host_ram_budget();
        (budget.available_bytes, budget.authority)
    }
}

/// Live host RAM budget probed from cgroup v2 (when enforced) or `/proc/meminfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HostRamBudget {
    pub available_bytes: u64,
    pub cgroup_limited: bool,
    pub authority: AuthorityGrade,
}

/// Parses cgroup v2 `memory.max`, `memory.current`, and reclaimable `file` cache
/// bytes into remaining hard host-RAM room: `max - (current - file)`.
/// Returns `None` when `max_str` is `"max"` (unlimited) or unparseable.
pub fn parse_cgroup_v2_room(
    max_str: &str,
    current_str: &str,
    file_cache_bytes: u64,
) -> Option<u64> {
    let max_trim = max_str.trim();
    if max_trim == "max" {
        return None;
    }
    let lim: u64 = max_trim.parse().ok()?;
    let used: u64 = current_str.trim().parse().ok()?;
    let hard = used.saturating_sub(file_cache_bytes);
    Some(lim.saturating_sub(hard))
}

fn read_cgroup_v2_file_cache(dir: &std::path::Path) -> u64 {
    let Ok(stat) = std::fs::read_to_string(dir.join("memory.stat")) else {
        return 0;
    };
    for line in stat.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some("file") {
            if let Some(v) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
                return v;
            }
        }
    }
    0
}

fn probe_cgroup_v2_min_room() -> Option<u64> {
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = cgroup
        .lines()
        .find_map(|l| l.strip_prefix("0::"))
        .map(str::trim)?;
    let root = std::path::Path::new("/sys/fs/cgroup");
    let mut cur = if rel == "/" || rel.is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel.trim_start_matches('/'))
    };
    let mut min_room: Option<u64> = None;
    loop {
        if let (Ok(max_s), Ok(cur_s)) = (
            std::fs::read_to_string(cur.join("memory.max")),
            std::fs::read_to_string(cur.join("memory.current")),
        ) {
            let file_bytes = read_cgroup_v2_file_cache(&cur);
            if let Some(room) = parse_cgroup_v2_room(&max_s, &cur_s, file_bytes) {
                min_room = Some(min_room.map_or(room, |m| m.min(room)));
            }
        }
        if cur == root {
            break;
        }
        match cur.parent() {
            Some(p) => cur = p.to_path_buf(),
            None => break,
        }
    }
    min_room
}

fn probe_meminfo_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Probes live available host RAM: takes the minimum of cgroup v2 hard room
/// (when limited) and `/proc/meminfo` `MemAvailable`, falling back to 8 GiB
/// on non-Linux hosts.
pub fn probe_host_ram_budget() -> HostRamBudget {
    let meminfo = probe_meminfo_available_bytes();
    let cgroup = probe_cgroup_v2_min_room();
    match (cgroup, meminfo) {
        (Some(cg), Some(mi)) => HostRamBudget {
            available_bytes: cg.min(mi),
            cgroup_limited: true,
            authority: AuthorityGrade::HardEnforced,
        },
        (Some(cg), None) => HostRamBudget {
            available_bytes: cg,
            cgroup_limited: true,
            authority: AuthorityGrade::HardEnforced,
        },
        (None, Some(mi)) => HostRamBudget {
            available_bytes: mi,
            cgroup_limited: false,
            authority: AuthorityGrade::PhysicalCapacity,
        },
        (None, None) => HostRamBudget {
            available_bytes: 8 * 1024 * 1024 * 1024,
            cgroup_limited: false,
            authority: AuthorityGrade::SampledAudit,
        },
    }
}

/// Fails closed before an oversized host allocation can trigger an OOM kill.
pub fn check_host_alloc_budget(
    requested_bytes: u64,
    safety_margin_bytes: u64,
    label: &str,
) -> Result<()> {
    let budget = probe_host_ram_budget();
    let usable = budget.available_bytes.saturating_sub(safety_margin_bytes);
    if requested_bytes > usable {
        return Err(Error::Config(format!(
            "host memory budget exceeded for '{label}': requested {:.2} GiB > usable {:.2} GiB \
             (available {:.2} GiB, margin {:.2} GiB, cgroup_limited={})",
            requested_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            usable as f64 / (1024.0 * 1024.0 * 1024.0),
            budget.available_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            safety_margin_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            budget.cgroup_limited,
        )));
    }
    Ok(())
}

/// Inventory and provenance record for model weights, demand, and traffic.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelInventory {
    /// Architecture descriptor.
    pub architecture: ModelArchitecture,
    /// Total static parameter bytes in tensor storage representation.
    pub static_parameter_bytes: u64,
    /// Semantic-demand lower bound $U_{\text{sum}}$ for worst-case prefill sequence.
    pub semantic_demand_bytes: u64,
    /// Total KV cache reservation bytes at target context window and batch size.
    pub kv_cache_reservation_bytes: u64,
    /// Peak working activation buffer bytes.
    pub peak_activation_bytes: u64,
    /// Number of active expert objects demanded during worst-case sequence.
    pub demanded_expert_count: usize,
    /// Total available expert objects in the model.
    pub total_expert_count: usize,
}

/// Exactness contract and output horizon for verification.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExactnessContract {
    /// Evaluation horizon length in tokens.
    pub evaluation_horizon_tokens: usize,
    /// Whether full logit row bitwise equivalence is certified.
    pub certify_bitwise_logits: bool,
    /// Whether routed MoE expert index paths are certified exact.
    pub certify_exact_routes: bool,
    /// Bitwise equivalence hash / oracle identifier.
    pub oracle_identifier: String,
}

/// Per-expert byte size of a model's routed MoE experts, one entry per layer.
///
/// The same expert index can cost different bytes in different layers (mixed
/// quant formats, MXFP8 vs NVFP4, different intermediate sizes), so tier
/// planning is size-aware per layer instead of assuming one uniform slot.
/// Equal sizes are grouped into classes, which is what a class-buffered cache
/// (one row buffer per size) needs.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct ExpertByteModel {
    /// Bytes of one expert in each layer (`per_layer[l]`).
    per_layer: Vec<u64>,
}

impl ExpertByteModel {
    /// Byte model from the size of one expert in each layer.
    pub fn new(per_layer: Vec<u64>) -> Self {
        Self { per_layer }
    }

    /// The same expert size in every layer.
    pub fn uniform(layers: usize, bytes_per_expert: u64) -> Self {
        Self {
            per_layer: vec![bytes_per_expert; layers],
        }
    }

    /// From per-layer packed byte totals split evenly over `experts`
    /// (rounding up, so a bank is never undercounted; `experts == 0` keeps the
    /// totals). This is the shared formula both the mmap'd expert banks and a
    /// model's own packed weight layout feed.
    pub fn from_packed_totals(
        totals: impl IntoIterator<Item = u64>,
        experts: usize,
    ) -> Self {
        let n = experts.max(1) as u64;
        Self {
            per_layer: totals
                .into_iter()
                .map(|t| if experts == 0 { t } else { t.div_ceil(n) })
                .collect(),
        }
    }

    /// Number of layers covered.
    pub fn layers(&self) -> usize {
        self.per_layer.len()
    }

    /// Bytes of one expert in `layer` (0 out of range).
    pub fn expert_bytes(&self, layer: usize) -> u64 {
        self.per_layer.get(layer).copied().unwrap_or(0)
    }

    /// Bytes of `experts` experts in `layer`.
    pub fn layer_bytes(&self, layer: usize, experts: usize) -> u64 {
        self.expert_bytes(layer).saturating_mul(experts as u64)
    }

    /// Set one layer's per-expert size, growing with zero layers when needed.
    pub fn set_expert_bytes(&mut self, layer: usize, bytes: u64) {
        if self.per_layer.len() <= layer {
            self.per_layer.resize(layer + 1, 0);
        }
        self.per_layer[layer] = bytes;
    }

    /// Smallest per-expert size across layers (0 for an empty model).
    pub fn min_expert_bytes(&self) -> u64 {
        self.per_layer.iter().copied().min().unwrap_or(0)
    }

    /// Largest per-expert size across layers.
    pub fn max_expert_bytes(&self) -> u64 {
        self.per_layer.iter().copied().max().unwrap_or(0)
    }

    /// Distinct expert sizes in ascending order, each with the layers sharing it.
    pub fn size_classes(&self) -> Vec<(u64, Vec<usize>)> {
        let mut sizes: Vec<u64> = self.per_layer.clone();
        sizes.sort_unstable();
        sizes.dedup();
        sizes
            .into_iter()
            .map(|size| {
                let layers = self
                    .per_layer
                    .iter()
                    .enumerate()
                    .filter_map(|(l, &b)| (b == size).then_some(l))
                    .collect();
                (size, layers)
            })
            .collect()
    }

    /// Bytes the card must hold so one token's top-k fits in every layer.
    /// Charges at least one byte per expert slot, matching the tier planner's
    /// cost model for a zero-size layer, so both min-card numbers agree.
    pub fn min_card_bytes(&self, top_k: usize) -> u64 {
        self.per_layer
            .iter()
            .map(|&b| b.max(1).saturating_mul(top_k as u64))
            .sum()
    }
}

/// One VRAM consumer in a model's ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum VramComponent {
    /// Dense model weights.
    Weights,
    /// Routed MoE expert banks.
    ExpertBank,
    /// Attention K/V cache.
    AttentionKv,
    /// Sparse-attention indexer.
    Indexer,
    /// Attention score buffers.
    Scores,
    /// Gated-delta / recurrent state.
    GdnState,
    /// Speculative MTP head.
    Mtp,
    /// Prompt stream buffers.
    PromptStream,
    /// Scratch / captured-graph workspace.
    Workspace,
}

impl VramComponent {
    /// Stable short name for logs and artifacts.
    pub fn as_str(&self) -> &'static str {
        match self {
            VramComponent::Weights => "weights",
            VramComponent::ExpertBank => "expert-bank",
            VramComponent::AttentionKv => "attn-kv",
            VramComponent::Indexer => "indexer",
            VramComponent::Scores => "scores",
            VramComponent::GdnState => "gdn-state",
            VramComponent::Mtp => "mtp",
            VramComponent::PromptStream => "prompt-stream",
            VramComponent::Workspace => "workspace",
        }
    }
}

/// One named entry of a [`VramBudget`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VramBudgetEntry {
    pub component: VramComponent,
    pub label: String,
    pub bytes: u64,
}

/// Per-model VRAM preflight budget: named component numbers, a floor that
/// must stay free, and the exact environment variable a fit decision would
/// tune.
///
/// This is a load-time *preflight* accounting type for model loaders, not the
/// runtime per-card allocator ledger of the backend crates: it answers "does
/// this model's planned footprint fit, and with how much headroom", and it
/// never allocates.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VramBudget {
    model_id: String,
    env_var: Option<String>,
    entries: Vec<VramBudgetEntry>,
    floor_bytes: u64,
}

impl VramBudget {
    /// Empty budget for `model_id`; `env_var` is the knob a fit decision would
    /// shrink (named verbatim in logs and refusals).
    pub fn new(model_id: impl Into<String>, env_var: Option<&str>) -> Self {
        Self {
            model_id: model_id.into(),
            env_var: env_var.map(str::to_string),
            entries: Vec::new(),
            floor_bytes: 0,
        }
    }

    /// Record one component.
    pub fn add(&mut self, component: VramComponent, label: impl Into<String>, bytes: u64) -> &mut Self {
        self.entries.push(VramBudgetEntry {
            component,
            label: label.into(),
            bytes,
        });
        self
    }

    /// Bytes that must remain free after this model is placed.
    pub fn set_floor_bytes(&mut self, bytes: u64) {
        self.floor_bytes = bytes;
    }

    pub fn floor_bytes(&self) -> u64 {
        self.floor_bytes
    }

    pub fn entries(&self) -> &[VramBudgetEntry] {
        &self.entries
    }

    /// Sum of every component.
    pub fn total_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// Largest multiple of `align` not above the total (deterministic shrink;
    /// `align == 0` keeps the total).
    pub fn shrunk_to(&self, align: u64) -> u64 {
        shrink_to_multiple(self.total_bytes(), align)
    }

    fn largest(&self) -> (&str, u64) {
        self.entries
            .iter()
            .max_by_key(|e| e.bytes)
            .map(|e| (e.label.as_str(), e.bytes))
            .unwrap_or(("(none)", 0))
    }

    fn env_hint(&self) -> String {
        match &self.env_var {
            Some(v) => format!(" (tune {v})"),
            None => String::new(),
        }
    }

    /// Decide the reservation for this model on a card with `available_bytes`
    /// free: the 1 KiB-aligned demand when it fits and leaves the floor free,
    /// otherwise a refusal naming both totals, the largest component and the
    /// exact env var.
    ///
    /// The returned value is an *accounting* size (the demand shrunk down to a
    /// 1 KiB multiple), not an allocation size: callers allocate
    /// [`Self::total_bytes`] and use the result for budgets and logs.
    pub fn fit(&self, available_bytes: u64) -> Result<u64> {
        let need = self.total_bytes();
        if need > available_bytes {
            let (label, bytes) = self.largest();
            return Err(Error::Config(format!(
                "{}: needs {} bytes of VRAM but only {} bytes are available{}; largest component '{}' is {} bytes",
                self.model_id,
                need,
                available_bytes,
                self.env_hint(),
                label,
                bytes
            )));
        }
        let left = available_bytes - need;
        if left < self.floor_bytes {
            return Err(Error::Config(format!(
                "{}: {} bytes needed would leave {} bytes free, below the {} byte floor{}",
                self.model_id,
                need,
                left,
                self.floor_bytes,
                self.env_hint()
            )));
        }
        Ok(self.shrunk_to(1024))
    }

    /// Human-readable ledger: every component number, the total, the floor and
    /// the exact env var.
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "{} VRAM ledger: {} bytes total ({} bytes after 1 KiB shrink)",
            self.model_id,
            self.total_bytes(),
            self.shrunk_to(1024)
        )];
        for e in &self.entries {
            lines.push(format!(
                "  {:<14} {:>12} bytes  {}",
                e.component.as_str(),
                e.bytes,
                e.label
            ));
        }
        lines.push(format!("  floor {} bytes{}", self.floor_bytes, self.env_hint()));
        lines
    }
}

/// Largest multiple of `align` not above `bytes` (`align == 0` returns `bytes`).
pub fn shrink_to_multiple(bytes: u64, align: u64) -> u64 {
    if align == 0 { bytes } else { bytes / align * align }
}

/// One process holding VRAM on a card.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VramHolder {
    pub pid: u32,
    pub name: String,
    pub used_bytes: u64,
}

/// One GPU client's VRAM as exposed by a `/proc/<pid>/fdinfo/<fd>` body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdinfoVram {
    /// PCI device the client is bound to (`drm-pdev`), e.g. `0000:03:00.0`.
    pub pdev: Option<String>,
    /// Per-process DRM client id (`drm-client-id`); every fd of one client
    /// repeats the same id and the same memory, so they must not be summed.
    pub client_id: Option<u64>,
    /// Held VRAM bytes (`drm-memory-vram`, else `drm-total-vram*`).
    pub used_bytes: u64,
}

/// Parse one `/proc/<pid>/fdinfo/<fd>` body: preferred `drm-memory-vram`
/// bytes (actual held memory) with `drm-total-vram*` region totals as the
/// fallback, plus the PCI device and DRM client id when present.
pub fn parse_fdinfo_vram(text: &str) -> Option<FdinfoVram> {
    fn bytes(rest: &str) -> Option<u64> {
        let mut parts = rest.trim().split_whitespace();
        let num: u64 = parts.next()?.parse().ok()?;
        let unit = parts.next().unwrap_or("KiB");
        Some(match unit {
            "KiB" => num.saturating_mul(1024),
            "MiB" => num.saturating_mul(1024 * 1024),
            "GiB" => num.saturating_mul(1024 * 1024 * 1024),
            "B" => num,
            _ => return None,
        })
    }
    let mut memory = 0u64;
    let mut has_memory = false;
    let mut region = 0u64;
    let mut has_region = false;
    let mut pdev = None;
    let mut client_id = None;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "drm-memory-vram" => {
                if let Some(b) = bytes(rest) {
                    memory = memory.saturating_add(b);
                    has_memory = true;
                }
            }
            k if k.starts_with("drm-total-vram") => {
                if let Some(b) = bytes(rest) {
                    region = region.saturating_add(b);
                    has_region = true;
                }
            }
            "drm-pdev" => {
                let v = rest.trim();
                if !v.is_empty() {
                    pdev = Some(v.to_string());
                }
            }
            "drm-client-id" => client_id = rest.trim().parse::<u64>().ok(),
            _ => {}
        }
    }
    let used_bytes = if has_memory {
        memory
    } else if has_region {
        region
    } else {
        return None;
    };
    Some(FdinfoVram {
        pdev,
        client_id,
        used_bytes,
    })
}

/// `true` when a client on `holder` belongs to the card at `want`
/// (`None` = any card). A client without a pdev is never attributed to a
/// specific card.
fn pdev_matches(holder: Option<&str>, want: Option<&str>) -> bool {
    match (holder, want) {
        (_, None) => true,
        (Some(h), Some(w)) => {
            let h = h.trim().to_ascii_lowercase();
            let w = w.trim().to_ascii_lowercase();
            h == w || h.ends_with(&w) || w.ends_with(&h)
        }
        (None, Some(_)) => false,
    }
}

/// Aggregate one process's fdinfo bodies into VRAM bytes for the card at
/// `pdev` (`None` = every card): fds of the same DRM client are counted once
/// (their max), distinct clients add up, and bodies without a client id are
/// counted once at their max.
fn aggregate_fdinfo_vram<'a>(bodies: impl IntoIterator<Item = &'a str>, pdev: Option<&str>) -> u64 {
    let mut by_client: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
    let mut anonymous = 0u64;
    for text in bodies {
        let Some(info) = parse_fdinfo_vram(text) else {
            continue;
        };
        if !pdev_matches(info.pdev.as_deref(), pdev) {
            continue;
        }
        match info.client_id {
            Some(cid) => {
                let slot = by_client.entry(cid).or_insert(0);
                *slot = (*slot).max(info.used_bytes);
            }
            None => anonymous = anonymous.max(info.used_bytes),
        }
    }
    by_client.values().sum::<u64>() + anonymous
}

/// Best-effort probe of the other processes holding VRAM, from
/// `/proc/<pid>/fdinfo` (amdgpu exposes per-client VRAM there). Only clients
/// bound to `pdev` (when given) are counted, and fds of one DRM client are
/// deduplicated by client id. Sorted by held bytes, descending. Never fails: an
/// unreadable /proc yields an empty list.
pub fn probe_vram_holders_for(pdev: Option<&str>) -> Vec<VramHolder> {
    let mut out = Vec::new();
    let own = std::process::id();
    let Ok(proc_dir) = std::fs::read_dir("/proc") else {
        return out;
    };
    for entry in proc_dir.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == own {
            continue;
        }
        let Ok(fds) = std::fs::read_dir(entry.path().join("fdinfo")) else {
            continue;
        };
        let bodies: Vec<String> = fds
            .flatten()
            .filter_map(|fd| std::fs::read_to_string(fd.path()).ok())
            .collect();
        let used = aggregate_fdinfo_vram(bodies.iter().map(String::as_str), pdev);
        if used > 0 {
            let name = std::fs::read_to_string(entry.path().join("comm"))
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            out.push(VramHolder {
                pid,
                name,
                used_bytes: used,
            });
        }
    }
    out.sort_by(|a, b| b.used_bytes.cmp(&a.used_bytes).then_with(|| a.pid.cmp(&b.pid)));
    out
}

/// [`probe_vram_holders_for`] over every card on the host.
pub fn probe_vram_holders() -> Vec<VramHolder> {
    probe_vram_holders_for(None)
}

/// Refuse to load `what` when the card cannot give `need_bytes` with
/// `free_bytes` free, naming every process that holds VRAM.
pub fn vram_preflight(
    need_bytes: u64,
    free_bytes: u64,
    total_bytes: u64,
    holders: &[VramHolder],
    what: &str,
) -> Result<()> {
    if free_bytes >= need_bytes {
        return Ok(());
    }
    let mib = |b: u64| b / (1024 * 1024);
    let mut msg = format!(
        "not enough GPU memory for {what}: {} MiB needed, {} MiB free of {} MiB",
        mib(need_bytes),
        mib(free_bytes),
        mib(total_bytes)
    );
    if holders.is_empty() {
        msg.push_str(
            "\nNo other compute process is listed as holding this card (a display server or a \
             process in another container may hold it). Free memory or use a smaller model or \
             context.",
        );
    } else {
        let held: u64 = holders.iter().map(|h| h.used_bytes).sum();
        msg.push_str(&format!("\nOther processes hold {} MiB of this card:", mib(held)));
        for h in holders {
            msg.push_str(&format!(
                "\n  pid {}  {}  {} MiB",
                h.pid,
                h.name,
                mib(h.used_bytes)
            ));
        }
        msg.push_str(
            "\nStop them (an old server holding the card, a notebook, a browser) and retry, or \
             use a smaller model or context.",
        );
    }
    Err(Error::Config(msg))
}

/// Formal Memory Certificate $\mathcal{C} = (I, B, A, E, L)$ establishing
/// verified placement feasibility and mathematical residency limits.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryCertificate {
    /// $I$: Immutable inventory and semantic demand metrics.
    pub inventory: ModelInventory,
    /// $B$: Boundary vector across memory tiers.
    pub boundaries: BoundaryVector,
    /// $E$: Output exactness contract and verification horizon.
    pub exactness: ExactnessContract,
    /// $L$: Tested lifetime reuse invariants and generation epoch ID.
    pub lifetime_epoch: u64,
    /// Whether the execution plan is certified fully resident on device.
    pub is_full_residency_certified: bool,
    /// Whether the execution plan fits within the combined host-hard + device envelope.
    pub is_storage_backed_feasible: bool,
}

impl MemoryCertificate {
    /// Certify a model configuration against given hardware boundaries.
    /// # Mathematical Contracts 1.
    pub fn certify(
        hparams: &ArchHyperparameters,
        boundaries: BoundaryVector,
        target_seq_len: usize,
        batch_size: usize,
        bytes_per_elem: usize,
        oracle_id: impl Into<String>,
    ) -> Result<Self> {
        let (static_bytes, semantic_demand, kv_bytes, act_bytes, demanded_experts, total_experts) =
            hparams.compute_detailed_memory_bounds(target_seq_len, batch_size, bytes_per_elem);

        let total_required = semantic_demand + kv_bytes + act_bytes;
        let device_usable = boundaries
            .device_capacity_bytes
            .saturating_sub(boundaries.operator_reserve_bytes);
        let combined_usable = (boundaries.host_allowance_bytes + boundaries.device_capacity_bytes)
            .saturating_sub(boundaries.operator_reserve_bytes);

        let is_full_residency = total_required <= device_usable;
        let is_feasible = total_required <= combined_usable;

        if !is_feasible {
            return Err(Error::Config(format!(
                "MemoryCertificate: semantic demand ({} GiB) exceeds combined hardware envelope ({} GiB)",
                total_required as f64 / (1024.0 * 1024.0 * 1024.0),
                combined_usable as f64 / (1024.0 * 1024.0 * 1024.0)
            )));
        }

        Ok(Self {
            inventory: ModelInventory {
                architecture: hparams.architecture,
                static_parameter_bytes: static_bytes,
                semantic_demand_bytes: semantic_demand,
                kv_cache_reservation_bytes: kv_bytes,
                peak_activation_bytes: act_bytes,
                demanded_expert_count: demanded_experts,
                total_expert_count: total_experts,
            },
            boundaries,
            exactness: ExactnessContract {
                evaluation_horizon_tokens: 64,
                certify_bitwise_logits: true,
                certify_exact_routes: hparams.expert_count.is_some(),
                oracle_identifier: oracle_id.into(),
            },
            lifetime_epoch: 1,
            is_full_residency_certified: is_full_residency,
            is_storage_backed_feasible: is_feasible,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_dense_model_residency_certification() {
        let mut hp = ArchHyperparameters::default();
        hp.vocab_size = 32000;
        hp.hidden_size = 4096;
        hp.intermediate_size = 11008;
        hp.num_layers = 32;
        hp.num_heads = 32;
        hp.num_kv_heads = 32;
        hp.head_dim = 128;

        // 24 GiB GPU, 16 GiB host, 1 GiB reserve
        let boundaries = BoundaryVector::standard(
            16 * 1024 * 1024 * 1024,
            24 * 1024 * 1024 * 1024,
            1024 * 1024 * 1024,
        );
        let cert =
            MemoryCertificate::certify(&hp, boundaries, 4096, 1, 2, "oracle-dense-7b").unwrap();

        assert!(cert.is_full_residency_certified);
        assert!(cert.is_storage_backed_feasible);
        assert_eq!(cert.inventory.demanded_expert_count, 0);
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_moe_model_semantic_demand_and_bounds() {
        let mut hp = ArchHyperparameters::default();
        hp.architecture = ModelArchitecture::Qwen3Moe;
        hp.vocab_size = 151936;
        hp.hidden_size = 2048;
        hp.intermediate_size = 5632;
        hp.num_layers = 48;
        hp.num_heads = 16;
        hp.num_kv_heads = 16;
        hp.head_dim = 128;
        hp.expert_count = Some(64);
        hp.expert_used_count = Some(8);
        hp.expert_feed_forward_length = Some(1408);

        // 24 GiB GPU, 64 GiB host
        let boundaries = BoundaryVector::standard(
            64 * 1024 * 1024 * 1024,
            24 * 1024 * 1024 * 1024,
            1024 * 1024 * 1024,
        );
        let cert =
            MemoryCertificate::certify(&hp, boundaries, 32768, 1, 2, "oracle-qwen3-moe").unwrap();

        assert!(cert.is_storage_backed_feasible);
        assert_eq!(cert.inventory.total_expert_count, 64 * 48);
        assert!(cert.inventory.demanded_expert_count <= cert.inventory.total_expert_count);
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_impossible_envelope_fails_closed() {
        let mut hp = ArchHyperparameters::default();
        hp.num_layers = 128;
        hp.hidden_size = 16384;
        hp.intermediate_size = 65536;

        // Tiny 2 GiB device, 2 GiB host
        let boundaries = BoundaryVector::standard(
            2 * 1024 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            1024 * 1024 * 1024,
        );
        let err =
            MemoryCertificate::certify(&hp, boundaries, 8192, 1, 2, "oracle-fail").unwrap_err();
        assert!(
            err.to_string()
                .contains("exceeds combined hardware envelope")
        );
    }

    /// T3.1: the shared per-expert byte model is size-aware per layer (mixed
    /// quant formats), groups equal sizes into classes, and states the
    /// min-card requirement for one token's top-k.
    #[test]
    fn test_expert_byte_model_size_aware_and_min_card() {
        let model = ExpertByteModel::new(vec![1000, 1000, 500, 2000]);
        assert_eq!(model.layers(), 4);
        assert_eq!(model.expert_bytes(0), 1000);
        assert_eq!(model.expert_bytes(2), 500);
        // Out of range is 0, not a panic.
        assert_eq!(model.expert_bytes(9), 0);
        assert_eq!(model.min_expert_bytes(), 500);
        assert_eq!(model.max_expert_bytes(), 2000);
        // Two layers share the 1000-byte class; 500 and 2000 are their own.
        let classes = model.size_classes();
        assert_eq!(classes, vec![(500, vec![2]), (1000, vec![0, 1]), (2000, vec![3])]);
        // One token's top-2 must fit in every layer: 2 * (1000+1000+500+2000).
        assert_eq!(model.min_card_bytes(2), 2 * 4500);
        // A zero-size layer still costs one byte per slot, matching the
        // planner's cost model so the two min-card numbers never disagree.
        assert_eq!(
            ExpertByteModel::new(vec![0, 1000]).min_card_bytes(2),
            2 * (1 + 1000)
        );
        // A uniform model is the simple case.
        let uniform = ExpertByteModel::uniform(3, 700);
        assert_eq!(uniform.expert_bytes(2), 700);
        assert_eq!(uniform.size_classes(), vec![(700, vec![0, 1, 2])]);
        assert_eq!(uniform.min_card_bytes(8), 8 * 3 * 700);
        // Single-layer updates; growing fills the gap with zeros.
        let mut grown = ExpertByteModel::new(vec![100, 200]);
        grown.set_expert_bytes(0, 150);
        assert_eq!(grown.expert_bytes(0), 150);
        grown.set_expert_bytes(4, 42);
        assert_eq!(grown.layers(), 5);
        assert_eq!(grown.expert_bytes(3), 0);
        assert_eq!(grown.expert_bytes(4), 42);
        // Packed totals split evenly, rounding UP so a bank is never undercounted.
        let packed = ExpertByteModel::from_packed_totals([1001u64, 999], 2);
        assert_eq!(packed.expert_bytes(0), 501);
        assert_eq!(packed.expert_bytes(1), 500);
        // No expert count: the total is one expert.
        assert_eq!(
            ExpertByteModel::from_packed_totals([1000u64], 0).expert_bytes(0),
            1000
        );
    }

    /// T3.4: the ledger names every component, shrinks deterministically to
    /// the 1 KiB multiple, and refuses a fit below the floor with both totals.
    #[test]
    fn test_vram_ledger_components_shrink_and_floor() {
        let mut ledger = VramBudget::new("inkling2-mini", Some("GRIM_MOE_GPU0_EXPERTS"));
        ledger
            .add(VramComponent::Weights, "dense weights", 1000)
            .add(VramComponent::AttentionKv, "kv arena", 500)
            .add(VramComponent::Workspace, "capture scratch", 24);
        ledger.set_floor_bytes(256);
        assert_eq!(ledger.total_bytes(), 1524);
        assert_eq!(ledger.shrunk_to(1024), 1024, "largest 1024 multiple not above the total");
        // A fit with room returns the shrunk reservation.
        assert_eq!(ledger.fit(4096).unwrap(), 1024);
        // Not enough free bytes: refused, naming the need and the card total.
        let err = ledger.fit(1400).unwrap_err().to_string();
        assert!(err.contains("1524"), "must name the need: {err}");
        assert!(err.contains("1400"), "must name the available total: {err}");
        assert!(err.contains("GRIM_MOE_GPU0_EXPERTS"), "must name the env var: {err}");
        assert!(err.contains("dense weights"), "must name the largest holder: {err}");
        // Fits, but would break the floor: refused, naming the floor.
        let err = ledger.fit(1600).unwrap_err().to_string();
        assert!(err.contains("256"), "must name the floor: {err}");
        // The summary logs every component number and the exact env var.
        let lines = ledger.summary_lines();
        assert!(lines[0].contains("inkling2-mini"));
        assert!(lines.iter().any(|l| l.contains("dense weights") && l.contains("1000")));
        assert!(lines.iter().any(|l| l.contains("kv arena") && l.contains("500")));
        assert!(lines.iter().any(|l| l.contains("GRIM_MOE_GPU0_EXPERTS")));
    }

    /// T3.4: the preflight refuses with a message naming the VRAM holder and
    /// passes silently when the card has room.
    #[test]
    fn test_vram_preflight_names_the_holder() {
        let gib = 1024u64 * 1024 * 1024;
        let holders = vec![
            VramHolder {
                pid: 4242,
                name: "python".into(),
                used_bytes: 2 * gib,
            },
            VramHolder {
                pid: 99,
                name: "grim".into(),
                used_bytes: gib,
            },
        ];
        assert!(vram_preflight(8 * gib, 8 * gib, 24 * gib, &holders, "the model").is_ok());
        let err = vram_preflight(8 * gib, 3 * gib, 24 * gib, &holders, "the model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("python") && err.contains("4242"), "must name the holder: {err}");
        assert!(err.contains("2048 MiB"), "must name the held bytes: {err}");
        assert!(err.contains("8192 MiB") && err.contains("3072 MiB"), "both totals: {err}");
        // No listed holder: the message says the memory may be elsewhere.
        let err = vram_preflight(8 * gib, gib, 24 * gib, &[], "the model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("No other compute process"), "{err}");
    }

    /// T3.4: fdinfo VRAM parsing keeps pdev/client id, prefers held memory
    /// over region totals, and converts units.
    #[test]
    fn test_parse_fdinfo_vram() {
        let fdinfo = "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\n\
                      drm-client-id:\t7\ndrm-total-vram0:\t8192 KiB\ndrm-memory-vram:\t2048 KiB\n";
        let info = parse_fdinfo_vram(fdinfo).expect("gpu client");
        assert_eq!(info.used_bytes, 2 * 1024 * 1024);
        assert_eq!(info.pdev.as_deref(), Some("0000:03:00.0"));
        assert_eq!(info.client_id, Some(7));
        // Without drm-memory-vram the region totals are the fallback.
        assert_eq!(
            parse_fdinfo_vram("drm-total-vram0:\t1 MiB\n").unwrap().used_bytes,
            1024 * 1024
        );
        // One body may hold several memory lines and they add up.
        let multi = "drm-memory-vram:\t1024 KiB\ndrm-memory-vram:\t512 KiB\n";
        assert_eq!(parse_fdinfo_vram(multi).unwrap().used_bytes, 1536 * 1024);
        // A MiB unit is honoured.
        assert_eq!(
            parse_fdinfo_vram("drm-memory-vram:\t3 MiB\n").unwrap().used_bytes,
            3 * 1024 * 1024
        );
        // Nothing GPU-related: no holder.
        assert_eq!(parse_fdinfo_vram("pos:\t0\nflags:\t0\n"), None);
        assert_eq!(parse_fdinfo_vram("drm-memory-vram:\tgarbage\n"), None);
    }

    /// M3: fds of one DRM client are not double counted, and clients of the
    /// other card are not attributed to this one.
    #[test]
    fn test_fdinfo_aggregation_dedups_clients_and_filters_pdev() {
        let a = "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t1\ndrm-memory-vram:\t4 MiB\n";
        let b = "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t1\ndrm-memory-vram:\t4 MiB\n";
        let c = "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t2\ndrm-memory-vram:\t2 MiB\n";
        let d = "drm-pdev:\t0000:0a:00.0\ndrm-client-id:\t3\ndrm-memory-vram:\t8 MiB\n";
        let bodies = [a, b, c, d];
        assert_eq!(
            aggregate_fdinfo_vram(bodies.iter().copied(), Some("0000:03:00.0")),
            6 * 1024 * 1024,
            "client 1 counted once (4 MiB), client 2 adds 2 MiB, card-1 client dropped"
        );
        assert_eq!(
            aggregate_fdinfo_vram(bodies.iter().copied(), None),
            14 * 1024 * 1024
        );
        // A client with no pdev is never attributed to a specific card.
        let unknown = "drm-client-id:\t9\ndrm-memory-vram:\t1 MiB\n";
        assert_eq!(
            aggregate_fdinfo_vram([unknown].into_iter(), Some("0000:03:00.0")),
            0
        );
    }

    #[test]
    fn test_parse_cgroup_v2_room_and_budget_guard() {
        // max = 16 GiB, current = 6 GiB, reclaimable file cache = 2 GiB -> hard = 4 GiB -> room = 12 GiB
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(
            parse_cgroup_v2_room(&(16 * gib).to_string(), &(6 * gib).to_string(), 2 * gib),
            Some(12 * gib)
        );
        assert_eq!(parse_cgroup_v2_room("max\n", "1024", 0), None);
        let budget = probe_host_ram_budget();
        assert!(budget.available_bytes > 0);
        // Requesting 1 PiB must fail closed cleanly.
        let err = check_host_alloc_budget(1u64 << 50, 0, "oversized_test").unwrap_err();
        assert!(err.to_string().contains("host memory budget exceeded"));
    }
}
