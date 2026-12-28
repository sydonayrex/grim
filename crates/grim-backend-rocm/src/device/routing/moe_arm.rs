//! MoE arm matrix + launch recorder (T1 of PLAN-moe-matrix-prefill-decode).
//!
//! With `GRIM_TRACE_ARM=1`, every MoE dispatch launcher in `moe_dispatch.rs`
//! records one ring entry `(launcher, path, fmt, m, arm)` for the kernel it
//! actually dispatched. The ring is production code (no `#[cfg(test)]`
//! gating): [`check_last`] turns RED when a launcher is pointed at another
//! arm than the one its identity declares.
//!
//! Hot-path cost when the env var is unset: one cached env check
//! ([`enabled`]) and a plain return - no allocation, no lock.
//!
//! T2 added the [`MoeArmMode`] guard, [`select`] and [`graph_key_suffix`];
//! T4 adds the per-key admission gate ([`ArmGateEntry`] + the frozen
//! [`ADMISSION_BOUNDS`] table) that [`select`] evaluates before honoring a
//! matrix arm.

use std::cell::Cell;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Env var gating the arm ring (`1`/`true`/anything but `0` enables it).
pub const TRACE_ARM_ENV: &str = "GRIM_TRACE_ARM";

/// Ring capacity. The ring keeps the newest entries; a long prefill run wraps.
pub const RING_CAPACITY: usize = 256;

/// Which inference path a MoE launch belongs to.
///
/// The ring records whatever path is active at launch time. [`current_path`]
/// is [`MoePath::Unspecified`] until T2 installs the thread-local guard.
///
/// `#[repr(u8)]` with a stable numeric mapping (`0..=3`, unknown -> 0) is what
/// `MoeKernelKey.path` stores and serializes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoePath {
    Unspecified = 0,
    Decode = 1,
    Verify = 2,
    Prefill = 3,
}

impl MoePath {
    /// Stable numeric id (the `#[repr(u8)]` discriminant).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Total inverse of [`MoePath::as_u8`]: unknown ids map to `Unspecified`.
    pub const fn from_u8(v: u8) -> MoePath {
        match v {
            1 => MoePath::Decode,
            2 => MoePath::Verify,
            3 => MoePath::Prefill,
            _ => MoePath::Unspecified,
        }
    }
}

impl Serialize for MoePath {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.as_u8())
    }
}

impl<'de> Deserialize<'de> for MoePath {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(MoePath::from_u8(u8::deserialize(deserializer)?))
    }
}

/// Stable ids for the MoE kernel arms a launcher can dispatch.
///
/// One variant per existing kernel entry (see the `Launcher::expected_arm`
/// table); the matrix tasks (T3/T4) add the planned candidate rows.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Unspecified = 0,
    /// `grim_moe_fused_dispatch` (pair dispatch, atomic scatter).
    FusedDispatch = 1,
    /// `grim_moe_fused_dispatch_cta` (CTA-parallel variant A).
    FusedDispatchCta = 2,
    /// `grim_moe_fused_dispatch_ab` (variant A + local intermediate accumulation).
    FusedDispatchAb = 3,
    /// `grim_moe_fused_dispatch_abc`.
    FusedDispatchAbc = 4,
    /// `grim_moe_fused_dispatch_normal_ca`.
    FusedDispatchNormalCa = 5,
    /// `grim_moe_fused_dispatch_w8a8_int8`.
    W8a8Int8 = 6,
    /// `grim_moe_fused_dispatch_w8a8_int8_dot4`.
    W8a8Int8Dot4 = 7,
    /// `grim_moe_fused_dispatch_w8a8_fp8`.
    W8a8Fp8 = 8,
    /// `grim_moe_fused_dispatch_awq`.
    Awq = 9,
    /// `grim_moe_fused_dispatch_mxfp4`.
    Mxfp4 = 10,
    /// `grim_moe_fused_dispatch_whitecrow`.
    WhitecrowGrouped = 11,
    /// `grim_moe_fused_dispatch_kq_native`.
    KqNative = 12,
    /// `moe_dequant_gemm_prefill_into` (dequant-once prefill arm).
    PrefillDequantGemm = 13,
    /// `grim_moe_fused_grouped`.
    FusedGrouped = 14,
    /// `grim_moe_fused_grouped_gelu`.
    FusedGroupedGelu = 15,
    /// Grouped W8A8-int8 scalar kernel.
    GroupedW8a8Int8 = 16,
    /// Grouped W8A8-int8 `dot4` kernel (SPEED-DOT on RDNA).
    GroupedW8a8Int8Dot4 = 17,
    /// Grouped W8A8-fp8 kernel.
    GroupedW8a8Fp8 = 18,
    /// Grouped AWQ kernel.
    GroupedAwq = 19,
    /// `grim_moe_mega_kernel` (persistent mega dispatch).
    MegaKernel = 20,
    /// The M=1 reference dispatch: the single-row kernel path, run per row.
    ///
    /// This is the bitwise baseline. The verify window (M 2..=4) must produce
    /// bitwise-identical logits to an M=1 launch or the speculative accept
    /// decision changes tokens vs. the non-speculative path, so [`select`]
    /// returns this arm for [`MoePath::Verify`] regardless of the matrix. A
    /// dispatch site maps it to the same code path it runs for a single row.
    BitwiseM1 = 21,
    /// `grim_scythe_enqueue_dynamic_moe` (on-device MoE task enqueue into ScytheRing).
    ScytheDynamicMoe = 22,
    /// Inkling2 MoE expert helper kernels (SwiGLU/softcap, gather, scatter-add):
    /// fixed pipeline stages with no alternative arm; the launcher names the stage.
    Inkling2MoeHelper = 23,
    /// Grouped `dot4` MoE GEMV (`grim_dot4_<fmt>_q81_moe_*`); `fmt` carries the
    /// weight format id.
    Dot4MoeGrouped = 24,
    /// Fused gate+up grouped `dot4` MoE GEMV (`grim_dot4_iq3s_q81_moe_gate_up`).
    Dot4MoeGateUp = 25,
    /// Qwen4 GhostRaven pointer-table grouped MoE GEMV
    /// (`grim_ghost_raven_qwen4_{iq4nl,q3k}_q81_moe_grouped`); `fmt` carries
    /// the `kq_native_fmt_id` (`8 = IQ4_NL`, `9 = Q3_K`).
    GhostRavenQwen4MoeGrouped = 26,
    /// Qwen4 GhostCrow fused gate+up pointer-table grouped MoE GEMV
    /// (`grim_ghost_crow_qwen4_iq4nl_pair_q81_moe_grouped`); `fmt` carries the
    /// `kq_native_fmt_id` (`8 = IQ4_NL`).
    GhostCrowQwen4GateUpPair = 27,
    /// GhostRaven row-shared expert-run MoE GEMV
    /// (`grim_ghost_raven_*_q81_moe_expert_run`, `GRIM_MOE_EXPERT_RUN=1`);
    /// one weight panel per chunk of up to 4 member slots.
    GhostRavenMoeExpertRun = 28,
}

impl Arm {
    /// Stable numeric id (`#[repr(u16)]` discriminant) - the wire form used by
    /// `AutotuneConfig.arm` and the arm gate.
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Total inverse of [`Arm::as_u16`]: unknown ids map to
    /// [`Arm::Unspecified`] (a persisted id from a newer build never fails to
    /// load; it degrades to "no arm recorded").
    pub const fn from_u16(v: u16) -> Arm {
        match v {
            1 => Arm::FusedDispatch,
            2 => Arm::FusedDispatchCta,
            3 => Arm::FusedDispatchAb,
            4 => Arm::FusedDispatchAbc,
            5 => Arm::FusedDispatchNormalCa,
            6 => Arm::W8a8Int8,
            7 => Arm::W8a8Int8Dot4,
            8 => Arm::W8a8Fp8,
            9 => Arm::Awq,
            10 => Arm::Mxfp4,
            11 => Arm::WhitecrowGrouped,
            12 => Arm::KqNative,
            13 => Arm::PrefillDequantGemm,
            14 => Arm::FusedGrouped,
            15 => Arm::FusedGroupedGelu,
            16 => Arm::GroupedW8a8Int8,
            17 => Arm::GroupedW8a8Int8Dot4,
            18 => Arm::GroupedW8a8Fp8,
            19 => Arm::GroupedAwq,
            20 => Arm::MegaKernel,
            21 => Arm::BitwiseM1,
            22 => Arm::ScytheDynamicMoe,
            23 => Arm::Inkling2MoeHelper,
            24 => Arm::Dot4MoeGrouped,
            25 => Arm::Dot4MoeGateUp,
            26 => Arm::GhostRavenQwen4MoeGrouped,
            27 => Arm::GhostCrowQwen4GateUpPair,
            28 => Arm::GhostRavenMoeExpertRun,
            _ => Arm::Unspecified,
        }
    }
}

/// M bands recorded by the T0 inventory (rows = `seq_len` for Qwen4).
///
/// The label is the band's smallest row count: `Decode = 1`, `Verify = 2..=4`
/// (the MTP window), `Prefill = >= 8` (chunked). The inventory recorded no
/// band between 4 and 8; those rows bucket with prefill (see [`m_band`]).
pub const M_BAND_DECODE: u8 = 1;
pub const M_BAND_VERIFY: u8 = 2;
pub const M_BAND_PREFILL: u8 = 8;

/// Band a raw row/pair count the way the T0 inventory did.
///
/// Total: `0..=1 -> 1` (Decode), `2..=4 -> 2` (Verify), everything else ->
/// `8` (Prefill). Rows 5..=7 were not observed by the inventory; they are past
/// the verify window and bucket with prefill rather than aliasing Decode.
pub fn m_band(m: usize) -> u8 {
    match m {
        0..=1 => M_BAND_DECODE,
        2..=4 => M_BAND_VERIFY,
        _ => M_BAND_PREFILL,
    }
}

/// MoE launch sites in `moe_dispatch.rs` (one ring entry per launch).
///
/// Outer allocation wrappers that delegate to a recorded core are not listed:
/// the ring records the actual kernel launch once.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launcher {
    Unspecified = 0,
    /// `moe_fused_dispatch_resident` (routing assignment -> Charon fused).
    FusedDispatchResident = 1,
    /// `moe_fused_grouped_dispatch_resident`.
    FusedGroupedResident = 2,
    /// `moe_fused_grouped_dispatch_gelu_resident`.
    FusedGroupedGeluResident = 3,
    /// `moe_fused_dispatch_resident_routing_into`.
    FusedDispatchResidentRoutingInto = 4,
    /// `moe_fused_dispatch_resident_routing_into_cta`.
    FusedDispatchResidentRoutingIntoCta = 5,
    /// `moe_fused_dispatch_resident_routing_into_ab`.
    FusedDispatchResidentRoutingIntoAb = 6,
    /// `moe_fused_dispatch_resident_routing_into_abc`.
    FusedDispatchResidentRoutingIntoAbc = 7,
    /// `moe_fused_dispatch_resident_routing_into_normal_ca`.
    FusedDispatchResidentRoutingIntoNormalCa = 8,
    /// `moe_fused_dispatch_resident_routing_w8a8_int8_into`.
    FusedDispatchW8a8Int8Into = 9,
    /// `moe_fused_dispatch_resident_routing_w8a8_int8_dot4_into`.
    FusedDispatchW8a8Int8Dot4Into = 10,
    /// `moe_fused_dispatch_resident_routing_w8a8_fp8_into`.
    FusedDispatchW8a8Fp8Into = 11,
    /// `moe_fused_dispatch_resident_routing_awq_into`.
    FusedDispatchAwqInto = 12,
    /// `moe_fused_dispatch_resident_routing_mxfp4_into`.
    FusedDispatchMxfp4Into = 13,
    /// `moe_fused_dispatch_whitecrow_grouped_into`.
    FusedDispatchWhitecrowGroupedInto = 14,
    /// `moe_fused_dispatch_kq_native_into`.
    FusedDispatchKqNativeInto = 15,
    /// `moe_dequant_gemm_prefill_into`.
    PrefillDequantGemmInto = 16,
    /// `moe_fused_grouped_dispatch_w8a8_int8` (scalar or dot4, see the arm).
    GroupedW8a8Int8 = 17,
    /// `moe_fused_grouped_dispatch_w8a8_fp8`.
    GroupedW8a8Fp8 = 18,
    /// `moe_fused_grouped_dispatch_awq`.
    GroupedAwq = 19,
    /// `launch_scythe_enqueue_dynamic_moe` (on-device MoE task enqueue).
    ScytheEnqueueDynamicMoe = 20,
    /// `inkling2_moe_swiglu_softcap` (expert SwiGLU + softcap).
    Inkling2MoeSwigluSoftcap = 21,
    /// `inkling2_moe_swiglu_softcap_q8_1` (fused SwiGLU + Q8_1 quantization).
    Inkling2MoeSwigluSoftcapQ81 = 22,
    /// `inkling2_moe_gather` (token gather into expert rows).
    Inkling2MoeGather = 23,
    /// `inkling2_moe_scatter_add_inplace` (weighted scatter-add of expert outputs).
    Inkling2MoeScatterAdd = 24,
    /// `launch_dot4_moe_grouped_batched` (grouped dot4 MoE GEMV; fmt selects the kernel).
    Dot4MoeGroupedBatched = 25,
    /// `launch_dot4_moe_gate_up_grouped_batched` (fused gate+up grouped dot4 MoE GEMV).
    Dot4MoeGateUpGroupedBatched = 26,
    /// `launch_ghost_raven_qwen4_moe_grouped` (Qwen4 pointer-table grouped MoE GEMV).
    GhostRavenQwen4MoeGrouped = 27,
    /// `launch_ghost_crow_qwen4_gate_up_pair` (Qwen4 fused gate+up pointer-table MoE GEMV).
    GhostCrowQwen4GateUpPair = 28,
    /// `launch_ghost_raven_moe_expert_run` (row-shared expert-run MoE GEMV).
    GhostRavenMoeExpertRun = 29,
}

impl Launcher {
    /// The arm this launch site is declared to dispatch.
    ///
    /// Multi-arm sites ([`Launcher::GroupedW8a8Int8`]) may legitimately record
    /// [`Arm::GroupedW8a8Int8Dot4`] on RDNA; the scalar arm is the declared
    /// default. `check_last` is authoritative for the single-arm sites.
    pub fn expected_arm(self) -> Arm {
        match self {
            Launcher::Unspecified => Arm::Unspecified,
            Launcher::FusedDispatchResident => Arm::FusedDispatch,
            Launcher::FusedGroupedResident => Arm::FusedGrouped,
            Launcher::FusedGroupedGeluResident => Arm::FusedGroupedGelu,
            Launcher::FusedDispatchResidentRoutingInto => Arm::FusedDispatch,
            Launcher::FusedDispatchResidentRoutingIntoCta => Arm::FusedDispatchCta,
            Launcher::FusedDispatchResidentRoutingIntoAb => Arm::FusedDispatchAb,
            Launcher::FusedDispatchResidentRoutingIntoAbc => Arm::FusedDispatchAbc,
            Launcher::FusedDispatchResidentRoutingIntoNormalCa => Arm::FusedDispatchNormalCa,
            Launcher::FusedDispatchW8a8Int8Into => Arm::W8a8Int8,
            Launcher::FusedDispatchW8a8Int8Dot4Into => Arm::W8a8Int8Dot4,
            Launcher::FusedDispatchW8a8Fp8Into => Arm::W8a8Fp8,
            Launcher::FusedDispatchAwqInto => Arm::Awq,
            Launcher::FusedDispatchMxfp4Into => Arm::Mxfp4,
            Launcher::FusedDispatchWhitecrowGroupedInto => Arm::WhitecrowGrouped,
            Launcher::FusedDispatchKqNativeInto => Arm::KqNative,
            Launcher::PrefillDequantGemmInto => Arm::PrefillDequantGemm,
            Launcher::GroupedW8a8Int8 => Arm::GroupedW8a8Int8,
            Launcher::GroupedW8a8Fp8 => Arm::GroupedW8a8Fp8,
            Launcher::GroupedAwq => Arm::GroupedAwq,
            Launcher::ScytheEnqueueDynamicMoe => Arm::ScytheDynamicMoe,
            Launcher::Inkling2MoeSwigluSoftcap
            | Launcher::Inkling2MoeSwigluSoftcapQ81
            | Launcher::Inkling2MoeGather
            | Launcher::Inkling2MoeScatterAdd => Arm::Inkling2MoeHelper,
            Launcher::Dot4MoeGroupedBatched => Arm::Dot4MoeGrouped,
            Launcher::Dot4MoeGateUpGroupedBatched => Arm::Dot4MoeGateUp,
            Launcher::GhostRavenQwen4MoeGrouped => Arm::GhostRavenQwen4MoeGrouped,
            Launcher::GhostCrowQwen4GateUpPair => Arm::GhostCrowQwen4GateUpPair,
            Launcher::GhostRavenMoeExpertRun => Arm::GhostRavenMoeExpertRun,
        }
    }
}

/// Format ids recorded with a launch.
///
/// K-quant expert arms pack the two bank formats into one `u16`:
/// [`kq`]`(gate, down)` where each byte is a `kq_native_fmt_id` value
/// (0=IQ3S, 1=Q4K, 2=IQ3XXS, 3=IQ2S, 4=IQ2XS, 5=IQ2XXS, 6=IQ1M, 7=IQ4XS,
/// 8=IQ4NL, 9=Q3K) or [`KQ_UNKNOWN`] when the launcher does not receive that
/// bank's format.
///
/// `7 = IQ4XS` is the grouped IQ4_XS MoE GEMV
/// (`grim_dot4_iq4xs_q81_moe_grouped`, registered at `fmt == 7` in
/// `launch_dot4_moe_grouped_batched`). Its lane walk covers 256-weight
/// super-blocks, so it is only registered when `K % 256 == 0`; the fused
/// bank refuses `IQ4_XS` at any other K and the generic per-expert arm runs.
pub mod fmt {
    /// The launcher does not specialize on a weight format.
    pub const UNSPECIFIED: u16 = 0xFFFF;
    /// f32 expert weights.
    pub const F32: u16 = 0x0000;
    /// int8 weights x int8 activations, f32 scales.
    pub const W8A8_INT8: u16 = 0x0001;
    /// fp8 (e4m3) weights x fp8 activations.
    pub const W8A8_FP8: u16 = 0x0002;
    /// AWQ u4-group weights.
    pub const AWQ: u16 = 0x0003;
    /// MXFP4 weights.
    pub const MXFP4: u16 = 0x0004;
    /// WhiteCrow u4-group128 weights.
    pub const WHITECROW_U4: u16 = 0x0005;

    /// Marker for a K-quant bank whose format the launcher did not receive.
    pub const KQ_UNKNOWN: u8 = 0xFF;

    /// Pack a K-quant (gate, down) format pair; bit 15 tags the packing.
    pub const fn kq(gate: u8, down: u8) -> u16 {
        0x8000 | ((gate as u16) << 8) | down as u16
    }
}

/// One recorded MoE launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmEntry {
    /// Monotonic launch sequence number (1-based; survives ring wrap).
    pub seq: u64,
    pub launcher: Launcher,
    pub path: MoePath,
    pub fmt: u16,
    /// Row/pair count as seen by the launcher: routed pairs for pair dispatch,
    /// token rows for grouped/batched dispatch.
    pub m: u32,
    pub arm: Arm,
}

impl ArmEntry {
    const EMPTY: ArmEntry = ArmEntry {
        seq: 0,
        launcher: Launcher::Unspecified,
        path: MoePath::Unspecified,
        fmt: fmt::UNSPECIFIED,
        m: 0,
        arm: Arm::Unspecified,
    };
}

/// A launcher recorded an arm other than the requested one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmMismatch {
    pub launcher: Launcher,
    pub expected: Arm,
    pub recorded: Arm,
    pub seq: u64,
}

struct RingState {
    entries: [ArmEntry; RING_CAPACITY],
    /// Next slot to overwrite.
    next: usize,
    /// Total launches recorded (also the last seq).
    total: u64,
}

static RING: Mutex<RingState> = Mutex::new(RingState {
    entries: [ArmEntry::EMPTY; RING_CAPACITY],
    next: 0,
    total: 0,
});

static ENABLED: OnceLock<bool> = OnceLock::new();

thread_local! {
    static CURRENT_PATH: Cell<MoePath> = const { Cell::new(MoePath::Unspecified) };
}

/// Whether the arm ring is enabled.
///
/// The env var is read once per process: set `GRIM_TRACE_ARM` before the first
/// MoE launch. Unset or `0` disables the ring.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| match std::env::var(TRACE_ARM_ENV) {
        Ok(v) => v != "0" && !v.is_empty(),
        Err(_) => false,
    })
}

/// Record one MoE launch. Called by every MoE dispatch launcher.
///
/// When the ring is disabled this is one cached env check and a return.
#[inline]
pub fn record(launcher: Launcher, path: MoePath, fmt: u16, m: usize, arm: Arm) {
    if !enabled() {
        return;
    }
    let m = m.min(u32::MAX as usize) as u32;
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.total += 1;
    let seq = ring.total;
    let next = ring.next;
    ring.entries[next] = ArmEntry {
        seq,
        launcher,
        path,
        fmt,
        m,
        arm,
    };
    ring.next = (next + 1) % RING_CAPACITY;
}

/// Record one MoE launch at `launcher` for `arm` on the current path.
///
/// Single-arm launchers pass their declared arm; a launcher that dispatches
/// one of several arms (the grouped w8a8 site) passes the arm it chose.
#[inline]
pub fn note_arm(launcher: Launcher, arm: Arm, fmt: u16, m: usize) {
    record(launcher, current_path(), fmt, m, arm);
}

/// Snapshot of the ring, oldest entry first.
pub fn entries() -> Vec<ArmEntry> {
    let ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(RING_CAPACITY.min(ring.total as usize));
    let count = ring.total.min(RING_CAPACITY as u64) as usize;
    let start = if ring.total <= RING_CAPACITY as u64 {
        0
    } else {
        ring.next
    };
    for i in 0..count {
        out.push(ring.entries[(start + i) % RING_CAPACITY]);
    }
    out
}

/// Newest recorded entry for `launcher`, if any.
pub fn last(launcher: Launcher) -> Option<ArmEntry> {
    entries().into_iter().rev().find(|e| e.launcher == launcher)
}

/// Check that the newest launch of `launcher` recorded its declared arm.
///
/// RED ([`ArmMismatch`]) when the launcher is pointed at another arm, or when
/// it bypassed the ring entirely (no entry).
pub fn check_last(launcher: Launcher) -> Result<ArmEntry, ArmMismatch> {
    check_last_as(launcher, launcher.expected_arm())
}

/// Check that the newest launch of `launcher` recorded `expected`.
///
/// This is how a caller points a launcher at another arm: if the launcher
/// recorded anything else, the arm ring reports the mismatch.
pub fn check_last_as(launcher: Launcher, expected: Arm) -> Result<ArmEntry, ArmMismatch> {
    let Some(entry) = last(launcher) else {
        return Err(ArmMismatch {
            launcher,
            expected,
            recorded: Arm::Unspecified,
            seq: 0,
        });
    };
    if entry.arm == expected {
        Ok(entry)
    } else {
        Err(ArmMismatch {
            launcher,
            expected,
            recorded: entry.arm,
            seq: entry.seq,
        })
    }
}

/// Active MoE path for the current thread (set by the T2 guard).
pub fn current_path() -> MoePath {
    CURRENT_PATH.with(Cell::get)
}

/// Set the active MoE path for the current thread; returns the previous one.
pub fn set_path(path: MoePath) -> MoePath {
    CURRENT_PATH.with(|c| c.replace(path))
}

/// The inference path a MoE launch belongs to, as a scoped guard.
///
/// This is the T2 mode guard: the speculative wrapper enters [`MoeArmMode::Verify`]
/// around the whole verify pass, the shared MoE dispatch enters
/// [`MoeArmMode::Prefill`] around the dequant-once prefill arm, and plain decode
/// is [`MoeArmMode::Decode`]. [`select`] and the arm ring read the active mode,
/// and graph keys carry [`graph_key_suffix`] so a graph captured in one mode is
/// never replayed in another (replay runs no host code, so the arm decisions
/// baked at capture cannot be re-evaluated).
///
/// The guard is thread-local and nests: the previous path is restored on drop
/// (the `small_m.rs` `POLICY_STACK` pattern, kept on the existing
/// [`set_path`]/[`current_path`] cell so the ring API is unchanged).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeArmMode {
    Decode,
    Verify,
    Prefill,
}

impl MoeArmMode {
    /// The [`MoePath`] this mode records in the arm ring.
    pub const fn path(self) -> MoePath {
        match self {
            MoeArmMode::Decode => MoePath::Decode,
            MoeArmMode::Verify => MoePath::Verify,
            MoeArmMode::Prefill => MoePath::Prefill,
        }
    }

    /// Inverse of [`MoeArmMode::path`]; `None` when no guard is active.
    pub const fn from_path(path: MoePath) -> Option<MoeArmMode> {
        match path {
            MoePath::Unspecified => None,
            MoePath::Decode => Some(MoeArmMode::Decode),
            MoePath::Verify => Some(MoeArmMode::Verify),
            MoePath::Prefill => Some(MoeArmMode::Prefill),
        }
    }

    /// Graph-key suffix for this mode (see [`graph_key_suffix`]).
    pub const fn key_tag(self) -> &'static str {
        match self {
            MoeArmMode::Decode => "_dec",
            MoeArmMode::Verify => "_ver",
            MoeArmMode::Prefill => "_prf",
        }
    }
}

/// Guard restoring the previous [`MoePath`] when dropped.
pub struct MoeArmModeGuard {
    prev: MoePath,
}

impl Drop for MoeArmModeGuard {
    fn drop(&mut self) {
        set_path(self.prev);
    }
}

/// Enter `mode` on this thread until the returned guard drops.
pub fn enter_mode(mode: MoeArmMode) -> MoeArmModeGuard {
    MoeArmModeGuard {
        prev: set_path(mode.path()),
    }
}

/// Run `f` with `mode` active on this thread (nested calls restore on exit,
/// including on panic).
pub fn with_mode<R>(mode: MoeArmMode, f: impl FnOnce() -> R) -> R {
    let _guard = enter_mode(mode);
    f()
}

/// Active mode for this thread, or `None` when no guard is set.
pub fn current_mode() -> Option<MoeArmMode> {
    MoeArmMode::from_path(current_path())
}

/// Suffix for decode-graph cache keys (e.g. `qwen35_nextn_step_{tag:x}_d{ord}`).
///
/// A captured graph bakes its MoE arm decisions (replay runs no host code), so
/// a graph captured under one mode must never be replayed under another: the
/// key must differ per mode. Unset is a decode capture (`_dec`) - the only
/// graphs captured outside a guard are decode graphs.
pub fn graph_key_suffix() -> &'static str {
    current_mode().unwrap_or(MoeArmMode::Decode).key_tag()
}

// -- T4: per-key admission gate --------------------------------------------

/// `kq_native_fmt_id` bank format ids (the namespace documented at
/// `kernels/iq_gemm.rs:4199` and defined by `kq_native_fmt_id` in
/// `grim-models-transformer`'s `qwen4exp_moe_device.rs:496`).
pub mod kq_fmt {
    pub const IQ3_S: u8 = 0;
    pub const Q4_K: u8 = 1;
    pub const IQ3_XXS: u8 = 2;
    pub const IQ2_S: u8 = 3;
    pub const IQ2_XS: u8 = 4;
    pub const IQ2_XXS: u8 = 5;
    pub const IQ1_M: u8 = 6;
}

/// Bit 15 tags a packed K-quant `(gate, down)` pair (see [`fmt::kq`]).
const KQ_PACKED_TAG: u16 = 0x8000;

/// How the two measured error metrics combine for one format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    /// Both metrics must hold (the default).
    And,
    /// Either metric is enough. Only valid with a per-format justification.
    Or,
}

/// Frozen admission bound for one expert bank format.
///
/// Mirrors a row of the plan's "Frozen spec (T4 admission bounds)" table:
/// a measured arm is admitted for this format when its recorded errors pass
/// [`admits`](AdmissionBound::admits).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdmissionBound {
    /// `kq_native_fmt_id` bank format id (see [`kq_fmt`]).
    pub fmt: u8,
    /// Bound on the normalized RMS error.
    pub nrms_bound: f32,
    /// Bound on the maximum absolute error.
    pub abs_floor: f32,
    pub combine: Combine,
    /// Where the numbers come from (plan row's `source` column).
    pub source: &'static str,
}

impl AdmissionBound {
    /// AND bound (the default): both metrics must hold.
    pub const fn and(fmt: u8, nrms_bound: f32, abs_floor: f32, source: &'static str) -> Self {
        Self {
            fmt,
            nrms_bound,
            abs_floor,
            combine: Combine::And,
            source,
        }
    }

    /// OR bound: reachable only with a per-format justification, which
    /// becomes the row's source. Panics at compile time when it is empty.
    pub const fn or(fmt: u8, nrms_bound: f32, abs_floor: f32, justification: &'static str) -> Self {
        assert!(
            !justification.is_empty(),
            "OR admission needs a per-format justification"
        );
        Self {
            fmt,
            nrms_bound,
            abs_floor,
            combine: Combine::Or,
            source: justification,
        }
    }

    /// Whether a measurement passes this bound.
    ///
    /// AND (default): `nrms_err <= nrms_bound AND abs_err <= abs_floor`.
    /// OR (justified formats only): either side is enough.
    pub fn admits(&self, nrms_err: f32, abs_err: f32) -> bool {
        let nrms_ok = nrms_err <= self.nrms_bound;
        let abs_ok = abs_err <= self.abs_floor;
        match self.combine {
            Combine::And => nrms_ok && abs_ok,
            Combine::Or => nrms_ok || abs_ok,
        }
    }
}

/// The frozen admission table (plan "Frozen spec (T4 admission bounds)").
///
/// Seeded at T4 from the only already-recorded tolerance: T5's host-oracle
/// gate `|a-b|/max(|b|,1e-2) <= 1e-3` gives `nrms_bound = 1e-3` and
/// `abs_floor = 1e-2` for every format T5 covers. AND for all seven: no
/// format carries an OR justification. Updated after T5/T6 measurements.
pub const ADMISSION_BOUNDS: [AdmissionBound; 7] = [
    AdmissionBound::and(
        kq_fmt::IQ3_S,
        1e-3,
        1e-2,
        "T5 host-oracle gate |a-b|/max(|b|,1e-2)<=1e-3 (plan T5); production gate/up bank (shared_moe.rs:1222)",
    ),
    AdmissionBound::and(
        kq_fmt::Q4_K,
        1e-3,
        1e-2,
        "T5 host-oracle gate |a-b|/max(|b|,1e-2)<=1e-3 (plan T5); production down bank (shared_moe.rs:1222)",
    ),
    AdmissionBound::and(
        kq_fmt::IQ3_XXS,
        1e-3,
        1e-2,
        "T5 host-oracle gate |a-b|/max(|b|,1e-2)<=1e-3 (plan T5); Qwen4 checkpoint bank fmt",
    ),
    AdmissionBound::and(
        kq_fmt::IQ2_S,
        1e-3,
        1e-2,
        "T5 host-oracle gate |a-b|/max(|b|,1e-2)<=1e-3 (plan T5); T5 coverage set",
    ),
    AdmissionBound::and(
        kq_fmt::IQ2_XS,
        1e-3,
        1e-2,
        "T5 host-oracle gate |a-b|/max(|b|,1e-2)<=1e-3 (plan T5); T5 coverage set",
    ),
    AdmissionBound::and(
        kq_fmt::IQ2_XXS,
        1e-3,
        1e-2,
        "T5 host-oracle gate |a-b|/max(|b|,1e-2)<=1e-3 (plan T5); T5 coverage set",
    ),
    AdmissionBound::and(
        kq_fmt::IQ1_M,
        1e-3,
        1e-2,
        "T5 host-oracle gate |a-b|/max(|b|,1e-2)<=1e-3 (plan T5); T5 coverage set (hand-built blocks)",
    ),
];

/// Frozen bound for one bank format id, if the table covers it.
pub fn format_bound(fmt: u8) -> Option<&'static AdmissionBound> {
    ADMISSION_BOUNDS.iter().find(|b| b.fmt == fmt)
}

/// Admission for one recorded `MoeKernelKey.fmt` value.
///
/// `None` = unsupported: no format recorded, an unknown id, or (for a packed
/// pair) a bank without a frozen bound. A packed K-quant pair
/// [`fmt::kq`]`(gate, down)` is judged on BOTH banks with the same measurement
/// - the conservative composition - and each bank keeps its own combine rule.
///
/// Note: plain ids share one namespace across arm families (the `fmt` module's
/// `F32 = 0` / `W8A8_INT8 = 1` markers equal the IQ3_S / Q4_K bank ids), so a
/// non-K-quant arm must not be gated by this table; gate entries are recorded
/// for K-quant arms only.
pub fn admit_fmt(fmt: Option<u16>, nrms_err: f32, abs_err: f32) -> Option<bool> {
    let fmt = fmt?;
    if fmt & KQ_PACKED_TAG != 0 {
        let gate = ((fmt >> 8) & 0x7F) as u8;
        let down = (fmt & 0xFF) as u8;
        let g = format_bound(gate)?;
        let d = format_bound(down)?;
        Some(g.admits(nrms_err, abs_err) && d.admits(nrms_err, abs_err))
    } else {
        let id = u8::try_from(fmt).ok()?;
        Some(format_bound(id)?.admits(nrms_err, abs_err))
    }
}

/// Lookup identity of an [`ArmGateEntry`]: the arm-matrix axes of
/// [`MoeKernelKey`](crate::autotune::MoeKernelKey).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct ArmGateKey {
    pub gpu_arch: &'static str,
    pub path: Option<MoePath>,
    pub fmt: Option<u16>,
    pub m_band: Option<u8>,
}

/// One recorded arm-admission measurement (T4).
///
/// Lives in the `arm_gate` sibling map of the autotune snapshot (see
/// `Autotuner::arm_gate`). Both measured error values are always recorded:
/// `nrms_err` and `abs_err` are the two inputs of the admission rule, and
/// [`admitted`](Self::admitted) is the recorded decision. A recorded entry can
/// only be demoted, never promoted, by re-evaluation (see
/// [`is_admitted`](Self::is_admitted)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmGateEntry {
    pub gpu_arch: &'static str,
    pub path: Option<MoePath>,
    pub fmt: Option<u16>,
    pub m_band: Option<u8>,
    pub arm: Arm,
    pub nrms_err: f32,
    pub abs_err: f32,
    pub admitted: bool,
}

impl ArmGateEntry {
    /// The map key this entry is stored under.
    pub fn key(&self) -> ArmGateKey {
        ArmGateKey {
            gpu_arch: self.gpu_arch,
            path: self.path,
            fmt: self.fmt,
            m_band: self.m_band,
        }
    }

    /// Re-derive admission from BOTH recorded errors and the frozen bound.
    ///
    /// `false` when the format is unsupported (no frozen bound), when either
    /// bank of a packed K-quant pair is unsupported, or when the combine rule
    /// fails.
    pub fn evaluate(&self) -> bool {
        admit_fmt(self.fmt, self.nrms_err, self.abs_err) == Some(true)
    }

    /// Effective admission: the recorded decision AND the re-derived rule.
    ///
    /// A stale `admitted: true` never admits an over-bound entry (demotion);
    /// a recorded `false` is a veto that re-derivation cannot override.
    pub fn is_admitted(&self) -> bool {
        self.admitted && self.evaluate()
    }

    /// Demote: rewrite `admitted` to the re-derived value and return it.
    pub fn demote(&mut self) -> bool {
        self.admitted = self.evaluate();
        self.admitted
    }
}

/// Wire mirror of [`ArmGateEntry`]: `gpu_arch` is owned while parsing and
/// interned on load (same reason as `MoeKernelKey`'s mirror), and `arm`
/// travels as its stable `u16` id.
#[derive(Deserialize)]
struct ArmGateEntryWire {
    #[serde(default)]
    gpu_arch: String,
    #[serde(default)]
    path: Option<MoePath>,
    #[serde(default)]
    fmt: Option<u16>,
    #[serde(default)]
    m_band: Option<u8>,
    #[serde(default)]
    arm: u16,
    #[serde(default)]
    nrms_err: f32,
    #[serde(default)]
    abs_err: f32,
    #[serde(default)]
    admitted: bool,
}

impl Serialize for ArmGateEntry {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = serializer.serialize_struct("ArmGateEntry", 8)?;
        st.serialize_field("gpu_arch", self.gpu_arch)?;
        st.serialize_field("path", &self.path)?;
        st.serialize_field("fmt", &self.fmt)?;
        st.serialize_field("m_band", &self.m_band)?;
        st.serialize_field("arm", &self.arm.as_u16())?;
        st.serialize_field("nrms_err", &self.nrms_err)?;
        st.serialize_field("abs_err", &self.abs_err)?;
        st.serialize_field("admitted", &self.admitted)?;
        st.end()
    }
}

impl<'de> Deserialize<'de> for ArmGateEntry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = ArmGateEntryWire::deserialize(deserializer)?;
        Ok(Self {
            gpu_arch: crate::autotune::intern_str(&wire.gpu_arch),
            path: wire.path,
            fmt: wire.fmt,
            m_band: wire.m_band,
            arm: Arm::from_u16(wire.arm),
            nrms_err: wire.nrms_err,
            abs_err: wire.abs_err,
            admitted: wire.admitted,
        })
    }
}

/// Mode-aware MoE arm selection (T2) with the per-key admission gate (T4).
///
/// `gate` is the recorded matrix entry for this key (`None` when the snapshot
/// has no entry for it). The policy:
///
/// - [`MoePath::Verify`] ignores the matrix and returns [`Arm::BitwiseM1`]:
///   the verify window must be bitwise-equal to the M=1 row.
/// - With no guard active ([`MoePath::Unspecified`]) the 2..=4 band defaults to
///   the same bitwise arm: the M=2 graph is prewarmed outside any guard before
///   the first verify, and the decisions baked into it at capture must match
///   the ones Verify would make at replay.
/// - Otherwise an admitted gate entry wins (T4: [`ArmGateEntry::is_admitted`]
///   re-checks both recorded errors against the frozen bound, so an
///   over-bound entry is demoted here). With no usable entry, an M=1 row is
///   the named reference arm [`Arm::BitwiseM1`] and every other row returns
///   [`Arm::Unspecified`], leaving the dispatch site's built-in heuristic in
///   charge.
///
/// T3 wires this from `Autotuner::lookup_moe`.
pub fn select(path: MoePath, m: usize, gate: Option<&ArmGateEntry>) -> Arm {
    // 1. Verify is pinned to the M=1 bitwise arm whatever the matrix says.
    if path == MoePath::Verify {
        return Arm::BitwiseM1;
    }
    // 2. Unguarded 2..=4 rows are the prewarmed-M2/verify band: default to the
    //    same arm so a prewarmed capture and a Verify replay agree.
    if path == MoePath::Unspecified && (2..=4).contains(&m) {
        return Arm::BitwiseM1;
    }
    // 3. The admitted matrix tunes everything else; M=1 without an entry is
    //    the named reference arm.
    match gate {
        Some(entry) if entry.is_admitted() => entry.arm,
        _ if m <= 1 => Arm::BitwiseM1,
        _ => Arm::Unspecified,
    }
}

// -- T6 W4: Qwen4 prefill GEMM arm-matrix row ------------------------------

/// Kernel id of the Qwen4 fused MoE dispatch's arm-matrix row.
pub const QWEN4_MOE_KERNEL: &str = "qwen4_moe_prefill";

/// Arm-matrix row identity of the Qwen4 fused MoE dispatch (T6 W4).
///
/// The row is a Prefill row: `path = Prefill`, `m` = the Prefill M band and
/// `fmt` = the packed `(gate, down)` bank pair. `skew_bucket` is 0 - the
/// dispatch has no routing-skew measurement to key on.
pub fn qwen4_moe_row_key(
    gpu_arch: &str,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
    fmt: u16,
) -> crate::autotune::MoeKernelKey {
    crate::autotune::MoeKernelKey {
        kernel: QWEN4_MOE_KERNEL,
        gpu_arch: crate::autotune::intern_str(gpu_arch),
        hidden,
        inter,
        num_experts,
        top_k,
        skew_bucket: 0,
        path: Some(MoePath::Prefill),
        fmt: Some(fmt),
        m: Some(M_BAND_PREFILL),
    }
}

/// The specific arm the installed matrix resolves for `key` on `dev`, if any.
///
/// "Installed" = the row is present in the device's autotune snapshot (a
/// `moe_cache` entry plus its `arm_gate` sibling). `None` means the matrix is
/// uninstalled for this row or resolves to [`Arm::Unspecified`] (Default).
pub fn matrix_arm(dev: &crate::RocmDevice, key: &crate::autotune::MoeKernelKey) -> Option<Arm> {
    let tuner = dev.autotuner.read().unwrap_or_else(|e| e.into_inner());
    let arm = Arm::from_u16(tuner.lookup_moe(key)?.arm);
    (arm != Arm::Unspecified).then_some(arm)
}

/// Register (or update) one arm-matrix row on `dev`.
///
/// The `moe_cache` config row is created once - a row already installed from a
/// snapshot keeps its timing config - while the admission entry is always
/// replaced by the latest measurement. Returns `false` when the tuner rejects
/// the key (architecture mismatch).
pub fn install_matrix_row(
    dev: &crate::RocmDevice,
    key: &crate::autotune::MoeKernelKey,
    arm: Arm,
    nrms_err: f32,
    abs_err: f32,
    admitted: bool,
) -> bool {
    let mut tuner = dev.autotuner.write().unwrap_or_else(|e| e.into_inner());
    if tuner.lookup_moe_raw(key).is_none() {
        let cfg = crate::autotune::AutotuneConfig {
            arm: arm.as_u16(),
            ..Default::default()
        };
        if tuner.record_moe(key.clone(), cfg).is_err() {
            return false;
        }
    }
    tuner.record_arm_gate(ArmGateEntry {
        gpu_arch: key.gpu_arch,
        path: key.path,
        fmt: key.fmt,
        m_band: key.m,
        arm,
        nrms_err,
        abs_err,
        admitted,
    });
    true
}

/// Print the ring to stderr (diagnostic; never on the hot path).
pub fn dump() {
    for e in entries() {
        eprintln!(
            "[arm] seq={} launcher={:?} path={:?} fmt=0x{:04x} m={} arm={:?}",
            e.seq, e.launcher, e.path, e.fmt, e.m, e.arm
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An in-bound matrix entry for `arm` (tests that only care about the
    /// selector's mode policy, not the gate).
    fn matrix(arm: Arm) -> ArmGateEntry {
        ArmGateEntry {
            gpu_arch: "gfx1200",
            path: None,
            fmt: Some(0),
            m_band: None,
            arm,
            nrms_err: 0.0,
            abs_err: 0.0,
            admitted: true,
        }
    }

    // -- T2: mode guard -----------------------------------------------------

    #[test]
    fn guard_is_active_only_inside_its_scope() {
        assert_eq!(current_mode(), None, "no guard outside a pass");
        assert_eq!(current_path(), MoePath::Unspecified);

        with_mode(MoeArmMode::Verify, || {
            assert_eq!(current_mode(), Some(MoeArmMode::Verify));
            assert_eq!(current_path(), MoePath::Verify);
            // Nested guards restore the outer mode on drop (LIFO).
            with_mode(MoeArmMode::Prefill, || {
                assert_eq!(current_mode(), Some(MoeArmMode::Prefill));
            });
            assert_eq!(current_mode(), Some(MoeArmMode::Verify));
        });

        assert_eq!(current_mode(), None, "the guard must not outlive its scope");
        assert_eq!(current_path(), MoePath::Unspecified);

        // An explicit guard object dropped early behaves the same.
        let g = enter_mode(MoeArmMode::Decode);
        assert_eq!(current_mode(), Some(MoeArmMode::Decode));
        drop(g);
        assert_eq!(current_mode(), None);
    }

    // -- T2: selector -------------------------------------------------------

    /// The verify window (M 2..=4) must be bitwise-equal to the M=1 row: with
    /// ANY matrix arm installed, `Verify` selects the M=1 bitwise arm, which is
    /// exactly what an M=1 call with no matrix resolves to.
    #[test]
    fn verify_band_is_bitwise_equal_to_m1_with_a_matrix() {
        let m1 = select(MoePath::Unspecified, 1, None);
        assert_eq!(m1, Arm::BitwiseM1);
        for m in 1..=8usize {
            for arm in [Arm::MegaKernel, Arm::KqNative, Arm::PrefillDequantGemm] {
                let entry = matrix(arm);
                assert_eq!(
                    select(MoePath::Verify, m, Some(&entry)),
                    m1,
                    "verify m={m} must ignore matrix arm {arm:?}"
                );
            }
        }
    }

    /// With no guard active the 2..=4 band defaults to the bitwise arm (the
    /// M=2 graph is prewarmed outside any guard, and its captured decisions
    /// must match what Verify later replays).
    #[test]
    fn unset_defaults_to_bitwise_in_the_verify_band() {
        for m in 2..=4usize {
            assert_eq!(select(MoePath::Unspecified, m, None), Arm::BitwiseM1);
            let entry = matrix(Arm::MegaKernel);
            assert_eq!(
                select(MoePath::Unspecified, m, Some(&entry)),
                Arm::BitwiseM1,
                "the unset {m}-row band is the verify band: matrix must not override"
            );
        }
        // Outside the band the matrix applies (M=1 without an entry is the
        // named reference arm; other rows leave the site heuristic alone).
        assert_eq!(select(MoePath::Unspecified, 1, None), Arm::BitwiseM1);
        let int8 = matrix(Arm::W8a8Int8);
        assert_eq!(select(MoePath::Unspecified, 1, Some(&int8)), Arm::W8a8Int8);
        assert_eq!(select(MoePath::Unspecified, 8, None), Arm::Unspecified);
    }

    #[test]
    fn matrix_arm_applies_on_decode_and_prefill() {
        let dot4 = matrix(Arm::GroupedW8a8Int8Dot4);
        assert_eq!(
            select(MoePath::Decode, 1, Some(&dot4)),
            Arm::GroupedW8a8Int8Dot4
        );
        let gemm = matrix(Arm::PrefillDequantGemm);
        assert_eq!(
            select(MoePath::Prefill, 64, Some(&gemm)),
            Arm::PrefillDequantGemm
        );
        assert_eq!(select(MoePath::Prefill, 64, None), Arm::Unspecified);
    }

    // -- T2: mode-aware graph keys ------------------------------------------

    /// Replay runs no host code, so a graph may only be replayed under the mode
    /// it was captured in: the suffix must differ per mode and be stable
    /// within one mode.
    #[test]
    fn graph_key_suffix_tracks_the_guard() {
        assert_eq!(
            graph_key_suffix(),
            "_dec",
            "unset capture is a decode capture"
        );
        with_mode(MoeArmMode::Decode, || {
            assert_eq!(graph_key_suffix(), "_dec")
        });
        with_mode(MoeArmMode::Verify, || {
            assert_eq!(graph_key_suffix(), "_ver");
            assert_ne!(graph_key_suffix(), "_dec");
        });
        with_mode(MoeArmMode::Prefill, || {
            assert_eq!(graph_key_suffix(), "_prf")
        });
        assert_eq!(graph_key_suffix(), "_dec");
    }

    // -- T4: per-key admission gate ----------------------------------------

    /// Build a gate entry for the prefill band of `fmt`.
    fn gate(
        arm: Arm,
        fmt: Option<u16>,
        nrms_err: f32,
        abs_err: f32,
        admitted: bool,
    ) -> ArmGateEntry {
        ArmGateEntry {
            gpu_arch: "gfx1200",
            path: Some(MoePath::Prefill),
            fmt,
            m_band: Some(M_BAND_PREFILL),
            arm,
            nrms_err,
            abs_err,
            admitted,
        }
    }

    /// The frozen table is seeded from T5's already-recorded host-oracle gate
    /// `|a-b|/max(|b|,1e-2) <= 1e-3`: nrms bound 1e-3, abs floor 1e-2, AND.
    #[test]
    fn frozen_table_seeds_every_t5_format_with_and() {
        assert_eq!(ADMISSION_BOUNDS.len(), 7, "one row per T5 format");
        for fmt in 0..=6u8 {
            let b = format_bound(fmt).unwrap_or_else(|| panic!("fmt {fmt} must be seeded"));
            assert_eq!(b.fmt, fmt);
            assert_eq!(b.nrms_bound, 1e-3, "T5 host-oracle nrms gate");
            assert_eq!(b.abs_floor, 1e-2, "T5 denominator floor");
            assert_eq!(
                b.combine,
                Combine::And,
                "OR needs a per-format justification; the seed has none"
            );
            assert!(!b.source.is_empty(), "every row cites its source");
        }
        assert!(
            format_bound(7).is_none(),
            "unseeded formats are unsupported"
        );
    }

    /// AND is the default: BOTH measured values must hold.
    #[test]
    fn and_semantics_requires_both_metrics() {
        let b = format_bound(0).expect("IQ3_S bound"); // AND
        assert!(b.admits(5e-4, 5e-3), "both inside -> admitted");
        assert!(!b.admits(5e-4, 2e-2), "abs over the floor -> refused");
        assert!(!b.admits(2e-3, 5e-3), "nrms over the bound -> refused");
        assert!(!b.admits(2e-3, 2e-2), "both over -> refused");
    }

    /// OR is reachable only through the justified constructor, and then one
    /// metric is enough. The frozen table itself never uses it un-justified.
    #[test]
    fn or_semantics_only_with_a_justified_format() {
        assert!(
            ADMISSION_BOUNDS.iter().all(|b| b.combine == Combine::And),
            "no seeded format carries an OR justification"
        );
        let or = AdmissionBound::or(
            9,
            1e-3,
            1e-2,
            "fmt 9: the abs metric is the only meaningful one at this shape",
        );
        assert!(or.admits(5e-4, 1.0), "OR: nrms inside is enough");
        assert!(or.admits(1.0, 5e-3), "OR: abs inside is enough");
        assert!(!or.admits(2e-3, 2e-2), "OR: neither -> refused");
        // The same numbers under AND refuse the one-sided cases.
        let and = AdmissionBound::and(9, 1e-3, 1e-2, "test");
        assert!(!and.admits(5e-4, 1.0));
        assert!(!and.admits(1.0, 5e-3));
        assert!(and.admits(5e-4, 5e-3));
    }

    /// A packed K-quant fmt is judged on BOTH banks; an unknown bank is
    /// unsupported.
    #[test]
    fn packed_kq_fmt_judges_both_banks() {
        // gate IQ3_S (0) + down Q4_K (1): both seeded -> judged.
        assert_eq!(admit_fmt(Some(fmt::kq(0, 1)), 5e-4, 5e-3), Some(true));
        assert_eq!(admit_fmt(Some(fmt::kq(0, 1)), 2e-3, 5e-3), Some(false));
        // down bank unknown -> unsupported, never admitted.
        assert_eq!(admit_fmt(Some(fmt::kq(0, fmt::KQ_UNKNOWN)), 0.0, 0.0), None);
        // plain seeded id / unknown id / no id.
        assert_eq!(admit_fmt(Some(0), 0.0, 0.0), Some(true));
        assert_eq!(admit_fmt(Some(7), 0.0, 0.0), None);
        assert_eq!(admit_fmt(Some(fmt::UNSPECIFIED), 0.0, 0.0), None);
        assert_eq!(admit_fmt(None, 0.0, 0.0), None);
    }

    /// An entry measured over the bound is demoted: a stale `admitted: true`
    /// cannot admit it, and the selector falls back to the default policy.
    #[test]
    fn over_bound_entry_is_demoted_and_select_falls_back() {
        let mut e = gate(Arm::MegaKernel, Some(0), 2e-3, 5e-3, true);
        assert!(!e.is_admitted(), "nrms over the bound must demote");
        assert_eq!(select(MoePath::Prefill, 64, Some(&e)), Arm::Unspecified);
        assert!(!e.demote(), "demote records the refusal");
        assert!(!e.admitted, "demotion is written back to the entry");

        // Over the abs floor only: same demotion.
        let abs_over = gate(Arm::MegaKernel, Some(0), 5e-4, 2e-2, true);
        assert!(!abs_over.is_admitted());
        assert_eq!(
            select(MoePath::Prefill, 64, Some(&abs_over)),
            Arm::Unspecified
        );

        // A recorded refusal is a veto re-derivation cannot override.
        let vetoed = gate(Arm::MegaKernel, Some(0), 5e-4, 5e-3, false);
        assert!(!vetoed.is_admitted());

        // In-bound and recorded admitted: the selector takes its arm.
        let ok = gate(Arm::MegaKernel, Some(0), 5e-4, 5e-3, true);
        assert!(ok.is_admitted());
        assert_eq!(select(MoePath::Prefill, 64, Some(&ok)), Arm::MegaKernel);
    }

    /// Fallback totality: a gate that is missing, unsupported or failed is
    /// indistinguishable from no gate at all.
    #[test]
    fn fallback_totality_miss_unsupported_failed() {
        // (path, m, the default arm with no usable matrix entry)
        let cells = [
            (MoePath::Decode, 1, Arm::BitwiseM1),
            (MoePath::Unspecified, 1, Arm::BitwiseM1),
            (MoePath::Unspecified, 2, Arm::BitwiseM1),
            (MoePath::Unspecified, 3, Arm::BitwiseM1),
            (MoePath::Unspecified, 4, Arm::BitwiseM1),
            (MoePath::Unspecified, 8, Arm::Unspecified),
            (MoePath::Prefill, 64, Arm::Unspecified),
            (MoePath::Verify, 3, Arm::BitwiseM1),
        ];
        // miss: no entry.
        for (path, m, default) in cells {
            assert_eq!(select(path, m, None), default, "miss {path:?} m={m}");
        }
        // unsupported: no frozen bound for the recorded fmt.
        for fmt in [
            None,
            Some(fmt::UNSPECIFIED),
            Some(7),
            Some(fmt::kq(fmt::KQ_UNKNOWN, 0)),
        ] {
            let e = gate(Arm::MegaKernel, fmt, 0.0, 0.0, true);
            assert!(!e.is_admitted(), "{fmt:?} must be unsupported");
            for (path, m, default) in cells {
                assert_eq!(
                    select(path, m, Some(&e)),
                    default,
                    "unsupported {fmt:?} {path:?} m={m} must fall back"
                );
            }
        }
        // failed: measured over the bound.
        let failed = gate(Arm::MegaKernel, Some(0), 0.0, 2e-2, true);
        for (path, m, default) in cells {
            assert_eq!(
                select(path, m, Some(&failed)),
                default,
                "failed {path:?} m={m} must fall back"
            );
        }
        // The reference bands stay pinned even with an admitted gate.
        let ok = gate(Arm::MegaKernel, Some(0), 0.0, 0.0, true);
        assert_eq!(select(MoePath::Verify, 8, Some(&ok)), Arm::BitwiseM1);
        assert_eq!(select(MoePath::Unspecified, 2, Some(&ok)), Arm::BitwiseM1);
    }

    /// The M bands are the ones the T0 inventory recorded.
    #[test]
    fn m_band_matches_the_inventory() {
        assert_eq!(m_band(0), M_BAND_DECODE);
        assert_eq!(m_band(1), M_BAND_DECODE);
        for m in 2..=4 {
            assert_eq!(m_band(m), M_BAND_VERIFY, "MTP verify window");
        }
        // Rows past the verify window are prefill-shaped; the inventory
        // recorded no band between 4 and 8.
        for m in [5, 6, 7, 8, 32, 250, 2048] {
            assert_eq!(m_band(m), M_BAND_PREFILL);
        }
    }

    /// `Arm` has a total numeric inverse (u16 ids are the wire form).
    #[test]
    fn arm_ids_roundtrip_totally() {
        for arm in [
            Arm::Unspecified,
            Arm::KqNative,
            Arm::PrefillDequantGemm,
            Arm::MegaKernel,
            Arm::BitwiseM1,
            Arm::Dot4MoeGrouped,
            Arm::Dot4MoeGateUp,
            Arm::GhostRavenQwen4MoeGrouped,
            Arm::GhostCrowQwen4GateUpPair,
        ] {
            assert_eq!(Arm::from_u16(arm.as_u16()), arm);
        }
        assert_eq!(Arm::from_u16(u16::MAX), Arm::Unspecified);
    }

    /// Qwen4 GhostRaven/GhostCrow launchers have distinct arm identities and
    /// declared arms (never aliased onto the dot4 grouped launchers).
    #[test]
    fn qwen4_ghost_launchers_have_distinct_arms() {
        assert_eq!(
            Launcher::GhostRavenQwen4MoeGrouped.expected_arm(),
            Arm::GhostRavenQwen4MoeGrouped
        );
        assert_eq!(
            Launcher::GhostCrowQwen4GateUpPair.expected_arm(),
            Arm::GhostCrowQwen4GateUpPair
        );
        assert_ne!(
            Launcher::GhostRavenQwen4MoeGrouped.expected_arm(),
            Launcher::Dot4MoeGroupedBatched.expected_arm()
        );
        assert_ne!(
            Launcher::GhostCrowQwen4GateUpPair.expected_arm(),
            Launcher::Dot4MoeGateUpGroupedBatched.expected_arm()
        );
    }
}
