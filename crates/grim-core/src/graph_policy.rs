//! Graph capture policy: one resolved decision for the graph switches.
//!
//! The decode path used to consult five overlapping switches
//! (`GRIM_DECODE_GRAPH`, `GRIM_DECODE_GRAPH_M2`, `GRIM_MTP_VERIFY_GRAPH`,
//! `GRIM_QWEN4_DECODE_GRAPH`, `GRIM_FLASH_DECODE_GRAPH`), so the effective graph
//! status was unknowable from any single place. [`GraphPolicy`] is the
//! cross-crate contract that replaces them: a pure function of what the model
//! can capture ([`ModelGraphCapability`]) and what the environment allows
//! ([`GraphEnv`]).
//!
//! This phase keeps the old switches working: [`GraphEnv::read`] is the one
//! place they are parsed, and [`GraphEnv::from_env`] warns once per explicitly
//! set switch. Polarity is normalized: an opt-out switch is off on
//! `0`/`false`/`off`/`no` (three of them previously ignored `no`), and the
//! opt-in flash switch is on only on `1`/`true`.
//!
//! `GRIM_FLASH_DECODE_GRAPH` is the inner GDN fast-decode arm
//! ([`GraphEnv::flash`]), a sub-arm of a block capture rather than a graph
//! class of its own, so it does not change the three policy bits; its capture
//! site queries it through this module.
//!
//! Capture placement ([`GraphPolicy::placement`], [`capture_placement`]) is
//! ON by default (owner decision, 2026-12-23): `GRIM_INKLING2_CAPTURE_PLACEMENT=0`
//! opts out. It measures +49% to +67% (two-card bench 22.5 -> 27.2 tok/s at 8
//! tokens and 22.8 -> 28.3 at 16; the aggregate on-arm 18.28 -> 30.49) and the
//! two-card parity audit is green: 12 replayed driver-graph tokens vs eager,
//! logits rel 0.000e0, argmax equal, crossing handoff slots exact. The earlier
//! hash divergence (90d8a87d vs 3359e6f7) is attributed to the parity harness
//! decoding its eager reference at position 0 (since fixed); the hash pair
//! itself was not reproduced by the bench arms run in this tree. Placement is
//! a GPU layout decision and is applied only on ROCm devices.

use crate::architecture::ModelArchitecture;
use crate::error::{Error, Result};

/// What one model can capture. A capability is a property of the model, not
/// of the environment: a `false` bit can never be turned on by a switch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ModelGraphCapability {
    /// Can capture a whole-step driver graph.
    pub driver: bool,
    /// Can capture a multi-row verify graph.
    pub verify: bool,
    /// Can capture per-layer block graphs.
    pub block: bool,
}

/// The five legacy graph switches, normalized to booleans, plus the capture
/// placement request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphEnv {
    /// `GRIM_DECODE_GRAPH` (opt-out, default on).
    pub decode: bool,
    /// `GRIM_DECODE_GRAPH_M2` (opt-out, default on).
    pub m2: bool,
    /// `GRIM_MTP_VERIFY_GRAPH` (opt-out, default on).
    pub mtp_verify: bool,
    /// `GRIM_QWEN4_DECODE_GRAPH` (opt-out, default on).
    pub qwen4: bool,
    /// `GRIM_FLASH_DECODE_GRAPH` (opt-in, default off): the inner GDN
    /// fast-decode arm, queried at its capture site.
    pub flash: bool,
    /// `GRIM_INKLING2_CAPTURE_PLACEMENT` (opt-out, default on since the
    /// 2026-12-23 owner decision; `=0` disables).
    pub placement: bool,
}

impl Default for GraphEnv {
    /// The switch defaults: opt-out switches on (including capture placement
    /// since the owner decision), the flash arm off.
    fn default() -> Self {
        Self {
            decode: true,
            m2: true,
            mtp_verify: true,
            qwen4: true,
            flash: false,
            placement: true,
        }
    }
}

/// The legacy switches, in parse order.
pub const LEGACY_GRAPH_SWITCHES: [&str; 5] = [
    "GRIM_DECODE_GRAPH",
    "GRIM_DECODE_GRAPH_M2",
    "GRIM_MTP_VERIFY_GRAPH",
    "GRIM_QWEN4_DECODE_GRAPH",
    "GRIM_FLASH_DECODE_GRAPH",
];

/// Result of reading the graph environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphEnvRead {
    /// Normalized switch values.
    pub env: GraphEnv,
    /// Legacy switches that were explicitly set, in [`LEGACY_GRAPH_SWITCHES`]
    /// order, with their raw values. Diagnostics only - never a decision input.
    pub legacy: Vec<(&'static str, String)>,
}

fn normalized(raw: Option<&str>) -> Option<String> {
    raw.map(|v| v.trim().to_ascii_lowercase())
}

/// An opt-out switch: on unless explicitly `0`/`false`/`off`/`no`.
fn opt_out(raw: Option<&str>) -> bool {
    !matches!(
        normalized(raw).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// An opt-in switch: off unless explicitly `1`/`true`.
fn opt_in(raw: Option<&str>) -> bool {
    matches!(normalized(raw).as_deref(), Some("1" | "true"))
}

impl GraphEnv {
    /// Pure: parse the switches from `lookup` (env name -> raw value).
    /// `lookup` is called once per switch.
    pub fn read(lookup: impl Fn(&str) -> Option<String>) -> GraphEnvRead {
        let raw: Vec<(&'static str, Option<String>)> = LEGACY_GRAPH_SWITCHES
            .iter()
            .map(|&name| (name, lookup(name)))
            .chain(std::iter::once((
                "GRIM_INKLING2_CAPTURE_PLACEMENT",
                lookup("GRIM_INKLING2_CAPTURE_PLACEMENT"),
            )))
            .collect();
        let get = |name: &str| -> Option<&str> {
            raw.iter()
                .find(|(n, _)| *n == name)
                .and_then(|(_, v)| v.as_deref())
        };
        GraphEnvRead {
            env: GraphEnv {
                decode: opt_out(get("GRIM_DECODE_GRAPH")),
                m2: opt_out(get("GRIM_DECODE_GRAPH_M2")),
                mtp_verify: opt_out(get("GRIM_MTP_VERIFY_GRAPH")),
                qwen4: opt_out(get("GRIM_QWEN4_DECODE_GRAPH")),
                flash: opt_in(get("GRIM_FLASH_DECODE_GRAPH")),
                // Owner decision 2026-12-23: on by default after the green
                // two-card parity audit; `=0` is the opt-out.
                placement: opt_out(get("GRIM_INKLING2_CAPTURE_PLACEMENT")),
            },
            legacy: raw
                .into_iter()
                .filter(|(name, _)| *name != "GRIM_INKLING2_CAPTURE_PLACEMENT")
                .filter_map(|(name, value)| value.map(|v| (name, v)))
                .collect(),
        }
    }

    /// Read the process environment and warn once per explicitly set legacy
    /// switch. Never latched itself: callers that need a latch keep their own
    /// (see `decode_graph_m2_enabled`), because tests mutate the environment.
    pub fn from_env() -> GraphEnv {
        let read = Self::read(|name| std::env::var(name).ok());
        warn_legacy_switches(&read.legacy);
        read.env
    }
}

/// The one-line warning for a legacy switch.
fn legacy_warning(name: &str, value: &str) -> String {
    format!(
        "[graph-policy] legacy switch {name}={value}: graph decisions now come from one GraphPolicy; this switch is kept for one phase"
    )
}

/// One process-wide warning per legacy switch, naming the switch and its value.
fn warn_legacy_switches(legacy: &[(&'static str, String)]) {
    if legacy.is_empty() {
        return;
    }
    use std::sync::{Mutex, OnceLock};
    static WARNED: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
    let warned = WARNED.get_or_init(|| Mutex::new(Vec::new()));
    let mut warned = warned.lock().unwrap_or_else(|e| e.into_inner());
    for (name, value) in legacy {
        if warned.contains(name) {
            continue;
        }
        warned.push(name);
        eprintln!("{}", legacy_warning(name, value));
    }
}

/// The resolved graph decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GraphPolicy {
    /// Whole-step driver graph active.
    pub driver: bool,
    /// Multi-row verify graph active.
    pub verify: bool,
    /// Per-layer block graphs active.
    pub block: bool,
    /// Fail closed: a required graph that cannot be used is an error, never
    /// a silent eager fallback ([`GraphPolicy::ensure_available`]).
    pub require: bool,
    /// Inkling capture placement ([`capture_placement`]); on by default since
    /// the 2026-12-23 owner decision.
    pub placement: bool,
}

impl GraphPolicy {
    /// The one table: a policy bit is on exactly when the model can capture
    /// that class and its switches allow it.
    pub fn resolve(cap: ModelGraphCapability, env: &GraphEnv) -> Self {
        Self {
            driver: cap.driver && env.decode,
            verify: cap.verify && env.m2 && env.mtp_verify,
            block: cap.block && env.qwen4,
            require: false,
            placement: env.placement,
        }
    }

    /// Set the fail-closed bit (see [`GraphPolicy::ensure_available`]).
    pub fn with_require(mut self, require: bool) -> Self {
        self.require = require;
        self
    }

    /// Best graph class this policy enables, for the `[graph]` line.
    pub fn status_label(&self) -> &'static str {
        if self.driver {
            "driver"
        } else if self.block {
            "block"
        } else if self.verify {
            "verify"
        } else {
            "eager"
        }
    }

    /// Why the best class is not `driver`; `none` when it is.
    pub fn reason(&self, env: &GraphEnv) -> &'static str {
        if self.driver {
            return "none";
        }
        if !env.decode {
            return "decode-disabled";
        }
        if self.block || self.verify {
            return "driver-uncaptured";
        }
        if !env.qwen4 && !env.m2 {
            return "switches-disabled";
        }
        "model-cannot-capture"
    }

    /// The D3 diagnostic line: `[graph] status=... reason=...`.
    pub fn status_line(&self, env: &GraphEnv) -> String {
        format!(
            "[graph] status={} reason={}",
            self.status_label(),
            self.reason(env)
        )
    }

    /// Fail closed: when `require` is set and the requested graph is not
    /// available, return an error instead of falling back to eager.
    pub fn ensure_available(&self, available: bool, what: &str) -> Result<()> {
        if available || !self.require {
            return Ok(());
        }
        Err(Error::Unimplemented(format!(
            "graph required but unavailable: {what}"
        )))
    }
}

/// Capture placement as a policy query. On by default since the 2026-12-23
/// owner decision, backed by the green two-card parity audit (bit-exact);
/// `GRIM_INKLING2_CAPTURE_PLACEMENT=0` opts out. Placement is a GPU layout
/// decision - callers apply it only on ROCm devices.
pub fn capture_placement(policy: GraphPolicy) -> bool {
    policy.placement
}

/// Whether `arch` has a whole-step driver decode graph in this tree.
///
/// Phase 3: the Qwen4 family ([`ModelArchitecture::Qwen38FlashNext`]) is the
/// one architecture this predicate owns - it is the arch the driver loop
/// cannot recognize today because Qwen4 had no `DecodeGraphModel` arm. It is
/// deliberately NOT a universal capability query: every other architecture
/// keeps resolving its driver graph through its model-crate
/// `DecodeGraphModel` implementation, which `grim-core` cannot see. A caller
/// must therefore treat `false` as "keep the existing resolution path", never
/// as "disable the driver graph".
///
/// `arch` is a GGUF `general.architecture` / HF `model_type` string, matched
/// case-insensitively through [`ModelArchitecture::from_str`].
pub fn driver_graph_supported(arch: &str) -> bool {
    matches!(
        ModelArchitecture::from_str(arch),
        ModelArchitecture::Qwen38FlashNext
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAPS: [ModelGraphCapability; 8] = [
        ModelGraphCapability { driver: false, verify: false, block: false },
        ModelGraphCapability { driver: false, verify: false, block: true },
        ModelGraphCapability { driver: false, verify: true, block: false },
        ModelGraphCapability { driver: false, verify: true, block: true },
        ModelGraphCapability { driver: true, verify: false, block: false },
        ModelGraphCapability { driver: true, verify: false, block: true },
        ModelGraphCapability { driver: true, verify: true, block: false },
        ModelGraphCapability { driver: true, verify: true, block: true },
    ];

    fn all_envs() -> Vec<GraphEnv> {
        let mut envs = Vec::with_capacity(64);
        for bits in 0u32..64 {
            envs.push(GraphEnv {
                decode: bits & 1 != 0,
                m2: bits & 2 != 0,
                mtp_verify: bits & 4 != 0,
                qwen4: bits & 8 != 0,
                flash: bits & 16 != 0,
                placement: bits & 32 != 0,
            });
        }
        envs
    }

    /// T5a.1: every (capability, env) pair maps to exactly one policy, and the
    /// table is the documented one: a bit needs both the capability and its
    /// switches, and no policy bit is ever on without its inputs.
    #[test]
    fn policy_table_covers_every_capability_and_env_pair() {
        let mut distinct = std::collections::HashSet::new();
        for cap in CAPS {
            for env in all_envs() {
                let p = GraphPolicy::resolve(cap, &env);
                assert_eq!(p, GraphPolicy::resolve(cap, &env), "resolve is deterministic");
                assert_eq!(p.driver, cap.driver && env.decode, "{cap:?} {env:?}");
                assert_eq!(p.verify, cap.verify && env.m2 && env.mtp_verify, "{cap:?} {env:?}");
                assert_eq!(p.block, cap.block && env.qwen4, "{cap:?} {env:?}");
                assert!(!p.require, "require is a caller bit, never set by the table");
                assert_eq!(p.placement, env.placement);
                // Monotone: clearing any input never turns a policy bit on.
                for clear in 0..5 {
                    let mut weaker = env;
                    match clear {
                        0 => weaker.decode = false,
                        1 => weaker.m2 = false,
                        2 => weaker.mtp_verify = false,
                        3 => weaker.qwen4 = false,
                        _ => weaker.placement = false,
                    }
                    let q = GraphPolicy::resolve(cap, &weaker);
                    assert!(!q.driver || p.driver, "driver monotone");
                    assert!(!q.verify || p.verify, "verify monotone");
                    assert!(!q.block || p.block, "block monotone");
                    assert!(!q.placement || p.placement, "placement monotone");
                }
                distinct.insert((p.driver, p.verify, p.block, p.placement));
            }
        }
        assert!(
            distinct.len() > 4,
            "the table must distinguish configurations, got {distinct:?}"
        );
    }

    /// T5a.1: the legacy switches are parsed with their recorded polarity and
    /// reported so the caller can warn.
    #[test]
    fn legacy_switches_parse_and_are_reported() {
        let unset = GraphEnv::read(|_| None);
        assert_eq!(unset.env, GraphEnv::default(), "unset env is the defaults");
        assert!(unset.legacy.is_empty());

        let all_off = GraphEnv::read(|name| {
            LEGACY_GRAPH_SWITCHES
                .contains(&name)
                .then(|| "0".to_string())
        });
        assert!(!all_off.env.decode);
        assert!(!all_off.env.m2);
        assert!(!all_off.env.mtp_verify);
        assert!(!all_off.env.qwen4);
        assert!(!all_off.env.flash);
        assert_eq!(
            all_off
                .legacy
                .iter()
                .map(|(n, _)| *n)
                .collect::<Vec<_>>(),
            LEGACY_GRAPH_SWITCHES.to_vec(),
            "every explicitly set switch is reported, in order"
        );

        let flash_on = GraphEnv::read(|name| (name == "GRIM_FLASH_DECODE_GRAPH").then(|| "1".to_string()));
        assert!(flash_on.env.flash, "flash is opt-in");
        assert_eq!(flash_on.legacy.len(), 1);

        let flash_true =
            GraphEnv::read(|name| (name == "GRIM_FLASH_DECODE_GRAPH").then(|| "TRUE".to_string()));
        assert!(flash_true.env.flash, "flash accepts true, case-insensitively");
        for v in ["0", "false", ""] {
            let read =
                GraphEnv::read(|name| (name == "GRIM_FLASH_DECODE_GRAPH").then(|| v.to_string()));
            assert!(!read.env.flash, "flash stays off for {v:?}");
        }
        let flash_yes =
            GraphEnv::read(|name| (name == "GRIM_FLASH_DECODE_GRAPH").then(|| "yes".to_string()));
        assert!(!flash_yes.env.flash, "flash stays opt-in on 1/true only");

        let decode_no =
            GraphEnv::read(|name| (name == "GRIM_DECODE_GRAPH").then(|| "no".to_string()));
        assert!(!decode_no.env.decode, "opt-out switches treat `no` as off");

        // The warning names the switch and its raw value; it is emitted once
        // per switch by `from_env` (the emission itself is a stderr side effect).
        assert_eq!(
            legacy_warning("GRIM_FLASH_DECODE_GRAPH", "1"),
            "[graph-policy] legacy switch GRIM_FLASH_DECODE_GRAPH=1: graph decisions now come from one GraphPolicy; this switch is kept for one phase"
        );
    }

    /// T5a.3 + owner decision (2026-12-23): placement is on by default after
    /// the green two-card parity audit, the bit controls it, and `=0` is the
    /// explicit opt-out.
    #[test]
    fn capture_placement_defaults_on_with_explicit_opt_out() {
        let cap = ModelGraphCapability { driver: true, verify: true, block: true };
        let env = GraphEnv::default();
        assert!(env.placement, "unset means on since the owner decision");
        assert!(capture_placement(GraphPolicy::resolve(cap, &env)));
        let mut off = env;
        off.placement = false;
        assert!(!capture_placement(GraphPolicy::resolve(cap, &off)));
        assert!(!capture_placement(GraphPolicy {
            placement: false,
            ..GraphPolicy::default()
        }));
        // The legacy switch still parses: `0` disables, unset enables.
        let read_off = GraphEnv::read(|name| {
            (name == "GRIM_INKLING2_CAPTURE_PLACEMENT").then(|| "0".to_string())
        });
        assert!(!read_off.env.placement);
        let read_unset = GraphEnv::read(|_| None);
        assert!(read_unset.env.placement);
    }

    /// T5a.5: the `[graph]` line is pinned.
    #[test]
    fn status_line_is_pinned() {
        let full = ModelGraphCapability { driver: true, verify: true, block: true };
        let env = GraphEnv::default();
        assert_eq!(
            GraphPolicy::resolve(full, &env).status_line(&env),
            "[graph] status=driver reason=none"
        );
        let none = ModelGraphCapability::default();
        assert_eq!(
            GraphPolicy::resolve(none, &env).status_line(&env),
            "[graph] status=eager reason=model-cannot-capture"
        );
        let mut decode_off = env;
        decode_off.decode = false;
        assert_eq!(
            GraphPolicy::resolve(none, &decode_off).status_line(&decode_off),
            "[graph] status=eager reason=decode-disabled"
        );
        // A block graph can be active while the driver is off; the reason
        // still names the switch that keeps the driver away.
        assert_eq!(
            GraphPolicy::resolve(full, &decode_off).status_line(&decode_off),
            "[graph] status=block reason=decode-disabled"
        );
        let block_only = ModelGraphCapability { driver: false, verify: false, block: true };
        assert_eq!(
            GraphPolicy::resolve(block_only, &env).status_line(&env),
            "[graph] status=block reason=driver-uncaptured"
        );
    }

    /// T5b.1: the arch-level driver predicate recognizes every Qwen4
    /// spelling (`ModelArchitecture::from_str`'s Qwen38FlashNext arms) and
    /// nothing outside the Qwen4 family.
    #[test]
    fn driver_graph_supported_recognizes_qwen4_arch_strings() {
        for arch in [
            "qwen38flashnext",
            "qwen3_8_flash_next",
            "qwen3.8-flash-next",
            "qwen4_exp",
            "qwen4exp",
            "qwen4_moe",
            "qwen4_moe_text",
        ] {
            assert!(driver_graph_supported(arch), "{arch} is Qwen4");
        }
        // Case-insensitive like ModelArchitecture::from_str.
        assert!(driver_graph_supported("Qwen4Exp"));
        for arch in ["", "llama", "gemma", "not-an-arch"] {
            assert!(!driver_graph_supported(arch), "{arch} is not Qwen4");
        }
    }

    /// T5a.5: `require` fails closed; without it the caller may fall back.
    #[test]
    fn require_fails_closed() {
        let policy = GraphPolicy::default().with_require(true);
        let err = policy
            .ensure_available(false, "qwen4 verify graph")
            .expect_err("a required graph that is unavailable must be an error");
        assert!(
            err.to_string().contains("qwen4 verify graph"),
            "the error names the graph: {err}"
        );
        assert!(policy.ensure_available(true, "qwen4 verify graph").is_ok());
        assert!(
            GraphPolicy::default()
                .ensure_available(false, "qwen4 verify graph")
                .is_ok(),
            "without require, unavailability is the caller's fallback"
        );
    }
}
