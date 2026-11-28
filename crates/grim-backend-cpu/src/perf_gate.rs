//! Performance gate for the CPU backend.
//!
//! Mirrors `grim-backend-rocm/src/perf_gate.rs` deliberately: same five types
//! (`Measurement`, `BaselineEntry`, `BaselineTable`, `Verdict`, `PerfGate`), same
//! `fails_ci()` contract, same JSON round-trip. The only differences are the
//! unit (nanoseconds per call rather than cycles) and the baseline key (a
//! `CpuCacheKey` string rather than a kernel name plus arch), because a CPU
//! dispatch decision is already keyed by (entry, ISA, hardware fingerprint).
//!
//! A CPU-side gate is what makes the performance half of the parity goal
//! falsifiable: without it, "the AVX2 tier is faster" is an anecdote rather
//! than a checked invariant.

use std::path::{Path, PathBuf};

use grim_tensor::{Error, Result};
use serde::{Deserialize, Serialize};

/// One timing observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measurement {
    /// Nanoseconds per call.
    pub ns_per_call: f64,
}

impl Measurement {
    /// Percent by which `self` exceeds `baseline`.
    pub fn delta_pct_vs(&self, baseline: f64) -> f64 {
        if baseline > 0.0 {
            (self.ns_per_call - baseline) / baseline * 100.0
        } else {
            f64::INFINITY
        }
    }
}

/// A recorded baseline for one dispatch key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineEntry {
    pub ns_per_call: f64,
    pub threshold_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_at: Option<String>,
}

/// The baseline table: one entry per dispatch key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineTable {
    pub schema: String,
    pub host_fingerprint: String,
    pub entries: std::collections::BTreeMap<String, BaselineEntry>,
}

impl Default for BaselineTable {
    fn default() -> Self {
        Self {
            schema: "grim.cpu.perf_baseline.v1".to_string(),
            host_fingerprint: String::new(),
            entries: Default::default(),
        }
    }
}

impl BaselineTable {
    pub fn for_host(fingerprint: impl Into<String>) -> Self {
        Self {
            host_fingerprint: fingerprint.into(),
            ..Self::default()
        }
    }

    pub fn host_fingerprint(&self) -> &str {
        &self.host_fingerprint
    }

    /// Record or replace the baseline for `key`.
    pub fn set_entry(&mut self, key: &str, ns_per_call: f64, threshold_pct: f64) -> Result<()> {
        if !ns_per_call.is_finite() || ns_per_call <= 0.0 {
            return Err(Error::Backend(format!(
                "perf_gate: baseline for {key} must be finite and positive, got {ns_per_call}"
            )));
        }
        if !threshold_pct.is_finite() || threshold_pct < 0.0 {
            return Err(Error::Backend(format!(
                "perf_gate: threshold for {key} must be finite and >= 0, got {threshold_pct}"
            )));
        }
        self.entries.insert(
            key.to_string(),
            BaselineEntry {
                ns_per_call,
                threshold_pct,
                tier: None,
                measured_at: None,
            },
        );
        Ok(())
    }

    pub fn entry(&self, key: &str) -> Option<&BaselineEntry> {
        self.entries.get(key)
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| Error::Backend(format!("perf_gate: serialise baseline: {e}")))
    }

    pub fn from_json(s: &str) -> Result<Self> {
        serde_json::from_str(s)
            .map_err(|e| Error::Backend(format!("perf_gate: parse baseline: {e}")))
    }

    pub fn load_baseline(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Error::Backend(format!("perf_gate: read {}: {e}", path.as_ref().display()))
        })?;
        Self::from_json(&text)
    }

    pub fn default_baseline_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("perf_baseline_cpu.json")
    }

    pub fn load_default_baseline() -> Result<Self> {
        Self::load_baseline(Self::default_baseline_path())
    }
}

/// The outcome of comparing a measurement against a baseline.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Within {
        delta_pct: f64,
        threshold_pct: f64,
    },
    Regressed {
        baseline: f64,
        current: f64,
        delta_pct: f64,
        threshold_pct: f64,
    },
    NoBaseline {
        reason: String,
    },
}

impl Verdict {
    /// Construct a `Within` verdict, rejecting a caller that passes a delta
    /// beyond the threshold rather than silently reporting a pass.
    pub fn within(delta_pct: f64, threshold_pct: f64) -> Self {
        if delta_pct > threshold_pct {
            Self::Regressed {
                baseline: 100.0,
                current: 100.0 * (1.0 + delta_pct / 100.0),
                delta_pct,
                threshold_pct,
            }
        } else {
            Self::Within {
                delta_pct,
                threshold_pct,
            }
        }
    }

    pub fn regressed(current: f64, threshold_pct: f64) -> Self {
        let baseline = if threshold_pct > 0.0 {
            current / (1.0 + threshold_pct / 100.0)
        } else {
            0.0
        };
        let delta_pct = if baseline > 0.0 {
            (current - baseline) / baseline * 100.0
        } else {
            f64::NAN
        };
        Self::Regressed {
            baseline,
            current,
            delta_pct,
            threshold_pct,
        }
    }

    pub fn no_baseline(reason: impl Into<String>) -> Self {
        Self::NoBaseline {
            reason: reason.into(),
        }
    }

    /// True when the gate should fail CI on this verdict.
    ///
    /// A missing baseline is **not** a failure: the first run on a new host has
    //nothing to compare against, and failing it would make the gate
    //unusable on any machine that has not been seeded.
    pub fn fails_ci(&self) -> bool {
        matches!(self, Verdict::Regressed { .. })
    }
}

/// The gate itself.
#[derive(Debug, Clone)]
pub struct PerfGate {
    table: BaselineTable,
}

impl PerfGate {
    pub fn new(table: BaselineTable) -> Self {
        Self { table }
    }

    pub fn table(&self) -> &BaselineTable {
        &self.table
    }

    pub fn table_mut(&mut self) -> &mut BaselineTable {
        &mut self.table
    }

    /// Compare `m` against the baseline for `key`.
    pub fn compare(&self, key: &str, m: Measurement) -> Verdict {
        match self.table.entry(key) {
            Some(entry) => {
                let delta = m.delta_pct_vs(entry.ns_per_call);
                Verdict::within(delta, entry.threshold_pct)
            }
            None => Verdict::no_baseline(format!("no baseline recorded for {key}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_reports_within_for_a_small_regression() {
        let mut t = BaselineTable::for_host("test-host");
        t.set_entry("gemm_m1", 100.0, 5.0).unwrap();
        let g = PerfGate::new(t);
        assert!(matches!(
            g.compare("gemm_m1", Measurement { ns_per_call: 103.0 }),
            Verdict::Within { .. }
        ));
        assert!(
            !g.compare("gemm_m1", Measurement { ns_per_call: 103.0 })
                .fails_ci()
        );
    }

    #[test]
    fn gate_fails_ci_on_a_real_regression() {
        let mut t = BaselineTable::for_host("test-host");
        t.set_entry("gemm_m1", 100.0, 5.0).unwrap();
        let g = PerfGate::new(t);
        let v = g.compare("gemm_m1", Measurement { ns_per_call: 130.0 });
        assert!(v.fails_ci(), "{v:?}");
    }

    #[test]
    fn a_missing_baseline_is_not_a_failure() {
        let g = PerfGate::new(BaselineTable::for_host("test-host"));
        let v = g.compare("never-seeded", Measurement { ns_per_call: 1.0 });
        assert!(matches!(v, Verdict::NoBaseline { .. }));
        assert!(!v.fails_ci());
    }

    #[test]
    fn within_rejects_a_delta_beyond_the_threshold() {
        // A caller passing 20% against a 5% threshold asked for a pass it did
        // not earn; the constructor must not hand one back.
        assert!(matches!(
            Verdict::within(20.0, 5.0),
            Verdict::Regressed { .. }
        ));
    }

    #[test]
    fn set_entry_rejects_a_nonsense_baseline() {
        let mut t = BaselineTable::for_host("h");
        assert!(t.set_entry("k", 0.0, 5.0).is_err());
        assert!(t.set_entry("k", f64::NAN, 5.0).is_err());
        assert!(t.set_entry("k", 100.0, -1.0).is_err());
    }

    #[test]
    fn json_round_trip_preserves_the_table() {
        let mut t = BaselineTable::for_host("host-abc");
        t.set_entry("gemm_m1", 100.0, 5.0).unwrap();
        t.set_entry("attention", 250.0, 10.0).unwrap();
        let json = t.to_json_pretty().unwrap();
        assert_eq!(BaselineTable::from_json(&json).unwrap(), t);
    }

    #[test]
    fn an_improvement_is_within_not_regressed() {
        let mut t = BaselineTable::for_host("h");
        t.set_entry("k", 100.0, 5.0).unwrap();
        let g = PerfGate::new(t);
        assert!(!g.compare("k", Measurement { ns_per_call: 50.0 }).fails_ci());
    }
}
