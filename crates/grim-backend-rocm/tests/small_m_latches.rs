//! T1 latch table: every `OnceLock` latch in the small-M dispatch files must
//! be classified here. The set is compared mechanically against the source, so
//! a new latch cannot slip in unclassified.

use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Disposition {
    /// Converted to a resettable cell driven by the small-M policy.
    Converted,
    /// Left process-global; the reason is recorded.
    LeftGlobal(&'static str),
}

const FILES: &[&str] = &[
    "src/device/quant/mod.rs",
    "src/device/compute/dot_gemv.rs",
    "src/device/compute/gemm_launchers.rs",
];

/// `(file, static name, env var, policy field, disposition)`.
/// Rows are keyed by static NAME, not line, because ladders move; a new latch
/// name anywhere in these files fails the coverage test until classified.
const LATCHES: &[(&str, &str, &str, &str, Disposition)] = &[
    // ---- device/quant/mod.rs ----
    (
        "src/device/quant/mod.rs",
        "QMM_TRACE",
        "-",
        "-",
        Disposition::LeftGlobal("diagnostic trace only"),
    ),
    (
        "src/device/quant/mod.rs",
        "BIG_GEMM_TRACE",
        "GRIM_BIG_GEMM_TRACE",
        "-",
        Disposition::LeftGlobal("diagnostic trace only"),
    ),
    // ---- device/compute/dot_gemv.rs ----
    (
        "src/device/compute/dot_gemv.rs",
        "V2",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch, no model-specific evidence"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "SKIP_TAU",
        "GRIM_KGROUP_SKIP_TAU",
        "-",
        Disposition::LeftGlobal("lossy sparsity, off by default and no seed enables it"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "V10",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "V11_COOP",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "SUB_V6_COL8",
        "GRIM_Q2K_SUB_V6_COL8",
        "-",
        Disposition::LeftGlobal("Q2_K col8 variant, off by default"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "SUB_V2",
        "-",
        "-",
        Disposition::LeftGlobal("sub-block variant"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "SUB",
        "-",
        "-",
        Disposition::LeftGlobal("sub-block variant"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "FAST",
        "-",
        "-",
        Disposition::LeftGlobal("heuristic arm"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "ROWS_HV2",
        "GRIM_IQ4XS_ROWS_HV2",
        "-",
        Disposition::LeftGlobal("IQ4_XS hv2 variant has no policy field yet"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "V3",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "V4",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "V8",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "ROWS_R4_VEC",
        "-",
        "format.rows_r4_min_m",
        Disposition::Converted,
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "ROWS_R2_VEC",
        "-",
        "format.rows_r2_min_m",
        Disposition::Converted,
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "SUB_V4_VEC",
        "-",
        "-",
        Disposition::LeftGlobal("sub-block variant"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "Q4K_WMMA_IU8",
        "GRIM_Q4K_WMMA_IU8",
        "-",
        Disposition::LeftGlobal("WMMA IU8 arm has no policy field yet"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "Q4K_MMQ",
        "GRIM_Q4K_MMQ",
        "-",
        Disposition::LeftGlobal("MMQ arm has no policy field yet, off by default"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "SUB_V3_PREFETCH",
        "GRIM_Q4K_SUB_V3_PREFETCH",
        "format.sub_v3_at_m1",
        Disposition::Converted,
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "Q6K_R4_V4",
        "-",
        "format.rows_r4_min_m",
        Disposition::Converted,
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "Q6K_R2_V4",
        "-",
        "format.rows_r2_min_m",
        Disposition::Converted,
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "Q6K_V4",
        "-",
        "format.rows_r4_min_m",
        Disposition::Converted,
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "TILE",
        "-",
        "-",
        Disposition::LeftGlobal("tile heuristic"),
    ),
    (
        "src/device/compute/dot_gemv.rs",
        "ON",
        "-",
        "-",
        Disposition::LeftGlobal("global enable latch"),
    ),
    // ---- device/compute/gemm_launchers.rs ----
    (
        "src/device/compute/gemm_launchers.rs",
        "F16_A",
        "-",
        "-",
        Disposition::LeftGlobal("f16 activation arm"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "V2_PROLOGUE",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "V3_PREFETCH",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "V2",
        "-",
        "-",
        Disposition::LeftGlobal("micro-variant switch"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "SCRATCH",
        "-",
        "-",
        Disposition::LeftGlobal("scratch cache bookkeeping"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "PROBE",
        "-",
        "-",
        Disposition::LeftGlobal("diagnostic probe"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "W4A4_DECODE",
        "GRIM_DECODE_W4A4",
        "format.decode_w4a4",
        Disposition::Converted,
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "SPECS",
        "-",
        "-",
        Disposition::LeftGlobal("spec table bookkeeping"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "WEIGHT_SOURCE_HASHES",
        "-",
        "-",
        Disposition::LeftGlobal("cache keying"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "CONVERTED",
        "-",
        "-",
        Disposition::LeftGlobal("graph bookkeeping"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "DECLINED_ONCE",
        "-",
        "-",
        Disposition::LeftGlobal("graph bookkeeping"),
    ),
    (
        "src/device/compute/gemm_launchers.rs",
        "CAPTURED_HEAD_GEMV_A",
        "-",
        "-",
        Disposition::LeftGlobal("graph bookkeeping"),
    ),
];

fn static_name(line: &str) -> Option<String> {
    if line.contains("'static") {
        return None;
    }
    let idx = line.find("static ")?;
    let rest = &line[idx + "static ".len()..];
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() || name == "OnceLock" {
        None
    } else {
        Some(name)
    }
}

fn discover() -> BTreeSet<(String, String)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut out = BTreeSet::new();
    for rel in FILES {
        let text =
            std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let mut pending: Option<String> = None;
        for line in text.lines() {
            if let Some(name) = static_name(line) {
                pending = Some(name);
            }
            if let Some(name) = pending.as_ref() {
                if line.contains("OnceLock") {
                    out.insert((rel.to_string(), name.clone()));
                    pending = None;
                }
            }
            if line.contains(';') {
                pending = None;
            }
        }
    }
    out
}

#[test]
fn every_once_lock_latch_is_classified() {
    let discovered = discover();
    let table: BTreeSet<(String, String)> = LATCHES
        .iter()
        .map(|r| (r.0.to_string(), r.1.to_string()))
        .collect();
    assert_eq!(table.len(), LATCHES.len(), "duplicate rows in LATCHES");
    let missing: Vec<_> = discovered.difference(&table).collect();
    let stale: Vec<_> = table.difference(&discovered).collect();
    assert!(
        missing.is_empty(),
        "unclassified OnceLock latches (add rows): {missing:#?}"
    );
    assert!(
        stale.is_empty(),
        "LATCHES rows not found in source (remove or fix): {stale:#?}"
    );
    eprintln!(
        "[small-m-latches] {} latches classified ({} converted, {} left global)",
        LATCHES.len(),
        LATCHES
            .iter()
            .filter(|r| matches!(r.4, Disposition::Converted))
            .count(),
        LATCHES
            .iter()
            .filter(|r| matches!(r.4, Disposition::LeftGlobal(_)))
            .count(),
    );
}
