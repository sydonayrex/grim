//! Policy-backed small-M dispatch decisions.
//!
//! These read the installed `SmallMPolicy` (thread-local handle) first and fall
//! back to the documented `GRIM_*` env vars. They are deliberately NOT latched:
//! tests can change them between calls and a per-model handle can override them
//! within one process.

fn env_truthy(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
        Err(_) => false,
    }
}

/// `(dot_disabled, use_legacy_dot2)` for the Q8_0 decode GEMV.
///
/// The policy's `format.dot4` wins when a handle is installed; otherwise the
/// historical `GRIM_DOT_GEMV` default (on) applies.
pub fn dot_gemv_cfg() -> (bool, bool) {
    let dot4 = grim_core::small_m::current_format_params()
        .map(|f| f.dot4)
        .unwrap_or_else(|| {
            !matches!(
                std::env::var("GRIM_DOT_GEMV").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
    (!dot4, env_truthy("GRIM_DOT_GEMV_LEGACY"))
}

/// Exact fused-dequant leg instead of Q8_1 dot4 (`GRIM_DECODE_EXACT_GEMV`).
pub fn exact_decode_gemv() -> bool {
    grim_core::small_m::current_format_params()
        .map(|f| f.exact_decode_gemv)
        .unwrap_or_else(|| env_truthy("GRIM_DECODE_EXACT_GEMV"))
}

fn env_disabled(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("0" | "false" | "off"))
}

/// Minimum m for the dual-row arm.
///
/// The policy's `format.rows_r2_min_m` wins when a handle is installed;
/// otherwise the ladder's own env var (default on) decides.
pub fn rows_r2_min_m(env_name: &str) -> usize {
    match grim_core::small_m::current_format_params() {
        Some(f) => f.rows_r2_min_m as usize,
        None if env_disabled(env_name) => usize::MAX,
        None => 2,
    }
}

/// Minimum m for the four-row arm. Policy `format.rows_r4_min_m` wins; the
/// ladder's env var (default on) means m >= 3 otherwise.
pub fn rows_r4_min_m(env_name: &str) -> usize {
    match grim_core::small_m::current_format_params() {
        Some(f) => f.rows_r4_min_m as usize,
        None if env_disabled(env_name) => usize::MAX,
        None => 3,
    }
}

/// Split-K arm toggles for small-M attention.
#[derive(Clone, Copy)]
pub enum SplitkArm {
    F16,
    Q81,
    Gqa,
}

/// Whether the split-K arm is enabled: policy first, then the arm's env flag.
pub fn attn_splitk(arm: SplitkArm) -> bool {
    if let Some(f) = grim_core::small_m::current_family_params() {
        return f.attn_splitk;
    }
    let name = match arm {
        SplitkArm::F16 => "GRIM_F16_ATTN_SPLITK",
        SplitkArm::Q81 => "GRIM_Q81_ATTN_SPLITK",
        SplitkArm::Gqa => "GRIM_GQA_SPLITK",
    };
    !env_disabled(name)
}

/// Resolved MTP window mode: policy first, then the env flags.
pub fn mtp_window_mode() -> grim_core::small_m::MtpWindowMode {
    use grim_core::small_m::MtpWindowMode as Mode;
    if let Some(f) = grim_core::small_m::current_family_params() {
        if f.mtp_window_mode != Mode::Auto {
            return f.mtp_window_mode;
        }
    }
    if env_truthy("GRIM_MTP_WINDOW_SHARED") {
        Mode::Shared
    } else if env_truthy("GRIM_MTP_WINDOW_MULTI") {
        Mode::Multi
    } else if env_truthy("GRIM_MTP_ROWWISE_BLOCK") {
        Mode::Rowwise
    } else {
        Mode::Auto
    }
}

/// Upper bound on the decode-attention split-K factor.
///
/// `get_or_alloc_splitk_scratch` (qkv_attention.rs) sizes the partial
/// out/max/sum buffers for this many splits, so a launcher must never run more.
pub const QSA_SPLITK_MAX: usize = 64;

/// Resolve a decode-attention launcher's split-K factor.
///
/// `GRIM_QSA_SPLITK` overrides the launcher's own `default`. Values above
/// [`QSA_SPLITK_MAX`] clamp to it (the scratch pool cannot hold more); unset,
/// non-numeric and 0 keep the default (a zero-split launch is invalid: the
/// kernels divide the KV range by `split_k` and the grid would be empty).
pub fn resolve_qsa_splitk(env: Option<&str>, default: usize) -> usize {
    match env.map(str::trim).and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if n >= 1 => n.min(QSA_SPLITK_MAX),
        _ => default,
    }
}

/// [`resolve_qsa_splitk`] reading `GRIM_QSA_SPLITK` from the process env.
pub fn qsa_splitk(default: usize) -> usize {
    resolve_qsa_splitk(std::env::var("GRIM_QSA_SPLITK").ok().as_deref(), default)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// T9: the split-K override accepts the 8/16/32/64 ladder, clamps anything
    /// above the 64-split scratch capacity, and never yields an invalid 0.
    #[test]
    fn qsa_splitk_env_resolves_and_clamps() {
        // Unset keeps each launcher's own default.
        assert_eq!(resolve_qsa_splitk(None, 64), 64);
        assert_eq!(resolve_qsa_splitk(None, 8), 8);
        // Every ladder value overrides every default.
        for v in ["8", "16", "32", "64"] {
            let want: usize = v.parse().unwrap();
            assert_eq!(resolve_qsa_splitk(Some(v), 64), want, "GRIM_QSA_SPLITK={v}");
            assert_eq!(resolve_qsa_splitk(Some(v), 8), want, "GRIM_QSA_SPLITK={v}");
        }
        // Above the scratch capacity (sized for 64 splits) clamps.
        assert_eq!(resolve_qsa_splitk(Some("65"), 64), QSA_SPLITK_MAX);
        assert_eq!(resolve_qsa_splitk(Some("128"), 8), QSA_SPLITK_MAX);
        assert_eq!(resolve_qsa_splitk(Some("1000000"), 64), QSA_SPLITK_MAX);
        // Invalid values keep the default: 0 would divide by zero in the
        // kernels and launch an empty grid.
        for bad in ["0", "", "junk", "-8", "8.5"] {
            assert_eq!(
                resolve_qsa_splitk(Some(bad), 16),
                16,
                "GRIM_QSA_SPLITK={bad:?}"
            );
        }
    }

    /// T9: the process-env reader is the path the launchers take.
    #[test]
    fn qsa_splitk_reads_process_env() {
        // SAFETY: no other test in this binary reads GRIM_QSA_SPLITK.
        unsafe { std::env::set_var("GRIM_QSA_SPLITK", "32") };
        assert_eq!(qsa_splitk(64), 32);
        unsafe { std::env::set_var("GRIM_QSA_SPLITK", "128") };
        assert_eq!(qsa_splitk(64), QSA_SPLITK_MAX);
        unsafe { std::env::remove_var("GRIM_QSA_SPLITK") };
        assert_eq!(qsa_splitk(64), 64);
    }
}
