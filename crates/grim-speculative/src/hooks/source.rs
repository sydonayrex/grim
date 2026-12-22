//! Draft-source seam for the suffix gate in `decode_native_mtp`.

use crate::draft_policy::{DraftSource, VerifyCost, choose_source};

/// Conservative priors used when the seam has no live telemetry: the wrapper
/// passes only draft availability, greediness and (today) a default cost model.
const DEFAULT_MTP_ACCEPT: f32 = 0.5;
const DEFAULT_SUFFIX_MATCH: usize = 4;

/// `GRIM_SPEC_ARBITRATE=1` turns the E[tokens]/ms arbitration on (default OFF).
fn arbitration_enabled() -> bool {
    std::env::var("GRIM_SPEC_ARBITRATE").ok().as_deref() == Some("1")
}

/// Which draft source to try on this step.
///
/// Default (flag unset) = the pre-seam gate: suffix only when there is no
/// pending MTP draft and the step is greedy. With `GRIM_SPEC_ARBITRATE=1` the
/// E[tokens]/ms margin decides instead; with the default cost model the
/// decision reduces to the legacy gate exactly.
pub fn pick(pending_mtp_draft: bool, greedy: bool, cost: &VerifyCost) -> DraftSource {
    if !greedy {
        // Suffix drafts have no draft-head logits: greedy-only.
        return DraftSource::Mtp;
    }
    if crate::suffix_drafter::wide_suffix_enabled() {
        // v1 rule: let the wide-suffix matcher inspect every greedy step so a
        // qualifying match (match_len >= 10, continuation >= 16) always wins.
        return DraftSource::Suffix;
    }
    if !arbitration_enabled() {
        return if pending_mtp_draft {
            DraftSource::Mtp
        } else {
            DraftSource::Suffix
        };
    }
    let suffix_match = if pending_mtp_draft {
        0
    } else {
        DEFAULT_SUFFIX_MATCH
    };
    match choose_source(DEFAULT_MTP_ACCEPT, suffix_match, cost) {
        DraftSource::Suffix => DraftSource::Suffix,
        // A pending MTP draft still runs after this seam (the wrapper verifies
        // it regardless), so report Mtp rather than a None we cannot enforce.
        DraftSource::None if pending_mtp_draft => DraftSource::Mtp,
        other => other,
    }
}
