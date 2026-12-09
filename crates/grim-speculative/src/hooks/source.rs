//! Draft-source seam for the suffix gate in `decode_native_mtp`.

use crate::draft_policy::{DraftSource, VerifyCost};

/// Which draft source to try on this step.
///
/// Task 0 body = the pre-seam gate: suffix only when there is no pending MTP
/// draft and the step is greedy. Lane F replaces the body with the E[tokens]/ms
/// arbitration (`GRIM_SPEC_ARBITRATE=1`).
pub fn pick(pending_mtp_draft: bool, greedy: bool, _cost: &VerifyCost) -> DraftSource {
    if !pending_mtp_draft && greedy {
        DraftSource::Suffix
    } else {
        DraftSource::Mtp
    }
}
