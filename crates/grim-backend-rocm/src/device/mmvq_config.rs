//! Per-(arch, type) MMVQ launch geometry: warp count and MoE batch cap.

use crate::device::arch::is_rdna4;

/// Types whose dot product is a plain vector-vec_dot and therefore tolerate
/// 8 warps on RDNA4.
const RDNA4_EIGHT_WARP_TYPES: &[&str] = &[
    "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs",
];

/// 0 means "no MoE batch cap".
const MOE_BATCH_CAP: &[(&str, usize)] = &[
    ("iq1_s", 7),
    ("iq1_m", 7),
    ("q4_0", 7),
    ("q4_1", 7),
    ("q5_k", 5),
    ("q6_k", 5),
    ("iq4_xs", 5),
    ("mxfp4", 5),
    ("nvfp4", 5),
    ("q2_k", 4),
    ("q3_k", 4),
    ("q4_k", 4),
    ("q5_0", 4),
    ("q5_1", 4),
];

pub fn mmvq_nwarps(gcn_arch: &str, type_tag: &str) -> u32 {
    if is_rdna4(gcn_arch) && RDNA4_EIGHT_WARP_TYPES.contains(&type_tag) {
        8
    } else {
        1
    }
}

pub fn mmvq_max_batch(gcn_arch: &str, type_tag: &str) -> usize {
    if gcn_arch.is_empty() {
        return 0;
    }
    MOE_BATCH_CAP
        .iter()
        .find(|(t, _)| *t == type_tag)
        .map(|(_, c)| *c)
        .unwrap_or(0)
}
