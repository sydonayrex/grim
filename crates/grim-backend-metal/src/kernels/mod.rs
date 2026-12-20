//! Metal Shader kernel modules and dynamic assembly loader.

/// Unified MSL shader bundle combining all modular kernels.
pub fn load_unified_msl() -> &'static str {
    include_str!("../kernels.msl")
}
