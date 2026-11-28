//! Cache key primitives for CPU kernel autotuning and specialized routine lookup.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::hardware_spec::CpuHardwareSpec;

/// The SIMD tier a kernel entry point resolves to on this host.
///
/// The CPU analogue of ROCm's `GemvVariant` / `GemmTileConfig` selection: the
/// backends differ in *what* is selected (a compiled-in tier versus a JIT'd
/// kernel or a hipBLASLt solution index) but not in the shape of the decision —
/// a key derived from (entry, ISA, hardware fingerprint, source hash) → a variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuKernelTier {
    /// Portable scalar floor. Always correct, never the fast path.
    Scalar,
    /// x86-64 AVX2 + FMA.
    Avx2,
    /// x86-64 AVX-512 with VNNI (int8 dot) and BF16.
    Avx512Vnni,
    /// aarch64 NEON (baseline on that target).
    Neon,
}

impl CpuKernelTier {
    /// Resolve the tier for `spec` from the ISA features it reports.
    ///
    /// Deterministic and side-effect free, so a cache hit and a fresh probe
    /// always agree — that invariant is what makes memoisation safe.
    pub fn for_spec(spec: &CpuHardwareSpec) -> Self {
        let has = |want: &str| spec.isa_features.iter().any(|f| f == want);
        if has("avx512vnni") || has("avx512bf16") {
            return CpuKernelTier::Avx512Vnni;
        }
        if has("avx2") {
            return CpuKernelTier::Avx2;
        }
        if has("neon") {
            return CpuKernelTier::Neon;
        }
        CpuKernelTier::Scalar
    }
}

/// Memoised `(CpuCacheKey → CpuKernelTier)` decisions for one device.
///
/// The expensive part of a dispatch decision is deriving the key (an ISA string
/// plus a hardware fingerprint) and matching it against the host; the tier
/// resolution itself is a few comparisons. Caching therefore buys a stable
/// decision per (entry, host) pair and, more importantly, gives the perf gate a
/// single place to read the effective configuration from.
#[derive(Debug, Default)]
pub struct DispatchCache {
    entries: Mutex<HashMap<CpuCacheKey, CpuKernelTier>>,
}

impl DispatchCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolve (and memoise) the tier for `entry` on the current host.
    pub fn resolve(&self, entry: &str, spec: &CpuHardwareSpec, source_hash: u64) -> CpuKernelTier {
        let key = CpuCacheKey::from_spec(entry, spec, source_hash);
        if let Ok(guard) = self.entries.lock() {
            if let Some(&tier) = guard.get(&key) {
                return tier;
            }
        }
        let tier = CpuKernelTier::for_spec(spec);
        if let Ok(mut guard) = self.entries.lock() {
            guard.insert(key, tier);
        }
        tier
    }

    /// The memoised tier for `entry`, if it has been resolved on this host.
    pub fn get(
        &self,
        entry: &str,
        spec: &CpuHardwareSpec,
        source_hash: u64,
    ) -> Option<CpuKernelTier> {
        let key = CpuCacheKey::from_spec(entry, spec, source_hash);
        self.entries.lock().ok()?.get(&key).copied()
    }

    /// Number of memoised decisions. Used by the gate to prove a second resolve
    /// is a hit rather than a recompute.
    pub fn len(&self) -> usize {
        self.entries.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.clear();
        }
    }
}

/// Cache key uniquely identifying a CPU kernel primitive dispatch by entry name,
/// target ISA, hardware fingerprint, and source specification hash.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CpuCacheKey {
    /// Primitive or kernel entry point name.
    pub entry: String,
    /// Target ISA string (e.g., "x86_64-avx2").
    pub isa_target: String,
    /// Hardware feature fingerprint string.
    pub hardware_fingerprint: String,
    /// Hash of the primitive specification or kernel source.
    pub source_hash: u64,
}

impl CpuCacheKey {
    /// Construct a `CpuCacheKey` snapshot from a primitive entry name, hardware spec, and source hash.
    pub fn from_spec(entry: &str, spec: &CpuHardwareSpec, source_hash: u64) -> Self {
        let isa = if !spec.isa_features.is_empty() {
            format!("{}-{}", spec.arch, spec.isa_features.join("+"))
        } else {
            spec.arch.clone()
        };

        CpuCacheKey {
            entry: entry.to_string(),
            isa_target: isa,
            hardware_fingerprint: spec.fingerprint_string(),
            source_hash,
        }
    }

    /// Format the cache key into a unique string prefix.
    pub fn to_key_string(&self) -> String {
        format!(
            "grim_cpu_{}_{}_{}_{:016x}",
            self.entry, self.isa_target, self.hardware_fingerprint, self.source_hash
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_with(features: &[&str]) -> CpuHardwareSpec {
        let mut spec = CpuHardwareSpec::probe();
        spec.isa_features = features.iter().map(|f| f.to_string()).collect();
        spec
    }

    #[test]
    fn tier_follows_the_isas_reported() {
        assert_eq!(
            CpuKernelTier::for_spec(&spec_with(&["sse2", "avx2", "fma"])),
            CpuKernelTier::Avx2
        );
        assert_eq!(
            CpuKernelTier::for_spec(&spec_with(&["avx512f", "avx512vnni"])),
            CpuKernelTier::Avx512Vnni
        );
        assert_eq!(
            CpuKernelTier::for_spec(&spec_with(&["neon"])),
            CpuKernelTier::Neon
        );
        assert_eq!(
            CpuKernelTier::for_spec(&spec_with(&["sse2"])),
            CpuKernelTier::Scalar
        );
    }

    #[test]
    fn a_second_resolve_is_a_cache_hit_not_a_recompute() {
        let cache = DispatchCache::new();
        let spec = spec_with(&["avx2"]);
        assert!(cache.is_empty());
        let first = cache.resolve("matmul", &spec, 7);
        assert_eq!(cache.len(), 1);
        let second = cache.resolve("matmul", &spec, 7);
        assert_eq!(first, second);
        assert_eq!(cache.len(), 1, "a repeat resolve must not add an entry");
        assert_eq!(cache.get("matmul", &spec, 7), Some(first));
    }

    #[test]
    fn a_different_source_hash_is_a_different_entry() {
        let cache = DispatchCache::new();
        let spec = spec_with(&["avx2"]);
        cache.resolve("matmul", &spec, 1);
        cache.resolve("matmul", &spec, 2);
        assert_eq!(cache.len(), 2, "source hash is part of the key");
    }

    #[test]
    fn a_different_host_is_a_different_entry() {
        let cache = DispatchCache::new();
        cache.resolve("matmul", &spec_with(&["avx2"]), 1);
        cache.resolve("matmul", &spec_with(&["avx512vnni"]), 1);
        assert_eq!(
            cache.len(),
            2,
            "the hardware fingerprint is part of the key"
        );
    }

    #[test]
    fn clear_empties_the_cache() {
        let cache = DispatchCache::new();
        let spec = spec_with(&["avx2"]);
        cache.resolve("matmul", &spec, 1);
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn cache_key_from_spec() {
        let spec = CpuHardwareSpec::probe();
        let key = CpuCacheKey::from_spec("quantized_matmul", &spec, 0x123456789abcdef0);
        let s = key.to_key_string();
        assert!(s.contains("quantized_matmul"));
        assert!(s.contains("grim_cpu_"));
    }
}
