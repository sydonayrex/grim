//! Compile-once, cache-to-disk `.hsaco` cache for compiled HIP kernels. [see: `(entry, gpu_target, toolchain, seahash(source))`, `hipModuleLoad`]

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::RwLock;
use std::time::SystemTime;

use grim_tensor::error::Result;

/// Cache key identifying a JIT compiled kernel by entry, GPU target, hardware fingerprint, and source hash.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JitCacheKey {
    /// Kernel entry point name.
    pub entry: String,
    /// GPU target architecture string (e.g., "gfx1036").
    pub gpu_target: String,
    /// Hardware feature fingerprint string.
    pub hardware_fingerprint: String,
    /// Hash of the complete kernel source code.
    pub source_hash: u64,
}

impl JitCacheKey {
    /// Create a new cache key snapshot from hardware spec and source hash.
    pub fn from_spec(
        entry: &str,
        gpu_target: &str,
        spec: &crate::device::hardware_spec::HardwareSpec,
        source_hash: u64,
    ) -> Self {
        let fingerprint = format!(
            "{}:{}:{}:{}:{}",
            spec.wavefront_size,
            spec.max_shared_mem_per_block,
            spec.cu_count,
            spec.multiprocessor_count,
            spec.max_threads_per_block,
        );
        JitCacheKey {
            entry: entry.to_string(),
            gpu_target: gpu_target.to_string(),
            hardware_fingerprint: fingerprint,
            source_hash,
        }
    }

    /// Format the cache key into a unique file prefix string.
    pub fn to_key_string(&self) -> String {
        format!(
            "grim_{}_{}_{}_{:016x}",
            self.entry, self.gpu_target, self.hardware_fingerprint, self.source_hash
        )
    }
}

/// Cache for compiled .hsaco kernels. The in-memory map also stores the (possibly C++-mangled)
/// *lowered* kernel name so `hipModuleGetFunction` can resolve kernels that hipRTC emits mangled (e.g.
#[derive(Debug)]
pub struct HsacoKernelCache {
    cache_dir: PathBuf,
    entries: RwLock<HashMap<String, (PathBuf, SystemTime, String)>>,
}

/// Resolve persistent HSACO cache directory so compiled GPU kernels survive reboots.
/// Precedence: `GRIM_HSACO_CACHE_DIR` -> `$XDG_CACHE_HOME/grim/hsaco_cache` ->
/// `$HOME/.cache/grim/hsaco_cache` -> `<tmp>/grim_hsaco_cache`.
pub(crate) fn default_hsaco_cache_dir() -> PathBuf {
    if let Ok(v) = std::env::var("GRIM_HSACO_CACHE_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("grim").join("hsaco_cache");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("grim")
                .join("hsaco_cache");
        }
    }
    std::env::temp_dir().join("grim_hsaco_cache")
}

/// Extract `(kernel_name, arch_suffix)` from a `grim_<kernel_name>_gfx...` cache key
/// so all `extern "C"` kernels compiled from the same monolithic TU share ONE `.hsaco`
/// per `(arch_suffix, toolchain, source_hash)` (~5 MB total, 1 compile instead of 100+).
fn split_shared_tu_key(key: &str) -> Option<(&str, &str)> {
    let rest = key.strip_prefix("grim_")?;
    let gfx_pos = rest.rfind("_gfx")?;
    let kname = &rest[..gfx_pos];
    let arch_suffix = &rest[gfx_pos + 1..];
    if kname.is_empty() || arch_suffix.is_empty() {
        return None;
    }
    Some((kname, arch_suffix))
}

impl HsacoKernelCache {
    pub fn new() -> Self {
        let cache_dir = default_hsaco_cache_dir();

        if !cache_dir.exists() {
            let _ = fs::create_dir_all(&cache_dir);
        }
        // Drop crash leftovers from interrupted compiles so the dir does not
        // accumulate orphaned `.tmp_*` blobs across runs.
        if let Ok(rd) = fs::read_dir(&cache_dir) {
            for entry in rd.flatten() {
                let name = entry.file_name();
                if name.to_string_lossy().starts_with(".tmp_") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }

        // NOTE: `entries` starts empty on purpose for the in-memory fast path,
        // but `get_cached_kernel` below ALSO consults the on-disk `.hsaco` +
        // `.lowered` sidecars, so second processes hit the cache without
        // recompiling. The lowered (possibly mangled) kernel name is persisted
        // in the sidecar at cache time for exactly this reason.
        let entries_lock = RwLock::new(HashMap::new());

        Self {
            cache_dir,
            entries: entries_lock,
        }
    }

    pub fn get_cached_kernel(&self, key: &str) -> Option<(PathBuf, String)> {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner());
        if let Some((path, _, lowered)) = entries.get(key) {
            if path.exists() {
                return Some((path.clone(), lowered.clone()));
            }
        }
        None
    }

    /// Cross-process lookup: reconstruct the exact on-disk filename from
    /// `(key, current toolchain, source_hash)` and, on a hit, validate the
    /// sidecar and populate the in-memory map. Returns `None` (→ caller
    /// recompiles) when the toolchain rotated, the source changed, or the
    /// sidecar is missing — never a stale binary.
    pub fn get_cached_kernel_hashed(
        &self,
        key: &str,
        source_hash: u64,
    ) -> Option<(PathBuf, String)> {
        if let Some(hit) = self.get_cached_kernel(key) {
            return Some(hit);
        }
        let tc = crate::device::jit_cache::toolchain_fingerprint();
        // Fast path: shared monolithic TU `.hsaco` per `(arch_suffix, toolchain, source_hash)`.
        // All `extern "C"` kernels in the same TU live inside the single compiled code object.
        if let Some((kname, arch_suffix)) = split_shared_tu_key(key) {
            let shared_path = self
                .cache_dir
                .join(format!("tu_{arch_suffix}_{tc}_{source_hash:016x}.hsaco"));
            if let Ok(meta) = fs::metadata(&shared_path) {
                if meta.len() > 0 {
                    let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                    self.entries
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            key.to_string(),
                            (shared_path.clone(), modified, kname.to_string()),
                        );
                    return Some((shared_path, kname.to_string()));
                }
            }
        }
        let stem = format!("{}_{}_{:016x}", key, tc, source_hash);
        let cache_path = self.cache_dir.join(format!("{stem}.hsaco"));
        let sidecar = self.cache_dir.join(format!("{stem}.lowered"));
        let bytes = fs::read(&cache_path).ok()?;
        if bytes.is_empty() {
            return None;
        }
        let lowered = fs::read_to_string(&sidecar).ok()?;
        let lowered = lowered.trim().to_string();
        if lowered.is_empty() {
            return None;
        }
        let modified = fs::metadata(&cache_path).and_then(|m| m.modified()).ok()?;
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                key.to_string(),
                (cache_path.clone(), modified, lowered.clone()),
            );
        Some((cache_path, lowered))
    }

    pub fn cache_kernel(
        &self,
        key: &str,
        source: &str,
        compiled: &[u8],
        lowered_name: &str,
    ) -> Result<PathBuf> {
        let hash = seahash::hash(source.as_bytes());
        let tc = crate::device::jit_cache::toolchain_fingerprint();
        // Share ONE `.hsaco` per `(arch_suffix, toolchain, source_hash)` for `grim_*_gfx*` keys.
        let cache_path = if let Some((_kname, arch_suffix)) = split_shared_tu_key(key) {
            self.cache_dir
                .join(format!("tu_{arch_suffix}_{tc}_{hash:016x}.hsaco"))
        } else {
            self.cache_dir
                .join(format!("{}_{}_{:016x}.hsaco", key, tc, hash))
        };

        let _ = fs::create_dir_all(&self.cache_dir);
        let tmp_path = self.cache_dir.join(format!(
            ".tmp_{}_{:016x}_{}_{:x}",
            key,
            hash,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::write(&tmp_path, compiled)?;
        // `rename` atomically replaces an old entry.
        // This matters after a failed or stale compile: a successful HIPRTC result must not be.
        fs::rename(&tmp_path, &cache_path)?;

        // Persist the lowered entry name alongside the code object so later
        // processes can use the cache without recompiling to discover it.
        // A crash between the two writes leaves an hsaco without a sidecar,
        // which lookups treat as a miss (self-healing recompile).
        let sidecar_tmp = self.cache_dir.join(format!(
            ".tmp_lowered_{}_{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        if fs::write(&sidecar_tmp, lowered_name).is_ok() {
            let sidecar = cache_path.with_extension("lowered");
            let _ = fs::rename(&sidecar_tmp, &sidecar);
        }

        let metadata = fs::metadata(&cache_path)?;
        let modified = metadata.modified()?;
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                key.to_string(),
                (cache_path.clone(), modified, lowered_name.to_string()),
            );

        Ok(cache_path)
    }

    pub fn invalidate(&self, key: &str) {
        if let Some((path, _, _)) = self
            .entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key)
        {
            let _ = fs::remove_file(path.with_extension("lowered"));
            let _ = fs::remove_file(path);
        }
    }
}

impl Default for HsacoKernelCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::hardware_spec::HardwareSpec;
    use crate::peer_access::{LinkType, P2PTopology};

    fn make_spec(
        gcn_arch: &str,
        wavefront_size: u32,
        max_shared_mem: u32,
        max_threads_per_block: u32,
        cu_count: u32,
    ) -> HardwareSpec {
        HardwareSpec {
            gcn_arch: gcn_arch.to_string(),
            wavefront_size,
            max_shared_mem_per_block: max_shared_mem,
            max_threads_per_block,
            cu_count,
            multiprocessor_count: cu_count,
            mem_bandwidth_gb_s: 500.0,
            peak_flops_fp16: 8.0e12,
            p2p_topology: P2PTopology {
                device_count: 1,
                links: vec![vec![LinkType::NoLink]],
            },
        }
    }

    #[test]
    fn jit_cache_key_from_spec_produces_key_string() {
        let spec = make_spec("gfx1036", 64, 65536, 1024, 64);
        let key = JitCacheKey::from_spec("grim_decode_gemm_f16", "gfx1036", &spec, 0xabcd1234u64);
        let s = key.to_key_string();
        assert!(
            !s.is_empty(),
            "JitCacheKey::to_key_string should produce non-empty string"
        );
        assert!(
            s.contains("grim_decode_gemm_f16"),
            "key string should contain kernel name"
        );
        assert!(s.contains("gfx1036"), "key string should contain arch");
    }

    #[test]
    fn jit_cache_key_roundtrip_via_string() {
        let spec = make_spec("gfx90a", 64, 65536, 1024, 64);
        let key =
            JitCacheKey::from_spec("grim_qkv_attention", "gfx90a", &spec, 0x1234567890abcdefu64);
        let _s = key.to_key_string();
        let key2 =
            JitCacheKey::from_spec("grim_qkv_attention", "gfx90a", &spec, 0x1234567890abcdefu64);
        assert_eq!(
            key.to_key_string(),
            key2.to_key_string(),
            "same spec  ->  same key string (cache coherence)"
        );
    }

    #[test]
    fn hsaco_kernel_cache_insert_and_get() {
        let cache = HsacoKernelCache::new();
        let key = "test_key_1";
        let _path = std::path::PathBuf::from("/tmp/test_kernel.ptx");
        let src = "kernel void test() {}";
        cache
            .cache_kernel(key, src, &[0u8; 8], "test_kernel")
            .expect("cache_kernel should succeed");
        let got = cache.get_cached_kernel(key);
        assert!(
            got.is_some(),
            "get_cached_kernel should return Some after insert"
        );
        let (got_path, got_lowered) = got.unwrap();
        assert_eq!(got_lowered, "test_kernel");
        assert!(got_path.exists());
    }

    #[test]
    fn hsaco_kernel_cache_replaces_an_existing_code_object() {
        let cache = HsacoKernelCache::new();
        let key = format!(
            "replace_existing_code_object_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let source = "kernel void test() {}";

        let path = cache
            .cache_kernel(&key, source, b"old code object", "test_kernel")
            .expect("initial code object should be cached");
        cache
            .cache_kernel(&key, source, b"fresh code object", "test_kernel")
            .expect("fresh code object should replace the old one");

        assert_eq!(
            fs::read(&path).expect("cached code object should be readable"),
            b"fresh code object"
        );
        let _ = fs::remove_file(path);
    }

    #[test]
    fn hsaco_kernel_cache_invalidate_removes_entry() {
        let cache = HsacoKernelCache::new();
        let key = "test_key_2";
        cache
            .cache_kernel(key, "src", &[0u8; 8], "test_kernel")
            .unwrap();
        assert!(cache.get_cached_kernel(key).is_some());
        cache.invalidate(key);
        assert!(
            cache.get_cached_kernel(key).is_none(),
            "invalidated key should no longer be found"
        );
    }

    #[test]
    fn hsaco_kernel_cache_covers_empty_get() {
        let cache = HsacoKernelCache::new();
        assert!(cache.get_cached_kernel("nonexistent").is_none());
    }

    #[test]
    fn hsaco_kernel_cache_hashed_lookup_hits_disk_across_instances() {
        // Simulate two processes sharing one cache dir: the writer drops
        // (its in-memory map dies with it); a fresh reader with an empty map
        // must still hit via the on-disk sidecar. This is the W1 cold-start
        // contract — without it every process recompiles every kernel.
        let dir = std::env::temp_dir().join(format!("grim_hsaco_xproc_{}", std::process::id()));
        let prev = std::env::var("GRIM_HSACO_CACHE_DIR").ok();
        unsafe {
            std::env::set_var("GRIM_HSACO_CACHE_DIR", &dir);
        }
        let key = "xproc_test_kernel";
        let src = "kernel void xproc_test() {}";
        let hash = seahash::hash(src.as_bytes());
        {
            let writer = HsacoKernelCache::new();
            writer
                .cache_kernel(key, src, b"xproc bytes", "xproc_test")
                .unwrap();
            assert!(writer.get_cached_kernel_hashed(key, hash).is_some());
        }
        {
            let reader = HsacoKernelCache::new();
            assert!(
                reader.get_cached_kernel(key).is_none(),
                "memory map must start empty (fresh process)"
            );
            let got = reader.get_cached_kernel_hashed(key, hash);
            assert!(
                got.is_some(),
                "disk sidecar lookup must hit across instances"
            );
            assert_eq!(got.unwrap().1, "xproc_test");
        }
        {
            // Stale-source safety: a different source hash must miss even
            // when a file exists for the key.
            let reader = HsacoKernelCache::new();
            assert!(
                reader
                    .get_cached_kernel_hashed(key, hash.wrapping_add(1))
                    .is_none(),
                "wrong source hash must miss"
            );
        }
        match prev {
            Some(v) => unsafe {
                std::env::set_var("GRIM_HSACO_CACHE_DIR", v);
            },
            None => unsafe {
                std::env::remove_var("GRIM_HSACO_CACHE_DIR");
            },
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
