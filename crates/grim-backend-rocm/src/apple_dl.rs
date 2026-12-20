//! Runtime `dlopen` lookup for ROCm/RCCL libraries on macOS.
//!
//! macOS has no link-time ROCm toolchain; the Apple build links `grim` without
//! `libamdhip64`/`librocblas`/`librccl`. The HIP entry points go through
//! `grim-hip-sys`'s `dynamic` bindings, and the rocBLAS/RCCL shims in this
//! crate resolve their symbols lazily through this helper, returning a
//! non-success status when the library is absent.

use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;

/// A lazily opened shared library addressed by candidate file names.
pub(crate) struct DlLib {
    names: &'static [&'static str],
    lib: OnceLock<Option<Library>>,
}

impl DlLib {
    pub(crate) const fn new(names: &'static [&'static str]) -> Self {
        Self {
            names,
            lib: OnceLock::new(),
        }
    }

    fn get(&self) -> Option<&Library> {
        self.lib
            .get_or_init(|| {
                let search_paths = ["ROCM_PATH", "HIP_PATH"]
                    .into_iter()
                    .filter_map(std::env::var_os)
                    .flat_map(|path| {
                        let path = PathBuf::from(path);
                        [path.join("lib"), path]
                    });
                for dir in search_paths {
                    for name in self.names {
                        // SAFETY: loading a shared library has no Rust-side
                        // preconditions; symbol safety is enforced per call.
                        if let Ok(lib) = unsafe { Library::new(dir.join(name)) } {
                            return Some(lib);
                        }
                    }
                }
                self.names
                    .iter()
                    .find_map(|name| unsafe { Library::new(name).ok() })
            })
            .as_ref()
    }

    /// Resolve a symbol to a copyable function pointer, if the library and
    /// symbol are both available.
    ///
    /// # Safety
    /// The caller must only invoke the returned pointer with the C ABI
    /// signature the symbol actually has.
    pub(crate) unsafe fn symbol<T: Copy>(&self, name: &[u8]) -> Option<T> {
        let lib = self.get()?;
        let symbol = unsafe { lib.get::<T>(name).ok()? };
        Some(*symbol)
    }
}
