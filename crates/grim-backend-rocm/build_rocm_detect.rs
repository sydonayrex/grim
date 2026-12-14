// Shared RCCL/ROCm lib-dir discovery.
//
// Single source of truth, `include!`-ed by both `build.rs` (build crate,
// no crate deps) and `src/rocm_detect.rs` (the lib, for unit tests).
// Keeping the pure logic here means the build script and the testable lib
// cannot drift — no duplicated knowledge (clean-code imperative 11).
//
// Priority order for locating `librccl.so*`:
//   1. `RCCL_PATH`            (RCCL-specific lib dir)
//   2. `ROCM_RCCL_PATH`      (alias)
//   3. `ROCM_PATH` + `/lib`
//   4. `/opt/rocm/lib`
//   5. `/usr/lib/rocm/lib`
//   6. workspace `.rocm-2/lib`, `.rocm-3/lib`, `.rocm-4/lib`
//
// Returns the first dir that actually contains `librccl.so`,
// `librccl.so.1`, or `librccl.so.1.0`.

use std::path::PathBuf;

const RCCL_SO_CANDIDATES: &[&str] = &[
    "librccl.so",
    "librccl.so.1",
    "librccl.so.1.0",
];

const HIP_SO_CANDIDATES: &[&str] = &[
    "libamdhip64.so",
    "libamdhip64.so.6",
    "libamdhip64.so.5",
    "libhiprtc.so",
    "libhiprtc.so.6",
    "libhiprtc.so.5",
    "librocblas.so",
    "librocblas.so.5",
    "librocblas.so.4",
    "librocblas.so.3",
];

/// Candidate ROCm lib-dir roots in priority order. `workspace_root` is the
/// cargo manifest dir's grandparent (crates/grim-backend-rocm -> workspace).
fn candidate_lib_dirs(workspace_root: &std::path::Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let push_env = |dirs: &mut Vec<PathBuf>, key: &str| {
        if let Ok(val) = std::env::var(key) {
            let p = PathBuf::from(val);
            if p.is_dir() {
                dirs.push(p);
            }
        }
    };
    push_env(&mut dirs, "HIP_PATH");
    push_env(&mut dirs, "RCCL_PATH");
    push_env(&mut dirs, "ROCM_RCCL_PATH");
    if let Ok(val) = std::env::var("ROCM_PATH") {
        let p = PathBuf::from(val).join("lib");
        if p.is_dir() {
            dirs.push(p);
        }
    }
    for fixed in [
        "/opt/rocm/lib",
        "/opt/rocm/core/lib",
        "/usr/lib/rocm/lib",
        "/usr/lib/rocm",
        "/usr/lib64",
    ] {
        let p = PathBuf::from(fixed);
        if p.is_dir() {
            dirs.push(p);
        }
    }
    for rocm_n in ["rocm-2", "rocm-3", "rocm-4"] {
        let p = workspace_root.join(rocm_n).join("lib");
        if p.is_dir() {
            dirs.push(p);
        }
    }
    dirs
}

/// Resolve directory containing `librccl.so*`, or `None` if RCCL not installed.
/// Contract: never panics, returns verified existing PathBuf.
pub fn resolve_rocm_lib_dir(workspace_root: &std::path::Path) -> Option<PathBuf> {
    for dir in candidate_lib_dirs(workspace_root) {
        for so in RCCL_SO_CANDIDATES {
            if dir.join(so).exists() {
                return Some(dir);
            }
        }
    }
    None
}

/// Resolve directory containing `libamdhip64.so*` or `librocblas.so*`, or `None` if absent.
/// Contract: used by build script to locate ROCm/HIP dynamic libraries safely.
pub fn resolve_hip_lib_dir(workspace_root: &std::path::Path) -> Option<PathBuf> {
    for dir in candidate_lib_dirs(workspace_root) {
        for so in HIP_SO_CANDIDATES {
            if dir.join(so).exists() {
                return Some(dir);
            }
        }
    }
    None
}

/// Candidate ROCm include-dir roots in priority order, mirroring the
/// lib-dir search in `candidate_lib_dirs`. HIPRTC (used by
/// `device::util::hiprtc_options_for_arch`) does NOT automatically scan
/// the ROCm include tree, so headers like `<rocwmma/rocwmma.hpp>` go
/// unfound unless we inject `-I<include_dir>` into the compile options.
fn candidate_include_dirs(workspace_root: &std::path::Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let push_env = |dirs: &mut Vec<PathBuf>, key: &str| {
        if let Ok(val) = std::env::var(key) {
            let p = PathBuf::from(val);
            if p.is_dir() {
                dirs.push(p);
            }
        }
    };
    push_env(&mut dirs, "ROCM_INCLUDE_PATH");
    push_env(&mut dirs, "ROCM_PATH");
    for fixed in [
        "/opt/rocm/include",
        "/opt/rocm/core/include",
        "/usr/include/rocm",
        "/usr/include",
    ] {
        let p = PathBuf::from(fixed);
        if p.is_dir() {
            dirs.push(p);
        }
    }
    for rocm_n in ["rocm-2", "rocm-3", "rocm-4"] {
        let p = workspace_root.join(rocm_n).join("include");
        if p.is_dir() {
            dirs.push(p);
        }
    }
    dirs
}

/// Resolve the ROCm include directory that contains the header search
/// root expected by HIPRTC JIT-compiled kernels (e.g. `rocwmma/rocwmma.hpp`).
/// Returns `None` if no candidate directory exists. Never panics.
pub fn resolve_rocm_include_dir(workspace_root: &std::path::Path) -> Option<PathBuf> {
    for dir in candidate_include_dirs(workspace_root) {
        // Prefer the `include` subdir under the ROCm prefix (the
        // canonical layout at /opt/rocm/include), but also accept a
        // direct path that already points at the headers.
        let candidates = if dir.file_name().and_then(|n| n.to_str()) == Some("include") {
            vec![dir.clone()]
        } else {
            vec![dir.join("include"), dir.clone()]
        };
        for candidate in candidates {
            // rocWMMA is the usual consumer, but the same search root is what
            // resolves `<hip/hip_runtime.h>` for standalone JIT units. Accept
            // it even when rocWMMA is not shipped (e.g. ROCm 7.x without the
            // rocwmma package, observed on a gfx1036 APU), otherwise HIPRTC
            // gets no `-I` at all and every standalone kernel that includes
            // the HIP runtime header fails to compile.
            if candidate.join("rocwmma").is_dir()
                || candidate.join("hip/hip_runtime.h").is_file()
            {
                return Some(candidate);
            }
        }
    }
    None
}
