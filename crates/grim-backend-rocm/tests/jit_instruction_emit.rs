//! T1 integration: assert grim's **JIT-compiled** aggregate actually emits the
//! native FP8 dot instruction on gfx12.
//!
//! # Why this is not a source-level test
//!
//! `builtin_name_oracle_tests` proves clang *knows* the builtin and that
//! `dot_gemv.rs` *names* it. Neither proves the compiled kernel uses it: the
//! `__has_builtin` guard is evaluated per translation-unit inside hiprtc, and a
//! guard that resolves false in the JIT's compile options produces a kernel that
//! is correct but ~an order of magnitude slower, with no error anywhere. The
//! only way to close that gap is to read the instruction stream hiprtc emits.
//!
//! This is the test that would have caught the `fdot4` typo at the point it
//! mattered, rather than a compile-probe on an unrelated TU.
//!
//! Requires a GPU and is `#[ignore]`d per `tests/README.md`:
//! ```sh
//! GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 \
//!   cargo test -p grim-backend-rocm --test jit_instruction_emit -- --ignored --nocapture
//! ```

use grim_backend_rocm::device::helpers::jit_compile_hsaco;
use grim_backend_rocm::device::util::{gpu_test_enabled, gpu_test_lock};

/// Must be a kernel symbol present in the aggregate: `jit_compile_hsaco`
/// passes this to `hiprtcAddNameExpression`, not as a program name.
const ENTRY: &str = "grim_dot4_fp8_gemv";

/// The instruction the fixed `grim_fdot4_fp8` must lower to.
const WANTED: &str = "v_dot4_f32_fp8_fp8";

/// WS-D: the WhiteRaven kernel must lower to the FP8 WMMA instruction. Its two
/// `mma_sync` calls (one per N tile) are the only two sites in the aggregate;
/// every other WMMA in there is FP16 or BF16 and belongs to `wmma_gemm.rs`.
const WANTED_WMMA: &str = "v_wmma_f32_16x16x16_fp8_fp8";

#[test]
#[ignore = "needs a gfx12 device + hiprtc; see module doc"]
fn jit_aggregate_emits_native_fp8_dot() {
    if !gpu_test_enabled() {
        eprintln!("skip: GRIM_GPU_TEST not set");
        return;
    }
    let _guard = gpu_test_lock();

    // Build the same aggregate the runtime JIT builds, so the guard is resolved
    // under the real hiprtc option set (`hiprtc_options_for_arch`).
    let src = grim_backend_rocm::kernels::source_asm::compute_kernel_source();
    assert!(
        src.contains("__builtin_amdgcn_dot4_f32_fp8_fp8"),
        "aggregate lost the dot4 builtin before reaching hiprtc"
    );

    let arch = "gfx1201";
    // A JIT failure is a real failure, not a skip: this aggregate is what ships.
    // (jit_compile_hsaco returns the hiprtc log only on success.)
    let (code, _hiprtc_log) = jit_compile_hsaco(&src, ENTRY, arch)
        .unwrap_or_else(|e| panic!("hiprtc failed for {arch}: {e}"));

    assert!(
        !code.is_empty(),
        "hiprtc returned an empty code object for {arch}"
    );

    // Dump the code object for llvm-objdump. hipCodeObject is a raw ELF-ish
    // bundle; objdump reads it directly.
    let path = std::env::temp_dir().join(format!("grim-agg-{arch}-{}.hsaco", std::process::id()));
    std::fs::write(&path, &code).expect("write code object");
    eprintln!("code object: {} ({} bytes)", path.display(), code.len());

    let objdump = [
        "/opt/rocm/lib/llvm/bin/llvm-objdump",
        "/usr/bin/llvm-objdump",
    ]
    .iter()
    .find(|p| std::path::Path::new(p).exists())
    .map(|p| p.to_string());

    let Some(objdump) = objdump else {
        eprintln!(
            "skip: no llvm-objdump; code object left at {}",
            path.display()
        );
        return;
    };

    let out = std::process::Command::new(&objdump)
        .args(["-d", &format!("--mcpu={arch}"), path.to_str().unwrap()])
        .output()
        .expect("run llvm-objdump");
    let disasm = String::from_utf8_lossy(&out.stdout).into_owned();

    let hits = disasm.matches(WANTED).count();
    eprintln!("{WANTED} occurrences: {hits}");

    // WS-D: WhiteRaven must be real, not an FP16 WMMA wearing the FP8 name.
    let wmma_hits = disasm.matches(WANTED_WMMA).count();
    eprintln!("{WANTED_WMMA} occurrences: {wmma_hits}");
    assert!(
        wmma_hits > 0,
        "JIT-compiled aggregate contains no {WANTED_WMMA}. grim_wmma_gemm_fp8_e4m3 \
         (the WhiteRaven kernel) is not lowering its float8_t fragments to the \
         hardware instruction - check that rocWMMA's FP8 fragment path is \
         selected and not silently falling back."
    );

    assert!(
        hits > 0,
        "JIT-compiled aggregate contains no {WANTED}. The __has_builtin guard in \
         grim_fdot4_fp8 resolved false under hiprtc, so grim_dot4_fp8_gemv is \
         running its scalar powf-based decode instead of the hardware \
         instruction. Disassembly at {}",
        path.display()
    );
}

/// CPU-only: the W4A4 dot8 kernels must compile on both dot8 families —
/// RDNA2 via the udot8 decomposition, gfx12 via native sudot8. The dot8 block
/// depends on shared_device_fns, charon's IQ grids and iq_gemm's grids, so use
/// the same ordering as source_asm.rs.
#[test]
fn jit_w4a4_dot8_compiles_for_rdna2_and_rdna4() {
    let mut src = String::new();
    src.push_str(grim_backend_rocm::kernels::shared_device_fns::KERNEL_SOURCE);
    src.push_str(grim_backend_rocm::kernels::charon::KERNEL_SOURCE);
    src.push_str(grim_backend_rocm::kernels::iq_gemm::KERNEL_SOURCE);
    src.push_str(grim_backend_rocm::kernels::dot_gemv::KERNEL_SOURCE);
    assert!(
        src.contains("void grim_dot8_w4a4_gemv("),
        "dot8 kernel missing from translation unit"
    );

    for arch in ["gfx1036", "gfx1201"] {
        let (code, lowered) = jit_compile_hsaco(&src, "grim_dot8_w4a4_gemv", arch)
            .unwrap_or_else(|e| panic!("hiprtc failed for {arch}: {e}"));
        assert!(!code.is_empty(), "empty code object for {arch}");
        eprintln!(
            "[dot8] {arch}: {} bytes, lowered name {lowered}",
            code.len()
        );
    }
}
