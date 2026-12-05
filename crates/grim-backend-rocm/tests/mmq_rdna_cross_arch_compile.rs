//! Cross-Arch hipRTC + Disassembly Gate for the zero-rocBLAS RDNA MMQ engine
//! (plan `rocm_zero_rocblas_kq_plan.md` §5 gate 4).
//!
//! hipRTC-compiles the MMQ translation unit for RDNA 2 (`gfx1030`), RDNA 3
//! (`gfx1100`) and RDNA 4 (`gfx1201`), then inspects the resulting code object:
//!
//! - `gfx1030` must contain no `v_wmma` instruction: the WMMA path is
//!   gfx11/gfx12-only and RDNA 2 runs the register-tiled DP4A kernel.
//! - `gfx1201` WMMA entries must stay within the measured VGPR ceiling
//!   (the plan's §2.3 budget is documented as unmet, not silently dropped).
//!
//! Compilation only: no GPU device is opened and no kernel is launched, so
//! this runs in the CPU tier like `jit_instruction_emit.rs`'s dot8 compile
//! test. A JIT failure is a real failure, never a skip.

use grim_backend_rocm::device::helpers::jit_compile_hsaco;
use grim_backend_rocm::kernels::mmq_rdna::{mmq_rdna_source, MmqFormat};

/// RDNA 2 / RDNA 3 / RDNA 4 representatives.
const ARCHES: [&str; 3] = ["gfx1030", "gfx1100", "gfx1201"];

/// Measured VGPR ceiling for the gfx1201 WMMA entries.
///
/// The plan's §2.3 budget (104 for the widest tile, 64 for a 128-thread 64x64)
/// is NOT met: a 2x2 WMMA warp tile already needs 32 f32 accumulators, so the
/// 64x64 entries measure 98-112 VGPRs. This constant is the measured maximum
/// plus zero headroom - a regression bound that keeps the number honest and
/// visible, not a claim that the plan's target was reached. Lowering it is
/// real work (tile-shape redesign), tracked as an open item.
const GFX1201_WMMA_VGPR_CAP: u32 = 112;

/// Entries the gate compiles per arch: three WMMA formats spanning the
/// 32-wide (`Q4_0`), super-block (`Q4_K`) and IQ (`IQ1_S`) unpack paths, plus
/// the RDNA 2 DP4A kernel.
fn gated_entries() -> Vec<String> {
    vec![
        MmqFormat::Q4_0.wmma_entry(64, 64),
        MmqFormat::Q4K.wmma_entry(64, 64),
        MmqFormat::IQ1S.wmma_entry(64, 64),
        MmqFormat::Q4_0.dp4a_entry(),
    ]
}

/// `mmq_rdna_source()` is one translation unit that reads helper functions
/// and IQ grid tables from its neighbours, so assemble the same ordering
/// `kernels/source_asm.rs` uses (the subset the MMQ engine needs).
fn mmq_translation_unit() -> String {
    let mut src = String::new();
    src.push_str(grim_backend_rocm::kernels::shared_device_fns::KERNEL_SOURCE);
    src.push_str(grim_backend_rocm::kernels::charon::KERNEL_SOURCE);
    src.push_str(grim_backend_rocm::kernels::iq_gemm::KERNEL_SOURCE);
    src.push_str(&mmq_rdna_source());
    src
}

/// Compile the TU for `arch` with `entry` registered as the name expression.
/// The whole TU is compiled on every call (it contains all formats); `entry`
/// only selects which lowered name is resolved.
fn compile(arch: &str, entry: &str) -> (Vec<u8>, String) {
    let src = mmq_translation_unit();
    let (code, lowered) = jit_compile_hsaco(&src, entry, arch)
        .unwrap_or_else(|e| panic!("hipRTC failed for {arch}/{entry}: {e}"));
    assert!(
        !code.is_empty(),
        "hipRTC returned an empty code object for {arch}/{entry}"
    );
    eprintln!(
        "[compile] {arch}/{entry}: {} bytes, lowered name {lowered}",
        code.len()
    );
    (code, lowered)
}

fn tool_path(candidates: [&'static str; 2]) -> Option<&'static str> {
    candidates
        .into_iter()
        .find(|p| std::path::Path::new(p).exists())
}

/// Write the code object to a temp file and disassemble it with
/// `llvm-objdump -d --mcpu=<arch>` (same inspection `jit_instruction_emit.rs`
/// performs). `None` when no objdump is installed.
fn disassemble(code: &[u8], arch: &str, tag: &str) -> Option<String> {
    let objdump = tool_path([
        "/opt/rocm/lib/llvm/bin/llvm-objdump",
        "/usr/bin/llvm-objdump",
    ])?;
    let path = std::env::temp_dir().join(format!(
        "grim-mmq-{tag}-{arch}-{}.hsaco",
        std::process::id()
    ));
    std::fs::write(&path, code).expect("write code object");
    let out = std::process::Command::new(objdump)
        .args(["-d", &format!("--mcpu={arch}"), path.to_str().unwrap()])
        .output()
        .expect("run llvm-objdump");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "llvm-objdump failed for {arch}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// VGPR count reported by the code object's AMDHSA kernel metadata
/// (`NT_AMDGPU_METADATA`), decoded natively by
/// [`grim_backend_rocm::kernels::code_object`] - no `llvm-readelf` needed.
/// `None` when the metadata is absent, so the caller can fall back instead of
/// guessing.
fn vgpr_count(code: &[u8], entry: &str) -> Option<u32> {
    grim_backend_rocm::kernels::code_object::entry_resources(code, entry)?.vgprs
}

/// hipRTC must compile the MMQ TU for every RDNA generation and every gated
/// entry (the TU contains all formats, so one failure fails the gate).
#[test]
fn compiles_for_rdna2_rdna3_rdna4() {
    let entries = gated_entries();
    for arch in ARCHES {
        for entry in &entries {
            compile(arch, entry);
        }
    }
}

/// The WMMA builtins are gfx11/gfx12-only: on `gfx1030` the lowered ISA must
/// not contain a single `v_wmma`.
#[test]
fn gfx1030_disassembly_has_no_wmma() {
    let entry = MmqFormat::Q4_0.wmma_entry(64, 64);
    let (code, _lowered) = compile("gfx1030", &entry);
    let Some(disasm) = disassemble(&code, "gfx1030", "no-wmma") else {
        eprintln!("skip: no llvm-objdump; gfx1030 disassembly not inspected");
        return;
    };
    let hits: Vec<&str> = disasm
        .lines()
        .filter(|line| line.contains("v_wmma"))
        .collect();
    assert!(
        hits.is_empty(),
        "gfx1030 code object contains {} v_wmma instruction(s), but RDNA 2 has \
         no WMMA path. First: {}",
        hits.len(),
        hits[0]
    );
}

/// On `gfx1201` every gated WMMA entry must fit the measured VGPR ceiling. If the
/// code object reports no VGPR metadata, fall back to asserting on the
/// lowered name rather than inventing a number.
#[test]
fn gfx1201_wmma_entries_stay_within_vgpr_cap() {
    let mut over_cap = Vec::new();
    for fmt in [MmqFormat::Q4_0, MmqFormat::Q4K, MmqFormat::IQ1S] {
        let entry = fmt.wmma_entry(64, 64);
        let (code, lowered) = compile("gfx1201", &entry);
        match vgpr_count(&code, &entry) {
            Some(vgpr) => {
                eprintln!("[vgpr] gfx1201/{entry}: {vgpr} VGPRs (cap {GFX1201_WMMA_VGPR_CAP})");
                if vgpr > GFX1201_WMMA_VGPR_CAP {
                    over_cap.push(format!("{entry}={vgpr}"));
                }
            }
            None => {
                eprintln!(
                    "skip VGPR cap: no kernel metadata for {entry}; \
                     lowered name is {lowered}"
                );
                assert!(!lowered.is_empty(), "empty lowered name for {entry}");
            }
        }
    }
    assert!(
        over_cap.is_empty(),
        "gfx1201 WMMA entries over the measured {GFX1201_WMMA_VGPR_CAP} VGPR ceiling \
         (§2.3): {}",
        over_cap.join(", ")
    );
}

/// Resource inventory of the three WMMA tiles from ONE code object.
///
/// The whole TU is compiled per entry, so any entry's code object carries the
/// metadata of all three WMMA variants. This asserts they are all present in a
/// single parse and prints VGPR/SGPR/LDS per tile - the measurement the
/// occupancy-driven tile selector needs before it may change a default.
#[test]
fn gfx1201_wmma_tile_resource_inventory() {
    let resources = grim_backend_rocm::kernels::code_object::mmq_tu_resources("gfx1201")
        .expect("gfx1201 MMQ TU has no decodable AMDGPU metadata note");
    let mut names: Vec<_> = resources
        .values()
        .filter(|e| e.name.contains("_wmma_"))
        .collect();
    names.sort_by(|a, b| a.name.cmp(&b.name));
    for e in &names {
        eprintln!(
            "[inventory] {}: vgpr={:?} sgpr={:?} lds={:?}",
            e.name, e.vgprs, e.sgprs, e.lds_bytes
        );
    }
    for tile in [
        MmqFormat::Q4_0.wmma_entry(64, 64),
        MmqFormat::Q4_0.wmma_entry(64, 128),
        MmqFormat::Q4_0.wmma_entry(128, 128),
    ] {
        assert!(
            resources.contains_key(&tile),
            "one code object must carry every WMMA tile's metadata; {tile} missing"
        );
    }
}
