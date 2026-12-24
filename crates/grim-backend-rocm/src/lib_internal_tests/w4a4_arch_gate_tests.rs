//! WS-C2: `W4A4OstQuant` (WhiteCrow, `V_DOT8_I32_IU4`) must be gated on the
//! architecture that actually implements it.
//!
//! # The defect
//!
//! `device/quant/mod.rs` validated only `k % 128` before dispatching to
//! `launch_w4a4_ostquant_gemv_blob` -> `grim_dot8_w4a4_gemv`. The kernel is now
//! compiled for gfx12 (native `sudot8`) and RDNA2 (two `udot8` instructions
//! with a high-nibble correction), but on other targets the preprocessor still
//! strips the symbol and the launch fails at `hipModuleGetFunction` with status
//! 500 — exactly the `SPEED-ROC` cold-start failure documented in Cargo.toml.
//! The user-visible symptom is an opaque module-load error instead of "this
//! GPU cannot run W4A4".
//!
//! Sibling arms in the same `match` do gate (`self.gpu_target.starts_with("gfx12")`
//! on the FP8 arm), which is why this one reads as an oversight rather than a
//! policy.
//!
//! # Why a unit test
//!
//! The failure needs a non-gfx12 device to reproduce, and grim's GPU tests are
//! `#[ignore]`d. But the *decision* is pure: given an arch string, does this arm
//! admit or reject? Extracting it as a predicate makes that testable on CPU and
//! makes the gate readable at the call site.

use crate::quantization::{GcnArch, w4a4_ostquant_supported};

/// gfx12 ships `V_DOT8_I32_IU4` (native mixed-sign dot8). RDNA2's ISA has
/// `V_DOT8_I32_I4` / `V_DOT8_U32_U4` but NOT the mixed-sign form; grim emits
/// the same arithmetic with two `udot8` instructions plus a high-nibble
/// correction. RDNA3 now rides the same decomposition (enabled on owner
/// request; see `ws_c2_w4a4_admits_rdna3_provisionally`), so the rejection
/// cases here are RDNA1 and non-RDNA parts.
#[test]
fn ws_c2_w4a4_is_rejected_off_supported_arches() {
    for arch in [GcnArch::RDNA1, GcnArch::Other] {
        let err = w4a4_ostquant_supported(arch, 256)
            .expect_err("unsupported arch must be rejected, not silently admitted");
        assert!(
            err.contains("gfx103") || err.contains("gfx1200"),
            "error for {arch:?} must name an admissible arch so the failure is \
             diagnosable: {err}"
        );
    }
}

/// RDNA3 is admitted on owner request - provisionally: it was previously
/// excluded by a measured-throughput policy, and no gfx11 part is available
/// here to re-verify runtime behaviour. The K constraint still applies.
#[test]
fn ws_c2_w4a4_admits_rdna3_provisionally() {
    assert!(w4a4_ostquant_supported(GcnArch::RDNA3, 256).is_ok());
    let err = w4a4_ostquant_supported(GcnArch::RDNA3, 100).expect_err("K must be checked");
    assert!(err.contains("divisible by 128"), "{err}");
}

/// RDNA2 is admitted: its ISA has dot8, and the kernel's udot8 decomposition
/// reproduces the mixed-sign dot exactly.
#[test]
fn ws_c2_w4a4_admits_rdna2() {
    assert!(w4a4_ostquant_supported(GcnArch::RDNA2, 256).is_ok());
    let err = w4a4_ostquant_supported(GcnArch::RDNA2, 100).expect_err("K must be checked");
    assert!(err.contains("divisible by 128"), "{err}");
}

/// The arch gate must be checked before the K gate: reporting "K must be
/// divisible by 128" to a gfx1100 user whose real problem is the GPU is a
/// misleading diagnostic.
#[test]
fn ws_c2_arch_gate_precedes_the_k_gate() {
    let err = w4a4_ostquant_supported(GcnArch::RDNA1, 100).expect_err("must reject");
    assert!(
        err.contains("gfx103") || err.contains("gfx1200"),
        "on a non-RDNA arch the arch error must win over the K error: {err}"
    );
    assert!(
        !err.contains("divisible by 128"),
        "the K error must not mask the arch error: {err}"
    );
}

/// gfx12 and gfx13 are admitted; the K constraint still applies.
#[test]
fn ws_c2_gfx12_admits_and_still_checks_k() {
    assert!(w4a4_ostquant_supported(GcnArch::RDNA4, 256).is_ok());
    assert!(w4a4_ostquant_supported(GcnArch::UDNA, 256).is_ok());
    let err = w4a4_ostquant_supported(GcnArch::RDNA4, 100).expect_err("K must be checked");
    assert!(err.contains("divisible by 128"), "{err}");
}

/// The dispatch arm must actually call the gate. Without this the predicate
/// above is decoration — the exact failure mode C2 is about: a correct helper
/// that nothing consults.
#[test]
fn ws_c2_dispatch_arm_consults_the_gate() {
    let src = include_str!("../device/quant/mod.rs");
    let arm = src
        .split("DTypeStorage::W4A4OstQuant(cfg) => {")
        .nth(1)
        .and_then(|rest| rest.split("DTypeStorage::").next())
        .expect("W4A4OstQuant arm not found in device/quant/mod.rs");
    assert!(
        arm.contains("w4a4_ostquant_supported"),
        "the W4A4OstQuant dispatch arm must consult w4a4_ostquant_supported \
         before launching; it currently only checks k % 128, so a gfx11 card \
         reaches a kernel the preprocessor stripped (WS-C2)."
    );
    assert!(
        !arm.contains("if k % 128 != 0"),
        "the bare k % 128 check should be replaced by the gate, not duplicated"
    );
}

/// RED (C0): one codename per instruction, both directions.
///
/// The plan was rewritten once because `Raven` and `ForestRaven` were both
/// bound to `V_DOT4_F32_FP8_FP8`. Nothing in the compiler catches that; only an
/// explicit bijection does.
#[test]
fn corvid_binding_is_one_to_one() {
    use crate::quantization::CORVID_INSTRUCTION_BINDING as B;
    use std::collections::HashSet;

    let mut names: HashSet<&str> = HashSet::new();
    let mut insts: HashSet<&str> = HashSet::new();
    for (name, inst) in B {
        assert!(
            names.insert(name),
            "codename {name} appears twice in CORVID_INSTRUCTION_BINDING"
        );
        assert!(
            insts.insert(inst),
            "instruction {inst} is bound to more than one codename; each \\
             instruction gets exactly one name (see {name})"
        );
    }
    assert_eq!(names.len(), insts.len(), "binding must be a bijection");
}

/// Every bound instruction must be one the RDNA4 manual actually documents, and
/// every bound builtin must exist in the toolchain (checked by the oracle).
/// Catches a typo'd mnemonic that no compiler sees, because the codename layer
/// is pure data.
#[test]
fn corvid_instructions_are_documented_rdna4_mnemonics() {
    use crate::quantization::CORVID_INSTRUCTION_BINDING as B;
    // V_DOT4_F32_FP8_FP8 and V_SWMMAC_F32_16X16X32_FP8_FP8 are RDNA4-only;
    // V_DOT4_I32_IU8 / V_DOT8_I32_IU4 are RDNA3+.
    const KNOWN: &[&str] = &[
        "V_DOT4_F32_FP8_FP8",
        "V_WMMA_F32_16X16X16_FP8_FP8",
        "V_SWMMAC_F32_16X16X32_FP8_FP8",
        "V_DOT4_I32_IU8",
        "V_DOT8_I32_IU4",
    ];
    for (name, inst) in B {
        assert!(
            KNOWN.contains(inst),
            "{name} binds {inst}, which is not a mnemonic this plan has verified \
             against old/amd-isa/rdna4-instruction-set-architecture.pdf"
        );
    }
}

fn nibble(word: u32, i: u32) -> u32 {
    (word >> (4 * i)) & 0xF
}

fn native_sudot8(a: u32, b: u32, acc: i32) -> i32 {
    let mut out = acc;
    for i in 0..8 {
        let a_signed = nibble(a, i) as i32;
        let a_signed = if a_signed >= 8 {
            a_signed - 16
        } else {
            a_signed
        };
        out += a_signed * nibble(b, i) as i32;
    }
    out
}

/// Rust mirror of grim_w4a4_dot8's RDNA2 arm: udot8(a_unsigned, b) minus
/// 16 * udot8(a_high_bit, b), where a_high_bit is bit 3 of each nibble.
fn rdna2_udot8_decomposition(a: u32, b: u32, acc: i32) -> i32 {
    let mut unsigned_sum = 0i32;
    let mut high_sum = 0i32;
    for i in 0..8 {
        let an = nibble(a, i) as i32;
        let bn = nibble(b, i) as i32;
        unsigned_sum += an * bn;
        high_sum += ((an >> 3) & 1) * bn;
    }
    acc + unsigned_sum - 16 * high_sum
}

/// The RDNA2 ISA has no mixed-sign dot8, so the kernel uses two udot8s. This
/// proves the decomposition is exact for arbitrary packed nibbles and any
/// accumulator, before any GPU is involved.
#[test]
fn w4a4_rdna2_udot8_decomposition_matches_native_dot8() {
    let mut seed = 0x9E3779B9u64;
    for _ in 0..4096 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let a = (seed >> 32) as u32;
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let b = (seed >> 32) as u32;
        let acc = (seed & 0xFFFF) as i32 - 32768;
        assert_eq!(
            native_sudot8(a, b, acc),
            rdna2_udot8_decomposition(a, b, acc),
            "a={a:#010x} b={b:#010x} acc={acc}"
        );
    }
}
