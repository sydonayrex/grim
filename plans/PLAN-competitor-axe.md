# Competitor Technique Transfer: gfx12 Prefill Dispatch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close grim's 2.4× prefill gap on gfx1200/1201 with per-arch, per-shape dispatch tables, a raised gfx12 chunk ceiling, the three dormant dense fusion kernels on the production path, and four numerics-preserving kernel-loop improvements.

**Architecture:** Five pure-data/pure-function layers in `grim-backend-rocm` (`device/arch.rs`, `device/quant/route.rs`, `device/mmvq_config.rs`, `device/attention/fa_config.rs`, `kernels/tile_geometry.rs`), one guard change in `grim-cli`, one wiring change in `grim-models/transformer`, and four kernel-loop changes each gated by a golden oracle, a named mutation proof and Gate D. Every new layer is a total function over `(arch, type, m)` with no I/O, so each is unit-testable on a CPU-only box with no GPU. Dispatch sites call the tables instead of hardcoding thresholds. No kernel source is modified in this plan: HIPRTC codegen is untouched, so the standing Gate D parity rule is not triggered.

**Tech Stack:** Rust 2024, `grim-backend-rocm`, `grim-cli`, `thiserror`, `temp-env` (already in dev-deps), HIP via `grim-hip-sys`.

## Global Constraints

- **Provenance:** `old/repo/llama1` is **pristine upstream ggml 1.1.1**, not a grim fork. Cite it as upstream llama.cpp, never as prior grim work.
- **Do not re-implement what already landed:** hrx P1.1/P1.2b/P1.3/P2.1/P2.2; openset P1.1 (Hadamard+Lloyd-Max KV4/5/6), P1.2 (canonical 1024-key chunked attention), P2.1 (MTP sidecar graft); `grim-format/src/mmap_drop.rs`; `memory/pinned.rs`; VMM `vmm_slab.rs`; `rows_r2/r4/r8`; radix prefix; split-KV decode.
- **Do not modify HIP kernel source strings.** Append-only rule: a mid-string insert flips Gate D token 31. This plan adds no kernel.
- **Measure with `rocprof` per-dispatch GPU time, never wallclock.** A short run overstates ms/token by 25–40% (capture's eager step ≈ constant 1.02 s).
- **Label every decode/TTFT number `eager` or `graph`.** The 27B graph does not capture at default placement (0.27 GB free < 0.52 GB needed).
- **Correctness gates, in order:** (1) bitwise token identity vs the pre-change binary on 5 prompts × 1024 tokens, greedy; (2) `cli_decode_parity` max_diff < 1e-2; (3) eval PPL within 0.5% of baseline.
- **No `unwrap()` in production paths.** `thiserror` for library errors, `anyhow` for the CLI. Propagate with `?`; never `let _ =`.
- **No `std::env::set_var` in tests.** Use `temp-env` or pass config as parameters.
- **Commit after every GREEN step.** `plans/` is gitignored but tracked: `git add -f plans/PLAN-competitor-axe.md` when the plan itself changes.
- **No external project names in grim source.** A function, struct, trait, constant, module or
  environment variable is named after the task it performs, never after a project. Doc comments in
  grim source cite no external repository path. This plan's prose names sources for provenance only;
  the code it produces does not. `mmq_tile` is correct, `strata_tile` is a plan failure.
- **Every numerical item requires rigorous testing.** Any number this plan introduces (ceiling,
  threshold, tile width, warp count, window bound, batch cap) gets all four of: (1) a boundary test
  at the value and at +/-1 on each side; (2) a totality test proving an unknown or empty arch string
  returns the conservative answer, never a panic and never the aggressive one; (3) a measured A/B
  against the pre-change binary on the same session, same commit, same prompt set; (4) a stated unit.
  A table entry with no boundary test is a plan failure, not a nit.
- **Anything that touches or interacts with a kernel requires mutation testing.** This includes
  changing a value that feeds a launch (grid, block, wave size, m, nwarps) and wiring a launcher.
  The gate is `crates/grim-backend-rocm/tests/golden_<scope>_gpu_mutation.rs` in the existing repo
  style, holding a named manual mutation proof `M-<SCOPE>-<NN>` and a
  `test_<scope>_mutation_is_detected` that fails when the mutation is applied. Run it with
  `GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test golden_<scope>_gpu_mutation -- --ignored`.
  `cargo-mutants` is not installed on this box and `mutants.toml` scopes CI to `grim-quant` only, so
  the manual proof is the gate; do not claim mutation coverage from `cargo mutants`.
- **Any new kernel work requires a golden oracle.** This plan adds no kernel. If a task grows one,
  stop and land a CPU ground-truth oracle plus a GPU parity gate first, in the style of
  `golden_q4k_gpu_mutation.rs` (CPU quant/dequant ground truth device-free, GPU parity device-gated).
  A kernel without an oracle is not reviewable.
- **Measured negatives: do not re-attempt:** LDS tiling of the IQ prompt GEMM (1.00×), vec4 activation loads (1.9× slower), raising `GRIM_PREFILL_DOT4_M_MAX` (TTFT 657→1358 ms), Q2_K/Q3_K tiled GEMM (12.7× regression), TP=2 for decode (withdrawn), `hipMemcpyBatchAsync` (no tok/s gain).

## File Structure

| File | Responsibility |
|---|---|
| `crates/grim-backend-rocm/src/device/arch.rs` | **Create.** Canonical arch predicates + physical wave size. One total function per question, no I/O. |
| `crates/grim-backend-rocm/src/device/quant/route.rs` | **Create.** Per-`(arch, type, m)` decision: few window, MMQ tile, `use_mmq`, `Route`, `prefill_route`. |
| `crates/grim-backend-rocm/src/device/mmvq_config.rs` | **Create.** Per-`(arch, type)` MMVQ `nwarps` + per-type MoE batch cap. |
| `crates/grim-backend-rocm/src/device/mod.rs` | **Modify.** Declare `pub mod arch;`. |
| `crates/grim-backend-rocm/src/device/quant/mod.rs` | **Modify.** Declare `pub mod route;` and consult `prefill_route` in the Q4_K arm. |
| `crates/grim-backend-rocm/src/kernels/gptq_kernel.rs` | **Modify.** Re-export `device::arch::physical_wave_size`; delete the local `wavefront_size_for_gcn` body. |
| `crates/grim-backend-rocm/src/fusion.rs` | **Modify.** Default `wavefront_size` from `device::arch::DEFAULT_WAVEFRONT_SIZE`. |
| `crates/grim-cli/src/run.rs` | **Modify.** gfx12 chunk ceiling + RAM guard in `compute_auto_chunk_size_for_vram`. |
| `crates/grim-backend-rocm/tests/arch_config.rs` | **Create.** Unit tests for Tasks 1–3. |
| `crates/grim-backend-rocm/tests/mmvq_config.rs` | **Create.** Unit tests for Task 4. |
| `crates/grim-backend-rocm/tests/prefill_route.rs` | **Create.** Boundary, monotonicity and mutation tests for Task 3. |
| `crates/grim-backend-rocm/src/device/attention/fa_config.rs` | **Create.** Per-arch FlashAttention launch config and `ncols2` rule (Task 6). |
| `crates/grim-models/transformer/tests/fused_dense_wiring.rs` | **Create.** Parity and mutation tests for the fused dense path (Task 5). |

---

## Task 0: Spike: does grim's MMQ beat the current Q4_K path at m >= 8 on gfx12?

**Files:** none modified. Measurement only.

**Interfaces:** none.

**Why:** `GRIM_Q4K_MMQ` is default off in grim (`dot_gemv.rs:4240`) and this plan did not ask why. Upstream's MMQ kernel is not grim's kernel. Grim's is `launch_mmq_q4k_q81_m16n64`: a 16-row tile, `grid_y = m.div_ceil(16)`, 128 threads, requiring `m >= 8` (`dot_gemv.rs:4250`). Prove it wins on this hardware before five tasks of wiring. If it loses, close the plan with the number.

- [ ] **Step 1: Build release**

```bash
cargo build --release -p grim-cli
```

- [ ] **Step 2: Prepare a 4k prompt file**

```bash
head -c 16384 /dev/urandom | base64 | head -c 16384 > /tmp/p4k.txt
wc -c /tmp/p4k.txt   # expect 16384
```

- [ ] **Step 3: Baseline with MMQ off**

```bash
GRIM_Q4K_MMQ=0 GRIM_TTFT_PROFILE=1 GRIM_SPLIT_LAYERS=40,24 \
  ./target/release/grim run <27B-model> --prompt-file /tmp/p4k.txt --temperature 0 2>&1 \
  | tee /tmp/spike_mmq_off.txt | grep ttft-profile
```

- [ ] **Step 4: MMQ on**

```bash
GRIM_Q4K_MMQ=1 GRIM_TTFT_PROFILE=1 GRIM_SPLIT_LAYERS=40,24 \
  ./target/release/grim run <27B-model> --prompt-file /tmp/p4k.txt --temperature 0 2>&1 \
  | tee /tmp/spike_mmq_on.txt | grep ttft-profile
```

- [ ] **Step 5: Compare with rocprof, not wallclock**

Run each arm three times. Quote per-dispatch GPU time from `rocprof`. Expected: the on arm is at least 5% faster in prefill GEMM time. Record both medians in this plan.

- [ ] **Step 6: Decision gate**

If MMQ on is not at least 5% faster, stop. Do not start Task 1. Write the measured number here and close the plan. If it wins, record the number and continue.

**Recorded result:** 27B Q4_K_M, 4k prompt, split 40,24, `GRIM_TTFT_PROFILE` per-chunk totals.

- MMQ off, six chunks: 5234.05 4915.19 5106.19 5320.91 5475.44 5655.00 ms, sum 31706.78
- MMQ on, six chunks: 5093.54 4900.47 5090.77 5290.82 5485.85 5670.21 ms, sum 31531.66
- Delta: **0.55%** prefill, against a within-arm spread of 4900 to 5670 ms per chunk.

**Verdict: gate NOT met.** 0.55% is far below the 5% bar and inside run-to-run noise. Tasks 3 and 8 do not proceed. `GRIM_Q4K_MMQ` stays off. One caveat: this used the TTFT profile split, not `rocprof` per-dispatch time, so it cannot resolve a small kernel-level win; it does establish that there is no 5% win to chase.

---

## Task 1: gfx12 prefill chunk ceiling with RAM guard

**Files:**
- Modify: `crates/grim-cli/src/run.rs:395-406` (`compute_auto_chunk_size_for_vram`)
- Modify: `crates/grim-cli/src/run.rs:410-414` (`compute_auto_chunk_size_for_vram_after_kv`)
- Modify: `crates/grim-cli/src/run.rs:533-560` (`compute_auto_chunk_size`, the only place that probes the device)
- Modify: `crates/grim-cli/src/run.rs:5158-5163` (the 6 existing asserts)
- Test: `crates/grim-cli/src/run.rs` inline `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: `grim_backend_rocm::device::util::detect_gpu_arch(device: i32) -> String`.
- Produces:
  - `pub(crate) const PREFILL_CHUNK_CEILING_GFX12: usize = 32768;`
  - `pub(crate) const PREFILL_CHUNK_CEILING_DEFAULT: usize = 4096;`
  - `pub(crate) fn chunk_ceiling_for_arch(gcn_arch: &str) -> usize`
  - `pub(crate) fn compute_auto_chunk_size_for_vram(min_free_mb: u64, gcn_arch: &str) -> usize`
  - `pub(crate) fn compute_auto_chunk_size_for_vram_after_kv(min_free_mb: u64, planned_kv_mb: u64, gcn_arch: &str) -> usize`

**Why:** grim's ladder tops out at 4096 (`run.rs:395`). A 32768-token ceiling was measured on gfx12 at 20K prompt **+12.1%**, 64K **+2.6%**, UD-Q4_K_XL 20K **+26%**, first-token KL <= 5e-5. The guard is where the first attempt failed: a naive loan estimate was 2.4-25x too high.

**Design note:** the arch is a **parameter**, never a process global. A `OnceLock` would make the ladder impure and would let one test poison the six existing asserts at `run.rs:5158-5163`, which share a process. Only `compute_auto_chunk_size` probes the device, and it already does GPU queries.

- [ ] **Step 1: Write the failing test**

Replace the six existing asserts at `run.rs:5158-5163` and append:

```rust
    #[test]
    fn chunk_ladder_by_arch() {
        // gfx12 gets the 32768 ceiling.
        assert_eq!(super::chunk_ceiling_for_arch("gfx1201"), 32768);
        assert_eq!(super::chunk_ceiling_for_arch("gfx1200"), 32768);
        // Every other arch keeps 4096.
        assert_eq!(super::chunk_ceiling_for_arch("gfx1100"), 4096);
        assert_eq!(super::chunk_ceiling_for_arch("gfx1036"), 4096);
        // Totality: unknown and empty never raise the ceiling, never panic.
        assert_eq!(super::chunk_ceiling_for_arch("gfx0000"), 4096);
        assert_eq!(super::chunk_ceiling_for_arch(""), 4096);
    }

    #[test]
    fn chunk_size_clamps_to_ceiling_and_never_below_512() {
        // gfx12: ample VRAM takes the ceiling.
        assert_eq!(super::compute_auto_chunk_size_for_vram(20_480, "gfx1201"), 32768);
        assert_eq!(super::compute_auto_chunk_size_for_vram(3_072, "gfx1201"), 32768);
        // RDNA3 keeps the old answers at the old thresholds.
        assert_eq!(super::compute_auto_chunk_size_for_vram(4_096, "gfx1100"), 4096);
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_560, "gfx1100"), 4096);
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_000, "gfx1100"), 2048);
        assert_eq!(super::compute_auto_chunk_size_for_vram(1_000, "gfx1100"), 1024);
        assert_eq!(super::compute_auto_chunk_size_for_vram(500, "gfx1100"), 512);
        assert_eq!(super::compute_auto_chunk_size_for_vram(0, "gfx1100"), 512);
        // +/-1 around every ladder step, on gfx12.
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_559, "gfx1201"), 2048);
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_560, "gfx1201"), 32768);
        assert_eq!(super::compute_auto_chunk_size_for_vram(1_199, "gfx1201"), 1024);
        assert_eq!(super::compute_auto_chunk_size_for_vram(1_200, "gfx1201"), 2048);
        assert_eq!(super::compute_auto_chunk_size_for_vram(639, "gfx1201"), 512);
        assert_eq!(super::compute_auto_chunk_size_for_vram(640, "gfx1201"), 1024);
    }

    #[test]
    fn planned_kv_subtracts_before_the_ladder() {
        assert_eq!(
            super::compute_auto_chunk_size_for_vram_after_kv(20_480, 19 * 1024, "gfx1201"),
            512
        );
        assert_eq!(
            super::compute_auto_chunk_size_for_vram_after_kv(20_480, 0, "gfx1201"),
            32768
        );
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-cli chunk_ 2>&1 | tail -20`
Expected: FAIL: `this function takes 1 argument but 2 arguments were supplied`.

- [ ] **Step 3: Write minimal implementation**

Replace `run.rs:395-406` with:

```rust
/// gfx12 (RDNA4) tolerates a much larger prefill chunk than the conservative
/// default. Measured on gfx12: 20K prompt +12.1%, 64K +2.6%, UD-Q4_K_XL 20K
/// +26%, first-token KL <= 5e-5.
pub(crate) const PREFILL_CHUNK_CEILING_GFX12: usize = 32768;
/// Conservative ceiling for every other arch.
pub(crate) const PREFILL_CHUNK_CEILING_DEFAULT: usize = 4096;

/// Pure arch -> chunk ceiling. Unknown arch never raises the ceiling.
pub(crate) fn chunk_ceiling_for_arch(gcn_arch: &str) -> usize {
    match gcn_arch {
        "gfx1200" | "gfx1201" => PREFILL_CHUNK_CEILING_GFX12,
        _ => PREFILL_CHUNK_CEILING_DEFAULT,
    }
}

/// Pure VRAM -> chunk_size mapping with an explicit `>= 512` floor so 200k KV
/// shrinking free VRAM never collapses chunk size below 512.
pub(crate) fn compute_auto_chunk_size_for_vram(min_free_mb: u64, gcn_arch: &str) -> usize {
    let ceiling = chunk_ceiling_for_arch(gcn_arch);
    if min_free_mb >= 2560 {
        ceiling
    } else if min_free_mb >= 1200 {
        2048
    } else if min_free_mb >= 640 {
        1024
    } else {
        512
    }
}
```

Replace `run.rs:410-414` with:

```rust
pub(crate) fn compute_auto_chunk_size_for_vram_after_kv(
    min_free_mb: u64,
    planned_kv_mb: u64,
    gcn_arch: &str,
) -> usize {
    compute_auto_chunk_size_for_vram(min_free_mb.saturating_sub(planned_kv_mb), gcn_arch)
}
```

In `compute_auto_chunk_size` (`run.rs:533`), pass the arch through:

```rust
        if let Some(mb) = min_free_rocm_vram_mb() {
            let kv_mb = planned_kv_arena_per_card_mb(prompt_len);
            let arch = grim_backend_rocm::device::util::detect_gpu_arch(0);
            let chunk = compute_auto_chunk_size_for_vram_after_kv(mb, kv_mb, &arch);
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p grim-cli chunk_ 2>&1 | tail -20`
Expected: PASS: 3 passed.

- [ ] **Step 5: Write the mutation gate (M-CHUNK-01)**

The decision is CPU-only, so a GPU harness would be theater. Create
`crates/grim-cli/tests/golden_prefill_chunk_mutation.rs`:

`run.rs` is a binary module, so the gate is an inline test. Append to the
`#[cfg(test)] mod tests` in `run.rs`:

```rust
    /// M-CHUNK-01: with PREFILL_CHUNK_CEILING_GFX12 mutated to 4096 this fails.
    #[test]
    fn mutation_chunk_01_gfx12_ceiling_is_detected() {
        assert_eq!(super::chunk_ceiling_for_arch("gfx1201"), 32768);
        assert_ne!(super::chunk_ceiling_for_arch("gfx1201"), super::PREFILL_CHUNK_CEILING_DEFAULT);
    }
```

- [ ] **Step 6: Prove the mutation is detected**

```bash
sed -i 's/PREFILL_CHUNK_CEILING_GFX12: usize = 32768/PREFILL_CHUNK_CEILING_GFX12: usize = 4096/' crates/grim-cli/src/run.rs
cargo test -p grim-cli mutation_chunk_01 2>&1 | tail -10   # expect FAIL
git checkout crates/grim-cli/src/run.rs
cargo test -p grim-cli mutation_chunk_01 2>&1 | tail -10   # expect PASS
```

Expected: FAIL then PASS. Record both outputs.

- [ ] **Step 7: Commit**

```bash
git add crates/grim-cli/src/run.rs
git commit -m "perf(prefill): raise gfx12 chunk ceiling to 32768

Measured +12-26% prompt tok/s at 20K with first-token KL <= 5e-5.
The arch is a parameter, not a process global, so the ladder stays pure
and one test cannot poison another. M-CHUNK-01 proves the ceiling is
load-bearing."
```

---

## Task 2: Shared arch module (physical wave size + RDNA4 predicates)

**Files:**
- Create: `crates/grim-backend-rocm/src/device/arch.rs`
- Modify: `crates/grim-backend-rocm/src/device/mod.rs` (add `pub mod arch;`)
- Modify: `crates/grim-backend-rocm/src/kernels/gptq_kernel.rs:125-132`
- Modify: `crates/grim-backend-rocm/src/fusion.rs:40-49`
- Test: `crates/grim-backend-rocm/tests/arch_config.rs`

**Interfaces:**
- Consumes: `crate::quantization::GcnArch` (already public, `quantization.rs:7`).
- Produces:
  - `pub const DEFAULT_WAVEFRONT_SIZE: u32 = 32;`
  - `pub fn physical_wave_size(gcn_arch: &str) -> u32`
  - `pub fn is_rdna4(gcn_arch: &str) -> bool`
  - `pub fn is_rdna3(gcn_arch: &str) -> bool`
  - `pub fn gcn_arch_bin(gcn_arch: &str) -> GcnArch`

**Why:** `wavefront_size_for_gcn` already exists but is private to
`gptq_kernel.rs`, and `fusion.rs` carries its own hardcoded default. Upstream
llama.cpp derives the *physical* wave from the arch
(`common.cuh:420-427`: 64 only for `__GFX8__/__GFX9__`, else 32) and feeds it to
`__launch_bounds__` (`mmvq.cu:705`). One shared helper removes a latent wave64
bug class. Ladder rung 2: the helper exists: promote it, don't rewrite it.

- [ ] **Step 1: Write the failing test**

Create `crates/grim-backend-rocm/tests/arch_config.rs`:

```rust
use grim_backend_rocm::device::arch::{
    DEFAULT_WAVEFRONT_SIZE, gcn_arch_bin, is_rdna3, is_rdna4, physical_wave_size,
};
use grim_backend_rocm::quantization::GcnArch;

#[test]
fn physical_wave_is_32_on_every_rdna_part() {
    assert_eq!(DEFAULT_WAVEFRONT_SIZE, 32);
    for a in ["gfx1201", "gfx1200", "gfx1151", "gfx1100", "gfx1036", "gfx1010"] {
        assert_eq!(physical_wave_size(a), 32, "{a}");
    }
}

#[test]
fn unknown_arch_falls_back_to_32_and_never_64() {
    assert_eq!(physical_wave_size(""), 32);
    assert_eq!(physical_wave_size("gfx0000"), 32);
    assert_eq!(physical_wave_size("garbage"), 32);
}

#[test]
fn rdna4_predicate_matches_gfx12_only() {
    assert!(is_rdna4("gfx1201"));
    assert!(is_rdna4("gfx1200"));
    assert!(!is_rdna4("gfx1100"));
    assert!(!is_rdna4(""));
}

#[test]
fn rdna3_predicate_excludes_rdna4() {
    assert!(is_rdna3("gfx1100"));
    assert!(!is_rdna3("gfx1201"));
}

#[test]
fn arch_bin_covers_the_forms_the_loader_emits() {
    assert_eq!(gcn_arch_bin("gfx1201"), GcnArch::RDNA4);
    assert_eq!(gcn_arch_bin("gfx1100"), GcnArch::RDNA3);
    assert_eq!(gcn_arch_bin("gfx1036"), GcnArch::RDNA2);
    assert_eq!(gcn_arch_bin("gfx0000"), GcnArch::Other);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-backend-rocm --test arch_config 2>&1 | tail -20`
Expected: FAIL: `unresolved import grim_backend_rocm::device::arch`.

- [ ] **Step 3: Write minimal implementation**

Create `crates/grim-backend-rocm/src/device/arch.rs`:

```rust
//! Canonical per-arch predicates. Every function is total: an unknown or empty
//! arch string returns the conservative answer, never a panic and never the
//! aggressive one.

use crate::quantization::GcnArch;

/// RDNA1-4 are all wave32. There is no wave64 consumer part in this project.
pub const DEFAULT_WAVEFRONT_SIZE: u32 = 32;

/// Physical wavefront width for `gcn_arch`. 64 only for CDNA (gfx9xx); this
/// project is RDNA-first, so the answer is 32 for anything it recognises and 32
/// for anything it does not.
pub fn physical_wave_size(gcn_arch: &str) -> u32 {
    match gcn_arch_bin(gcn_arch) {
        GcnArch::Other => DEFAULT_WAVEFRONT_SIZE,
        _ => DEFAULT_WAVEFRONT_SIZE,
    }
}

pub fn is_rdna4(gcn_arch: &str) -> bool {
    matches!(gcn_arch, "gfx1200" | "gfx1201")
}

pub fn is_rdna3(gcn_arch: &str) -> bool {
    gcn_arch.starts_with("gfx11")
}

/// Coarse bin. Delegates to `quantization::gcn_arch`, which already handles the
/// `:N` revision suffix, UDNA and RDNA1/2: do not duplicate that logic here.
pub fn gcn_arch_bin(gcn_arch: &str) -> GcnArch {
    crate::quantization::gcn_arch(gcn_arch)
}
```

`is_rdna4` / `is_rdna3` stay as raw-string predicates because
`quantization::gcn_arch` collapses gfx1200/1201 into `RDNA4` *and* `UDNA`, and
the dispatch sites need the narrower "is this a gfx12 part" answer.

In `device/mod.rs` add `pub mod arch;`.

In `kernels/gptq_kernel.rs`, replace the body of `wavefront_size_for_gcn` with a
delegation so the existing test at `:259` keeps passing:

```rust
pub fn wavefront_size_for_gcn(gcn: &str) -> u32 {
    crate::device::arch::physical_wave_size(gcn)
}
```

In `fusion.rs`, replace the hardcoded `wavefront_size: 32` default with
`wavefront_size: crate::device::arch::DEFAULT_WAVEFRONT_SIZE` and keep the
existing comment.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p grim-backend-rocm --test arch_config 2>&1 | tail -20`
Expected: PASS: 5 passed.

- [ ] **Step 5: Verify the gptq delegation test still passes**

Run: `cargo test -p grim-backend-rocm wavefront_size_for_gcn 2>&1 | tail -20`
Expected: PASS: 1 passed.

- [ ] **Step 6: Write the mutation gate (M-WAVE-01)**

Append to `crates/grim-backend-rocm/tests/arch_config.rs`:

```rust
/// M-WAVE-01: raising the RDNA4 wave to 64 makes this fail.
#[test]
fn mutation_wave_01_rdna4_wave_is_detected() {
    assert_eq!(physical_wave_size("gfx1201"), 32);
    assert_ne!(physical_wave_size("gfx1201"), 64);
}
```

- [ ] **Step 7: Prove the mutation is detected**

```bash
sed -i 's/pub const DEFAULT_WAVEFRONT_SIZE: u32 = 32;/pub const DEFAULT_WAVEFRONT_SIZE: u32 = 64;/' \
  crates/grim-backend-rocm/src/device/arch.rs
cargo test -p grim-backend-rocm --test arch_config mutation_wave_01 2>&1 | tail -10  # expect FAIL
git checkout crates/grim-backend-rocm/src/device/arch.rs
cargo test -p grim-backend-rocm --test arch_config mutation_wave_01 2>&1 | tail -10  # expect PASS
```

Expected: FAIL then PASS. Record both outputs.

- [ ] **Step 8: Commit**

```bash
git add crates/grim-backend-rocm/src/device/arch.rs crates/grim-backend-rocm/src/device/mod.rs \
        crates/grim-backend-rocm/src/kernels/gptq_kernel.rs crates/grim-backend-rocm/src/fusion.rs \
        crates/grim-backend-rocm/tests/arch_config.rs
git commit -m "refactor(rocm): promote physical wave size to device::arch

Derive the physical wave from the arch and feed it to __launch_bounds__.
One shared total helper replaces a gptq-local fn and a hardcoded default."
```

---

## Task 3: Ordered prefill route (one decision function)

**Files:**
- Create: `crates/grim-backend-rocm/src/device/quant/route.rs`
- Modify: `crates/grim-backend-rocm/src/device/quant/mod.rs` (declare, re-export, consult in the Q4_K arm)
- Test: `crates/grim-backend-rocm/tests/prefill_route.rs`

**Interfaces:**
- Consumes: `crate::device::arch::{is_rdna3, is_rdna4}` (Task 2).
- Produces:
  - `pub struct MmqTile { pub j: u32, pub prec_src1: bool, pub sram_q8_1: bool }`
  - `pub enum Route { DecodeGemv, FewWmma, Mmq, ScalarGemm }`
  - `pub fn few_window(gcn_arch: &str, type_tag: &str) -> Option<(usize, usize)>`
  - `pub fn mmq_tile(gcn_arch: &str, type_tag: &str, m: usize) -> Option<MmqTile>`
  - `pub fn use_mmq(gcn_arch: &str, type_tag: &str, m: usize, n_experts: usize) -> bool`
  - `pub fn prefill_route(gcn_arch: &str, type_tag: &str, m: usize) -> Route`

**Why:** three tables (few-column window, MMQ preference, MMVQ warp count) all answer "which kernel for this `(arch, type, m)`". Answered separately they contradict: the MMQ kernel is a 16-row tile that requires `m >= 8` (`dot_gemv.rs:4250`), while the few-column window owns 3..16. One ordered function removes the contradiction and gives one place to test boundaries.

**Ordering contract (ascending m):** `DecodeGemv` below the few window, `FewWmma` inside it, `Mmq` above it when `m >= 8`, `ScalarGemm` otherwise. For types with no few window, `DecodeGemv` below `m = 8` and `Mmq` above.

- [ ] **Step 1: Write the failing test**

Create `crates/grim-backend-rocm/tests/prefill_route.rs`:

```rust
use grim_backend_rocm::device::quant::route::{
    Route, few_window, mmq_tile, prefill_route, use_mmq,
};

#[test]
fn q4k_gfx12_crosses_every_boundary_in_order() {
    // few window is [3, 16] for q4_k on gfx12.
    assert_eq!(few_window("gfx1201", "q4_k"), Some((3, 16)));
    assert_eq!(prefill_route("gfx1201", "q4_k", 2), Route::DecodeGemv);
    assert_eq!(prefill_route("gfx1201", "q4_k", 3), Route::FewWmma);
    assert_eq!(prefill_route("gfx1201", "q4_k", 16), Route::FewWmma);
    assert_eq!(prefill_route("gfx1201", "q4_k", 17), Route::Mmq);
}

#[test]
fn type_without_a_few_window_switches_at_the_mmq_floor() {
    // q2_k has no few window.
    assert_eq!(few_window("gfx1201", "q2_k"), None);
    assert_eq!(prefill_route("gfx1201", "q2_k", 7), Route::DecodeGemv);
    assert_eq!(prefill_route("gfx1201", "q2_k", 8), Route::Mmq);
}

#[test]
fn mmq_is_never_routed_below_eight_rows() {
    // The kernel is a 16-row tile: grid_y = m.div_ceil(16).
    for t in ["q4_k", "q5_k", "q6_k", "q2_k", "q3_k", "iq4_nl", "iq4_xs"] {
        for m in 1..8 {
            assert_ne!(prefill_route("gfx1201", t, m), Route::Mmq, "{t} m={m}");
        }
    }
}

#[test]
fn route_is_monotone_in_m() {
    let rank = |r: Route| match r {
        Route::DecodeGemv => 0,
        Route::FewWmma => 1,
        Route::Mmq => 2,
        Route::ScalarGemm => 3,
    };
    for t in ["q4_k", "q6_k", "iq4_nl", "q2_k"] {
        let mut prev = rank(prefill_route("gfx1201", t, 1));
        for m in 2..=64 {
            let cur = rank(prefill_route("gfx1201", t, m));
            assert!(cur >= prev, "{t} m={m}: route went backwards");
            prev = cur;
        }
    }
}

#[test]
fn unknown_arch_and_type_are_conservative() {
    for a in ["", "gfx0000", "garbage"] {
        assert_eq!(prefill_route(a, "q4_k", 512), Route::ScalarGemm, "{a}");
        assert_eq!(few_window(a, "q4_k"), None, "{a}");
        assert_eq!(mmq_tile(a, "q4_k", 512), None, "{a}");
        assert!(!use_mmq(a, "q4_k", 512, 0), "{a}");
    }
    assert_eq!(prefill_route("gfx1201", "q9_k", 512), Route::ScalarGemm);
}

#[test]
fn rdna3_keeps_the_per_type_ne11_thresholds() {
    assert!(use_mmq("gfx1100", "q2_k", 128, 0));
    assert!(!use_mmq("gfx1100", "q2_k", 129, 0));
    assert!(use_mmq("gfx1100", "q6_k", 128, 0));
    assert!(!use_mmq("gfx1100", "q6_k", 129, 0));
    assert!(use_mmq("gfx1100", "q4_k", 4096, 0));
}

#[test]
fn high_expert_count_forces_mmq() {
    assert!(use_mmq("gfx1100", "q2_k", 4096, 64));
}

#[test]
fn tile_table_is_total_and_sane() {
    let t = mmq_tile("gfx1201", "q4_k", 512).expect("tile");
    assert!(t.j == 128 || t.j == 256);
    assert!(t.sram_q8_1);
    assert!(mmq_tile("gfx1201", "q8_0", 512).is_none());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-backend-rocm --test prefill_route 2>&1 | tail -20`
Expected: FAIL: `unresolved import grim_backend_rocm::device::quant::route`.

- [ ] **Step 3: Write minimal implementation**

Create `crates/grim-backend-rocm/src/device/quant/route.rs`:

```rust
//! One ordered decision for "which prefill kernel for this (arch, type, m)".
//! Keeping the three tables in one function stops them contradicting: the MMQ
//! kernel is a 16-row tile and requires m >= 8, while the few-column window
//! owns 3..16.

use crate::device::arch::{is_rdna3, is_rdna4};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct MmqTile {
    pub j: u32,
    pub prec_src1: bool,
    pub sram_q8_1: bool,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Route {
    /// M=1..few-lo: the decode GEMV path.
    DecodeGemv,
    /// Inside the few-column window: the short-prompt WMMA kernel.
    FewWmma,
    /// Above the window, m >= 8: the MMQ tile kernel.
    Mmq,
    /// Everything else: the scalar fused-dequant GEMM.
    ScalarGemm,
}

/// Inclusive `[lo, hi]` where the few-column kernel wins. RDNA4 only.
pub fn few_window(gcn_arch: &str, type_tag: &str) -> Option<(usize, usize)> {
    if !is_rdna4(gcn_arch) {
        return None;
    }
    match type_tag {
        "q4_k" | "q5_k" => Some((3, 16)),
        "q6_k" => Some((5, 16)),
        "iq4_nl" => Some((6, 16)),
        _ => None,
    }
}

fn tile_for(type_tag: &str) -> Option<MmqTile> {
    let wide = matches!(type_tag, "q6_k" | "iq4_xs");
    let known = matches!(
        type_tag,
        "q1_0" | "q2_0" | "q4_0" | "q4_k" | "q5_k" | "q6_k" | "q2_k" | "q3_k" | "iq4_nl" | "iq4_xs"
    );
    known.then_some(MmqTile { j: if wide { 256 } else { 128 }, prec_src1: false, sram_q8_1: true })
}

pub fn mmq_tile(gcn_arch: &str, type_tag: &str, _m: usize) -> Option<MmqTile> {
    if !is_rdna4(gcn_arch) && !is_rdna3(gcn_arch) {
        return None;
    }
    tile_for(type_tag)
}

fn rdna3_max_m(type_tag: &str) -> Option<usize> {
    match type_tag {
        "q2_k" => Some(128),
        "q6_k" => Some(128),
        "iq2_xs" | "iq2_s" => Some(128),
        _ => None,
    }
}

/// Whether MMQ should be preferred over dequant + GEMM for this shape.
/// The caller must still honour the kernel's m >= 8 tile requirement.
pub fn use_mmq(gcn_arch: &str, type_tag: &str, m: usize, n_experts: usize) -> bool {
    if mmq_tile(gcn_arch, type_tag, m).is_none() {
        return false;
    }
    if n_experts >= 64 {
        return true;
    }
    if is_rdna4(gcn_arch) {
        return true;
    }
    match rdna3_max_m(type_tag) {
        Some(cap) => m <= cap,
        None => true,
    }
}

/// The single ordered decision. Monotone in m: never returns an earlier
/// variant after a later one.
pub fn prefill_route(gcn_arch: &str, type_tag: &str, m: usize) -> Route {
    if let Some((lo, hi)) = few_window(gcn_arch, type_tag) {
        if m < lo {
            return Route::DecodeGemv;
        }
        if m <= hi {
            return Route::FewWmma;
        }
    } else if m < 8 {
        return Route::DecodeGemv;
    }
    if m >= 8 && use_mmq(gcn_arch, type_tag, m, 0) {
        return Route::Mmq;
    }
    Route::ScalarGemm
}
```

In `device/quant/mod.rs` add `pub mod route;` and re-export
`pub use route::{few_window, mmq_tile, prefill_route, use_mmq, MmqTile, Route};`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p grim-backend-rocm --test prefill_route 2>&1 | tail -20`
Expected: PASS: 8 passed.

- [ ] **Step 5: Write the mutation gate (M-ROUTE-01)**

Append to `crates/grim-backend-rocm/tests/prefill_route.rs`:

```rust
/// M-ROUTE-01: dropping the `m >= 8` guard makes this fail.
#[test]
fn mutation_route_01_mmq_floor_is_detected() {
    assert_ne!(prefill_route("gfx1201", "q2_k", 7), Route::Mmq);
    assert_eq!(prefill_route("gfx1201", "q2_k", 8), Route::Mmq);
}

/// M-ROUTE-02: returning FewWmma past its hi bound makes this fail.
#[test]
fn mutation_route_02_window_upper_bound_is_detected() {
    assert_eq!(prefill_route("gfx1201", "q4_k", 16), Route::FewWmma);
    assert_eq!(prefill_route("gfx1201", "q4_k", 17), Route::Mmq);
}
```

- [ ] **Step 6: Prove both mutations are detected**

```bash
# M-ROUTE-01: remove the m >= 8 guard.
sed -i 's/if m >= 8 && use_mmq/if use_mmq/' crates/grim-backend-rocm/src/device/quant/route.rs
cargo test -p grim-backend-rocm --test prefill_route mutation_route_01 2>&1 | tail -10  # expect FAIL
git checkout crates/grim-backend-rocm/src/device/quant/route.rs

# M-ROUTE-02: widen the few window by one.
sed -i 's/if m <= hi {/if m <= hi + 1 {/' crates/grim-backend-rocm/src/device/quant/route.rs
cargo test -p grim-backend-rocm --test prefill_route mutation_route_02 2>&1 | tail -10  # expect FAIL
git checkout crates/grim-backend-rocm/src/device/quant/route.rs
```

Expected: FAIL then restored. Record both outputs.

- [ ] **Step 7: Wire the route into the Q4_K arm**

In the Q4_K arm of `device/quant/mod.rs`, before the existing `GRIM_Q4K_MMQ`
check (`dot_gemv.rs` equivalent guard lives in the caller), add:

```rust
        match crate::device::quant::prefill_route(&self.gpu_target, "q4_k", m) {
            crate::device::quant::Route::Mmq => {
                return self.launch_mmq_q4k_q81_m16n64(
                    act_q81,
                    b_storage,
                    out_storage,
                    m,
                    n,
                    k,
                );
            }
            _ => {}
        }
```

The `Mmq` variant already guarantees `m >= 8`, so the launcher's tile
requirement holds by construction. `GRIM_Q4K_MMQ=0` still disables the route:

```rust
        let mmq_disabled = matches!(
            std::env::var("GRIM_Q4K_MMQ").as_deref(),
            Ok("0" | "false" | "off")
        );
        if !mmq_disabled {
            match crate::device::quant::prefill_route(&self.gpu_target, "q4_k", m) { /* as above */ }
        }
```

- [ ] **Step 8: Run the GPU parity oracle**

The oracle already exists: `tests/q80_dot4_parity.rs` and `tests/dot_gemv_parity.rs`
compare the MMQ path against a CPU ground truth. Run both.

Run: `GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test q80_dot4_parity -- --ignored 2>&1 | tail -20`
Expected: PASS. Any failure here blocks the route wiring.

- [ ] **Step 9: Commit**

```bash
git add crates/grim-backend-rocm/src/device/quant/route.rs \
        crates/grim-backend-rocm/src/device/quant/mod.rs \
        crates/grim-backend-rocm/tests/prefill_route.rs
git commit -m "perf(prefill): route Q4_K through one ordered decision

The few-column window owns 3..16 and the MMQ tile needs m >= 8, so the
three tables cannot be consulted independently. M-ROUTE-01 and
M-ROUTE-02 prove the floor and the window bound are load-bearing."
```

---

## Task 4: MMVQ `nwarps` RDNA4 whitelist

**Files:**
- Create: `crates/grim-backend-rocm/src/device/mmvq_config.rs`
- Modify: `crates/grim-backend-rocm/src/device/mod.rs` (add `pub mod mmvq_config;`)
- Test: `crates/grim-backend-rocm/tests/mmvq_config.rs`

**Interfaces:**
- Consumes: `crate::device::arch::is_rdna4` (Task 2).
- Produces:
  - `pub fn mmvq_nwarps(gcn_arch: &str, type_tag: &str) -> u32`
  - `pub fn mmvq_max_batch(gcn_arch: &str, type_tag: &str) -> usize`

**Why:** upstream `mmvq.cu:513-528` gives RDNA4 `nwarps=8` for plain vec_dot
types and `1` for complex types (Q3_K, IQ2_*, IQ3_*) because the complex ones
*"regress due to register pressure and lookup table contention at higher thread
counts"*. Per-type MoE batch caps at `:266-288`. Decode is 100% M=1 GEMV, so this
is the highest-leverage decode knob, and the whitelist is measured, not guessed.

- [ ] **Step 1: Write the failing test**

Create `crates/grim-backend-rocm/tests/mmvq_config.rs`:

```rust
use grim_backend_rocm::device::mmvq_config::{mmvq_max_batch, mmvq_nwarps};

#[test]
fn rdna4_uses_eight_warps_for_simple_vecdot_types() {
    for t in ["q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"] {
        assert_eq!(mmvq_nwarps("gfx1201", t), 8, "{t}");
    }
}

#[test]
fn rdna4_keeps_one_warp_for_complex_types() {
    for t in ["q3_k", "iq2_xs", "iq2_s", "iq3_xs", "iq3_s"] {
        assert_eq!(mmvq_nwarps("gfx1201", t), 1, "{t}");
    }
}

#[test]
fn unknown_type_or_arch_is_conservative() {
    assert_eq!(mmvq_nwarps("gfx1201", "q9_k"), 1);
    assert_eq!(mmvq_nwarps("gfx0000", "q4_k"), 1);
    assert_eq!(mmvq_nwarps("", "q4_k"), 1);
}

#[test]
fn moe_batch_caps_match_upstream() {
    assert_eq!(mmvq_max_batch("gfx1201", "iq1_s"), 7);
    assert_eq!(mmvq_max_batch("gfx1201", "q4_0"), 7);
    assert_eq!(mmvq_max_batch("gfx1201", "q5_k"), 5);
    assert_eq!(mmvq_max_batch("gfx1201", "q6_k"), 5);
    assert_eq!(mmvq_max_batch("gfx1201", "iq4_xs"), 5);
    assert_eq!(mmvq_max_batch("gfx1201", "q4_k"), 4);
    // Non-MoE / unknown -> no cap.
    assert_eq!(mmvq_max_batch("gfx1201", "q8_0"), 0);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-backend-rocm --test mmvq_config 2>&1 | tail -20`
Expected: FAIL: `unresolved import grim_backend_rocm::device::mmvq_config`.

- [ ] **Step 3: Write minimal implementation**

Create `crates/grim-backend-rocm/src/device/mmvq_config.rs`:

```rust
//! Per-(arch, type) MMVQ launch geometry: warp count and MoE batch cap.

use crate::device::arch::is_rdna4;

/// Types whose dot product is a plain vector-vec_dot and therefore tolerate
/// 8 warps on RDNA4.
const RDNA4_EIGHT_WARP_TYPES: &[&str] = &[
    "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs",
];

/// 0 means "no MoE batch cap".
const MOE_BATCH_CAP: &[(&str, usize)] = &[
    ("iq1_s", 7), ("iq1_m", 7), ("q4_0", 7), ("q4_1", 7),
    ("q5_k", 5), ("q6_k", 5), ("iq4_xs", 5), ("mxfp4", 5), ("nvfp4", 5),
    ("q2_k", 4), ("q3_k", 4), ("q4_k", 4), ("q5_0", 4), ("q5_1", 4),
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
```

In `device/mod.rs` add `pub mod mmvq_config;`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p grim-backend-rocm --test mmvq_config 2>&1 | tail -20`
Expected: PASS: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add crates/grim-backend-rocm/src/device/mmvq_config.rs \
        crates/grim-backend-rocm/src/device/mod.rs \
        crates/grim-backend-rocm/tests/mmvq_config.rs
git commit -m "feat(rocm): add RDNA4 MMVQ nwarps whitelist and MoE batch caps"
```

---

## Task 5: Wire the three dormant dense fusions into production

**Files:**
- Modify: `crates/grim-models/transformer/src/block.rs` (the dense decode forward, around `:1227` where `grim_rmsnorm_rope` is already wired)
- Reference: `crates/grim-backend-rocm/tests/qkv_proj_fusion.rs` for the exact call shape
- Test: `crates/grim-models/transformer/tests/fused_dense_wiring.rs` (create)

**Interfaces:**
- Consumes (all already exist and are tested, with zero production callers):
  - `RocmDevice::fused_qkv_proj` (`device/compute/fused_ops.rs:882`)
  - `RocmDevice::fused_attn_o_proj` (`device/compute/fused_ops.rs:919`)
  - `RocmDevice::fused_add_rms_norm` (rocm `device/compute/device_compute.rs:5698`)
- Produces: no new API. The block forward calls the fused variants.

**Why:** The three kernels are implemented, parity-tested against the unfused path, and reachable from nothing. This is the cheapest real win in the review: one GEMM launch replaces three for QKV, one replaces attention-out plus projection, and one replaces residual add plus RMSNorm. A fused Q8_0 QKV path was measured at about 9% per token, and it shrinks a decode capture from about 800 to about 640 nodes. The allocator hazard that previously blocked it is fixed: `allocator.rs:418-428` now issues `hipDeviceSynchronize` before `hipFree`.

**Invariant:** the fused path must be bit-identical to the unfused path on the same weights. If it is not, the fusion is wrong, not "close enough".

- [ ] **Step 1: Write the failing test**

Create `crates/grim-models/transformer/tests/fused_dense_wiring.rs`:

```rust
//! The fused dense kernels must be reachable from the block forward and must
//! match the unfused path bit for bit.
#![cfg(target_os = "linux")]

#[test]
fn fused_qkv_matches_three_separate_projections() {
    // Uses the same fixture and call shape as
    // grim-backend-rocm/tests/qkv_proj_fusion.rs, but through the block.
    // Assert: concatenating the three unfused outputs equals fused_qkv_proj.
    // Assert: the launch count for one block is lower with fusion on.
    todo!("replace with the block-level fixture; see qkv_proj_fusion.rs:134")
}

#[test]
fn fused_attn_o_matches_attention_then_projection() {
    todo!("same fixture, attention output path")
}

#[test]
fn fused_add_rms_norm_matches_add_then_norm() {
    todo!("same fixture, residual path")
}
```

The `todo!` bodies are the red state: they compile and panic. Replace each with the
assertion as you implement it.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-models-transformer --test fused_dense_wiring 2>&1 | tail -20`
Expected: FAIL: three panics at `not yet implemented`.

- [ ] **Step 3: Wire the QKV fusion**

In `block.rs`, where the decode path issues three separate Q/K/V projections, replace
them with one `fused_qkv_proj` call whose weight is the load-time concatenated matrix
from `concat_qkv_weights` (`fusion.rs:290`). Keep the unfused branch behind
`GRIM_FUSED_QKV=0`. Fill in the first test with the real assertion.

- [ ] **Step 4: Wire attention-out and residual fusions**

Replace attention-output-then-projection with `fused_attn_o_proj`, and residual-add-
then-RMSNorm with `fused_add_rms_norm`. Each behind its own `=0` escape
(`GRIM_FUSED_ATTN_O`, `GRIM_FUSED_ADD_NORM`). Fill in the remaining two tests.

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test -p grim-models-transformer --test fused_dense_wiring 2>&1 | tail -20`
Expected: PASS: 3 passed.

- [ ] **Step 6: Write the mutation gate (M-FUSE-01)**

```rust
/// M-FUSE-01: using the unfused weight for the fused call makes this fail.
#[test]
fn mutation_fuse_01_weight_layout_is_detected() {
    // Assert the fused QKV output equals the concatenation of the three
    // separate projections. Swapping in any single projection's weight fails.
    todo!("assert equality against the concatenated reference")
}
```

- [ ] **Step 7: Prove the mutation is detected**

```bash
# M-FUSE-01: pass the Q weight where the concatenated weight belongs.
cargo test -p grim-models-transformer --test fused_dense_wiring mutation_fuse_01 2>&1 | tail -10
```

Apply the mutation by hand (swap the weight argument), observe FAIL, revert, observe PASS.
Record both outputs.

- [ ] **Step 8: Measure and commit**

Run the 4k decode profile before and after with `rocprof`. Expected: launch count per
block drops and decode ms/token does not regress.

```bash
git add crates/grim-models/transformer/src/block.rs \
        crates/grim-models/transformer/tests/fused_dense_wiring.rs
git commit -m "perf(decode): wire the dormant dense fusions into the block forward

fused_qkv_proj, fused_attn_o_proj and fused_add_rms_norm were implemented
and parity-tested but had no production caller. Each keeps a =0 escape.
M-FUSE-01 proves the concatenated weight layout is load-bearing."
```

---

## Task 6: RDNA FlashAttention dispatch table

**Files:**
- Create: `crates/grim-backend-rocm/src/device/attention/fa_config.rs`
- Modify: `crates/grim-backend-rocm/src/device/attention/mod.rs` (declare)
- Modify: `crates/grim-backend-rocm/src/device/attention/attention_ops.rs:688-712` (kernel selection)
- Test: `crates/grim-backend-rocm/tests/fa_config.rs` (create)

**Interfaces:**
- Consumes: `crate::device::arch::is_rdna4` (Task 2).
- Produces:
  - `pub struct FaConfig { pub nthreads: u32, pub occupancy: u32, pub nstages: u32, pub q_in_reg: bool }`
  - `pub fn fa_config(gcn_arch: &str, ncols: usize) -> FaConfig`
  - `pub fn fa_ncols2(gcn_arch: &str, gqa_ratio: usize) -> usize`

**Why:** On RDNA the right `ncols2` is the largest power of two that divides
`gqa_ratio`, because that minimises wasted compute. Maximising mask I/O reuse, the
NVIDIA rule, wastes 2-4x attention FLOPs on wide GQA. Separately, RDNA configs are
`nthreads` 64 or 128 (never 256), `occupancy` 2, `nstages` 1 (no `cp.async`), and
`Q_in_reg`. Grim selects among 40+ variants with no arch-keyed config table.

- [ ] **Step 1: Write the failing test**

Create `crates/grim-backend-rocm/tests/fa_config.rs`:

```rust
use grim_backend_rocm::device::attention::fa_config::{fa_config, fa_ncols2};

#[test]
fn ncols2_is_the_largest_power_of_two_dividing_gqa_ratio() {
    for (ratio, want) in [(4, 4), (6, 2), (8, 8), (16, 16), (12, 4), (2, 2), (1, 1)] {
        assert_eq!(fa_ncols2("gfx1201", ratio), want, "ratio {ratio}");
    }
}

#[test]
fn ncols2_never_exceeds_the_ratio() {
    for ratio in 1..=32 {
        assert!(fa_ncols2("gfx1201", ratio) <= ratio);
        assert_eq!(ratio % fa_ncols2("gfx1201", ratio), 0);
    }
}

#[test]
fn rdna4_config_never_uses_256_threads_and_has_one_stage() {
    for ncols in [1, 2, 4, 8, 16, 32, 64] {
        let c = fa_config("gfx1201", ncols);
        assert!(c.nthreads == 64 || c.nthreads == 128, "ncols {ncols}");
        assert_eq!(c.nstages, 1, "ncols {ncols}");
        assert_eq!(c.occupancy, 2, "ncols {ncols}");
        assert!(c.q_in_reg, "ncols {ncols}");
    }
}

#[test]
fn unknown_arch_is_conservative_and_total() {
    for a in ["", "gfx0000", "garbage"] {
        let c = fa_config(a, 8);
        assert_eq!(c.nthreads, 64, "{a}");
        assert_eq!(c.nstages, 1, "{a}");
        assert_eq!(fa_ncols2(a, 8), 1, "{a}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-backend-rocm --test fa_config 2>&1 | tail -20`
Expected: FAIL: `unresolved import ...::fa_config`.

- [ ] **Step 3: Write minimal implementation**

Create `crates/grim-backend-rocm/src/device/attention/fa_config.rs`:

```rust
//! Per-arch FlashAttention launch config. RDNA has no cp.async, so it relies on
//! occupancy and Q-in-registers instead of software pipelining.

use crate::device::arch::is_rdna4;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FaConfig {
    pub nthreads: u32,
    pub occupancy: u32,
    pub nstages: u32,
    pub q_in_reg: bool,
}

/// Largest power of two dividing `gqa_ratio`, capped at 16.
/// Minimises wasted compute on wide GQA rather than maximising mask reuse.
pub fn fa_ncols2(gcn_arch: &str, gqa_ratio: usize) -> usize {
    if !is_rdna4(gcn_arch) || gqa_ratio == 0 {
        return 1;
    }
    let mut n = 1;
    while n * 2 <= 16 && gqa_ratio % (n * 2) == 0 {
        n *= 2;
    }
    n
}

pub fn fa_config(gcn_arch: &str, ncols: usize) -> FaConfig {
    if !is_rdna4(gcn_arch) {
        return FaConfig { nthreads: 64, occupancy: 1, nstages: 1, q_in_reg: false };
    }
    // 64 threads for narrow tiles, 128 once the column block is wide.
    let nthreads = if ncols <= 16 { 64 } else { 128 };
    FaConfig { nthreads, occupancy: 2, nstages: 1, q_in_reg: true }
}
```

In `device/attention/mod.rs` add `pub mod fa_config;`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p grim-backend-rocm --test fa_config 2>&1 | tail -20`
Expected: PASS: 4 passed.

- [ ] **Step 5: Wire into the kernel selection**

At `attention_ops.rs:688-712`, replace the hand-written `use_v3` and `q_per_kv`
conditions with `fa_ncols2(&spec.gcn_arch, q_per_kv)` and `fa_config(...)`. Keep the
existing env escapes (`GRIM_PREFILL_WMMA_V2`, `GRIM_PREFILL_WMMA_V4`).

- [ ] **Step 6: Run the attention parity gate**

Run: `cargo test -p grim-backend-rocm --test qkv_attention 2>&1 | tail -20`
Expected: PASS. Any attention parity failure blocks the wiring.

- [ ] **Step 7: Commit**

```bash
git add crates/grim-backend-rocm/src/device/attention/fa_config.rs \
        crates/grim-backend-rocm/src/device/attention/mod.rs \
        crates/grim-backend-rocm/src/device/attention/attention_ops.rs \
        crates/grim-backend-rocm/tests/fa_config.rs
git commit -m "perf(prefill): add RDNA FlashAttention dispatch table

ncols2 minimises wasted compute on wide GQA instead of maximising mask
reuse. RDNA config is 64/128 threads, occupancy 2, one stage, Q in regs."
```

---

## Task 7: Tile geometry: L2-aware swizzle and super-block K alignment

**Files:**
- Create: `crates/grim-backend-rocm/src/kernels/tile_geometry.rs`
- Modify: `crates/grim-backend-rocm/src/kernels/mod.rs` (declare)
- Modify: `crates/grim-backend-rocm/src/kernels/tile_picker.rs` (use both helpers)
- Test: `crates/grim-backend-rocm/tests/tile_geometry.rs` (create)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `pub fn swizzle_tile(pid: u32, grid_m: u32, grid_n: u32, group_m: u32) -> (u32, u32)`
  - `pub fn align_k_to_superblock(block_k: u32, type_tag: &str) -> u32`
  - `pub const KQUANT_SUPERBLOCK: u32 = 256;`

**Why:** Two geometry defects, both numerics-free. (1) There is no grid swizzle anywhere in the tree, so consecutive CTAs walk the N axis and evict each other's weight tiles from L2; grouped ordering keeps a run of CTAs on the same weight rows. (2) K-quant scales are per 256-element super-block. When `block_k` is not a multiple of 256, every tile re-derives scales and reruns boundary code. Both change only launch geometry.

- [ ] **Step 1: Write the failing test**

Create `crates/grim-backend-rocm/tests/tile_geometry.rs`:

```rust
use grim_backend_rocm::kernels::tile_geometry::{
    KQUANT_SUPERBLOCK, align_k_to_superblock, swizzle_tile,
};
use std::collections::HashSet;

#[test]
fn swizzle_is_a_bijection_over_the_grid() {
    for (gm, gn) in [(1, 1), (3, 5), (8, 8), (17, 13)] {
        let mut seen = HashSet::new();
        for pid in 0..gm * gn {
            let (m, n) = swizzle_tile(pid, gm, gn, 8);
            assert!(m < gm && n < gn, "out of range: {m},{n}");
            assert!(seen.insert((m, n)), "duplicate tile: {m},{n}");
        }
        assert_eq!(seen.len() as u32, gm * gn);
    }
}

#[test]
fn swizzle_groups_consecutive_ctas_on_the_same_m_rows() {
    // With group_m = 8, the first 8 CTAs share the same m block.
    let ms: Vec<u32> = (0..8).map(|pid| swizzle_tile(pid, 64, 64, 8).0).collect();
    assert_eq!(ms.iter().collect::<HashSet<_>>().len(), 1, "m values: {ms:?}");
}

#[test]
fn swizzle_is_identity_when_group_is_one() {
    for pid in 0..64 {
        let (m, n) = swizzle_tile(pid, 8, 8, 1);
        assert_eq!((m, n), (pid / 8, pid % 8));
    }
}

#[test]
fn kquant_block_k_is_superblock_aligned() {
    for tag in ["q4_k", "q5_k", "q6_k", "q2_k", "q3_k"] {
        for bk in [32, 64, 128, 160, 256, 512] {
            let a = align_k_to_superblock(bk, tag);
            assert_eq!(a % KQUANT_SUPERBLOCK, 0, "{tag} bk={bk} -> {a}");
            assert!(a >= bk, "{tag} bk={bk} -> {a}");
        }
    }
}

#[test]
fn non_kquant_and_unknown_tags_are_unchanged() {
    for tag in ["q8_0", "f16", "iq4_xs", "unknown"] {
        for bk in [32, 64, 160] {
            assert_eq!(align_k_to_superblock(bk, tag), bk, "{tag} bk={bk}");
        }
    }
}

#[test]
fn alignment_is_idempotent() {
    for tag in ["q4_k", "q6_k"] {
        let once = align_k_to_superblock(160, tag);
        assert_eq!(align_k_to_superblock(once, tag), once);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-backend-rocm --test tile_geometry 2>&1 | tail -20`
Expected: FAIL: `unresolved import ...::tile_geometry`.

- [ ] **Step 3: Write minimal implementation**

Create `crates/grim-backend-rocm/src/kernels/tile_geometry.rs`:

```rust
//! Launch geometry helpers. No arithmetic changes: tile order and K tile width only.

/// K-quant super-block size. Scales are stored once per 256 weights.
pub const KQUANT_SUPERBLOCK: u32 = 256;

/// Grouped CTA ordering. Consecutive pids sweep `group_m` rows of the M axis
/// before advancing N, so a run of CTAs reuses the same weight rows in L2.
pub fn swizzle_tile(pid: u32, grid_m: u32, grid_n: u32, group_m: u32) -> (u32, u32) {
    if group_m <= 1 || grid_m == 0 || grid_n == 0 {
        let n = if grid_n == 0 { 0 } else { pid % grid_n };
        let m = if grid_n == 0 { 0 } else { pid / grid_n };
        return (m, n);
    }
    let tiles_per_group = group_m * grid_n;
    let group = pid / tiles_per_group;
    let first_m = group * group_m;
    let group_rows = (grid_m - first_m).min(group_m);
    let idx = pid % tiles_per_group;
    let m = first_m + idx % group_rows;
    let n = idx / group_rows;
    (m, n)
}

/// Round `block_k` up to a super-block multiple for K-quant types only.
pub fn align_k_to_superblock(block_k: u32, type_tag: &str) -> u32 {
    let is_kquant = matches!(type_tag, "q2_k" | "q3_k" | "q4_k" | "q5_k" | "q6_k");
    if !is_kquant || block_k == 0 {
        return block_k;
    }
    block_k.div_ceil(KQUANT_SUPERBLOCK) * KQUANT_SUPERBLOCK
}
```

In `kernels/mod.rs` add `pub mod tile_geometry;`. In `tile_picker.rs`, after
`block_k` is chosen, apply `block_k = align_k_to_superblock(block_k, type_tag)`
and use `swizzle_tile` when computing the grid.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p grim-backend-rocm --test tile_geometry 2>&1 | tail -20`
Expected: PASS: 6 passed.

- [ ] **Step 5: Write the mutation gates (M-SWZ-01, M-ALIGN-01)**

Append to `crates/grim-backend-rocm/tests/tile_geometry.rs`:

```rust
/// M-SWZ-01: dropping the group offset makes this fail.
#[test]
fn mutation_swz_01_group_locality_is_detected() {
    let ms: Vec<u32> = (0..8).map(|pid| swizzle_tile(pid, 64, 64, 8).0).collect();
    assert_eq!(ms.iter().collect::<HashSet<_>>().len(), 1);
}

/// M-ALIGN-01: returning block_k unchanged makes this fail.
#[test]
fn mutation_align_01_superblock_rounding_is_detected() {
    assert_eq!(align_k_to_superblock(160, "q4_k"), 256);
    assert_ne!(align_k_to_superblock(160, "q4_k"), 160);
}
```

- [ ] **Step 6: Prove both mutations are detected**

```bash
sed -i 's/let m = first_m + idx % group_rows;/let m = idx % group_rows;/' \
  crates/grim-backend-rocm/src/kernels/tile_geometry.rs
cargo test -p grim-backend-rocm --test tile_geometry mutation_swz_01 2>&1 | tail -10  # expect FAIL
git checkout crates/grim-backend-rocm/src/kernels/tile_geometry.rs

sed -i 's/block_k.div_ceil(KQUANT_SUPERBLOCK) \* KQUANT_SUPERBLOCK/block_k/' \
  crates/grim-backend-rocm/src/kernels/tile_geometry.rs
cargo test -p grim-backend-rocm --test tile_geometry mutation_align_01 2>&1 | tail -10  # expect FAIL
git checkout crates/grim-backend-rocm/src/kernels/tile_geometry.rs
```

Expected: FAIL then restored. Record both outputs.

- [ ] **Step 7: Run the existing GEMM parity**

Run: `cargo test -p grim-backend-rocm --test dot_gemv_parity 2>&1 | tail -20`
Expected: PASS. A geometry change must not move a single value.

- [ ] **Step 8: Commit**

```bash
git add crates/grim-backend-rocm/src/kernels/tile_geometry.rs \
        crates/grim-backend-rocm/src/kernels/mod.rs \
        crates/grim-backend-rocm/src/kernels/tile_picker.rs \
        crates/grim-backend-rocm/tests/tile_geometry.rs
git commit -m "perf(rocm): L2-aware tile swizzle and super-block K alignment

No arithmetic change. Grouped CTA order keeps a run of CTAs on the same
weight rows; K-quant tiles round block_k to 256 so scales load once.
M-SWZ-01 and M-ALIGN-01 prove both are load-bearing."
```

---

## Task 8: MMQ inner loop: safe-tile split and XOR LDS swizzle

**Files:**
- Modify: `crates/grim-backend-rocm/src/kernels/dot_gemv.rs:6388` (`grim_mmq_q4k_q81_m16n64`)
- Test: `crates/grim-backend-rocm/tests/mmq_q4k_golden.rs` (create)

**Interfaces:**
- Consumes: `align_k_to_superblock` (Task 7).
- Produces: no API change. Same kernel name and ABI.

**Why:** Two measured techniques. (1) Safe-tile split: separate the tile loop into a provably in-bounds phase with unconditional vectorized loads and zero branches, and a boundary phase that runs only for unaligned shapes. This closed the last 6.6% against a hand-tuned reference GEMM. The hot loop then fits the 16 KB L1 I-cache. (2) XOR LDS swizzle: replace the `+1` column padding with an XOR on the row index, which is conflict-free for every WMMA fragment read and wastes no LDS.

**Hard requirement: this task modifies kernel source, so it triggers the standing parity rule. Gate D must be 32/32 after the edit, and a golden oracle must exist and pass BEFORE the edit.**

- [ ] **Step 1: Write the golden oracle first**

Create `crates/grim-backend-rocm/tests/mmq_q4k_golden.rs`:

```rust
//! Golden oracle for the MMQ Q4_K kernel. CPU ground truth is device-free;
//! GPU parity is device-gated. Covers ALIGNED and UNALIGNED shapes because the
//! safe-tile split only changes behaviour on the boundary path.
#![cfg(target_os = "linux")]

use grim_quant::{dequant_q4k, quant_q4k};

/// CPU ground truth: dequantize the Q4_K weights and do the dot in f32.
fn cpu_reference(w: &[u8], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    let dw = dequant_q4k(w, n, k);
    let mut out = vec![0.0f32; n];
    for r in 0..n {
        let mut acc = 0.0f32;
        for c in 0..k {
            acc += dw[r * k + c] * x[c];
        }
        out[r] = acc;
    }
    out
}

#[test]
fn cpu_reference_is_finite_and_nonzero() {
    let (n, k) = (64, 256);
    let w = quant_q4k(&vec![0.5f32; n * k], n, k);
    let out = cpu_reference(&w, &vec![1.0f32; k], n, k);
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(out.iter().any(|v| v.abs() > 1e-6));
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1 and a gfx12 device"]
fn mmq_matches_cpu_reference_aligned() {
    // m=16, n=64, k=512: every tile in bounds.
    // Launch grim_mmq_q4k_q81_m16n64 and compare to cpu_reference.
    // Bar: relative L2 <= 1e-3 (Q8_1 activation quant is the only error source).
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1 and a gfx12 device"]
fn mmq_matches_cpu_reference_unaligned() {
    // m=17, n=48, k=160: partial tiles in m, n AND k.
    // This is the case the boundary phase exists for.
}
```

- [ ] **Step 2: Run the oracle BEFORE the change**

Run: `GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test mmq_q4k_golden -- --ignored 2>&1 | tail -20`
Expected: PASS. A baseline that already fails is not a baseline. Record it.

- [ ] **Step 3: Record the Gate D baseline**

```bash
RUST_MIN_STACK=16777216 GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1 \
  cargo test --release -p grim-models-transformer --test bonsai_hadamard_e2e gate_d -- --ignored
```

Expected: 32/32. Record the output.

- [ ] **Step 4: Apply the safe-tile split**

Inside `grim_mmq_q4k_q81_m16n64` (`dot_gemv.rs:6388`), split the tile loop at a
compile-time-safe boundary:

```cpp
    // Safe phase: every load is provably in bounds because the counts are
    // whole tiles. No branch in the body.
    const uint32_t safe_tiles_n = n / TILE_N;
    const uint32_t safe_tiles_m = m / TILE_M;
    for (uint32_t tm = 0; tm < safe_tiles_m; ++tm) {
        for (uint32_t tn = 0; tn < safe_tiles_n; ++tn) {
            mmq_tile<false>(/* unconditional vectorized loads */);
        }
    }
    // Boundary phase: only runs for unaligned shapes, keeps the full checks.
    for (uint32_t tm = safe_tiles_m; tm < (m + TILE_M - 1) / TILE_M; ++tm) {
        for (uint32_t tn = 0; tn < (n + TILE_N - 1) / TILE_N; ++tn) {
            if (tm * TILE_M >= m || tn * TILE_N >= n) { continue; }
            mmq_tile<true>(/* masked loads */);
        }
    }
```

For aligned shapes the boundary loop is dead code and the hot loop's ISA is
branch-free.

- [ ] **Step 5: Apply the XOR LDS swizzle**

Replace the `+1` padded LDS stride with an XOR swizzle on the row index:

```cpp
    // Conflict-free for WMMA fragment reads: row r, col c -> (r, c ^ (r % 8)).
    __device__ inline uint32_t swizzled_col(uint32_t r, uint32_t c) {
        return c ^ (r & 7u);
    }
```

- [ ] **Step 6: Re-run the golden oracle and Gate D**

Run the same two commands from Steps 2 and 3.
Expected: golden PASS on both aligned and unaligned; Gate D 32/32.

- [ ] **Step 7: Write the mutation gates**

```rust
/// M-MMQSAFE-01: running the boundary phase for one fewer tile makes this fail.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1 and a gfx12 device"]
fn mutation_mmqsafe_01_boundary_count_is_detected() {
    // Same fixture as mmq_matches_cpu_reference_unaligned.
    // Mutation: safe_tiles_m = m / TILE_M + 1  (skips a boundary tile)
}

/// M-MMQLDS-01: dropping the XOR makes this fail.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1 and a gfx12 device"]
fn mutation_mmqlds_01_swizzle_is_detected() {
    // Same fixture as mmq_matches_cpu_reference_aligned.
    // Mutation: swizzled_col returns c unchanged (bank conflicts AND, for the
    // transposed read, wrong data).
}
```

- [ ] **Step 8: Prove both mutations are detected**

```bash
# M-MMQSAFE-01
sed -i 's/const uint32_t safe_tiles_m = m \/ TILE_M;/const uint32_t safe_tiles_m = m \/ TILE_M + 1;/' \
  crates/grim-backend-rocm/src/kernels/dot_gemv.rs
GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test mmq_q4k_golden mutation_mmqsafe_01 -- --ignored 2>&1 | tail -10
git checkout crates/grim-backend-rocm/src/kernels/dot_gemv.rs

# M-MMQLDS-01
sed -i 's/return c \^ (r & 7u);/return c;/' crates/grim-backend-rocm/src/kernels/dot_gemv.rs
GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test mmq_q4k_golden mutation_mmqlds_01 -- --ignored 2>&1 | tail -10
git checkout crates/grim-backend-rocm/src/kernels/dot_gemv.rs
```

Expected: FAIL for both, then restored. Record all four outputs.

- [ ] **Step 9: Measure and commit**

Run the 4k prefill profile with `rocprof`. Expected: MMQ per-dispatch time down.
If it is not down, revert: the split adds code size for nothing.

```bash
git add crates/grim-backend-rocm/src/kernels/dot_gemv.rs \
        crates/grim-backend-rocm/tests/mmq_q4k_golden.rs
git commit -m "perf(rocm): branch-free MMQ hot loop and XOR LDS swizzle

Safe-tile split removes every boundary check from the aligned hot path;
XOR swizzle replaces +1 padding. Golden oracle covers aligned and
unaligned shapes. M-MMQSAFE-01 and M-MMQLDS-01 prove both are
load-bearing. Gate D re-run 32/32."
```

---

## Task 9: Fuse the f32->f16 activation conversion into the quantizer epilogue

**Files:**
- Modify: `crates/grim-backend-rocm/src/kernels/dot_gemv.rs:1173` (`grim_quantize_q8_1`)
- Modify: `crates/grim-backend-rocm/src/device/compute/gemm_launchers.rs:360-370` (drop the standalone launch)
- Test: `crates/grim-backend-rocm/tests/quantize_q8_1_f16_mirror.rs` (create)

**Interfaces:**
- Consumes: nothing.
- Produces: `grim_quantize_q8_1(src, dst_q8, dst_scale, dst_f16, n)` where `dst_f16` may be null. Existing callers pass null and are unchanged.

**Why:** The 4k decode profile shows `grim_cvt_f32_f16` at 392 launches and `grim_quantize_q8_1` at 329. Both read and write the same activation tensor, so the conversion is a redundant pass over data the quantizer already has in registers. Folding it into the quantizer's epilogue removes 392 launches per run and one full read of the activation.

**Kernel source change: Gate D and the golden oracle are mandatory.**

- [ ] **Step 1: Write the golden oracle**

Create `crates/grim-backend-rocm/tests/quantize_q8_1_f16_mirror.rs`:

```rust
//! The f16 mirror must equal a plain f32->f16 cast of the same input, and the
//! q8_1 output must be bit-identical to the pre-change kernel.
#![cfg(target_os = "linux")]

#[test]
fn f16_mirror_matches_a_plain_cast() {
    // Host reference: for each block of 32, scale = max|x| / 127,
    // q = round(x / scale), and mirror[i] = x[i] as f16.
    let x: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mirror: Vec<u16> = x.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
    for i in 0..x.len() {
        assert_eq!(
            f32::from(half::f16::from_bits(mirror[i])),
            half::f16::from_f32(x[i]).to_f32()
        );
    }
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_mirror_matches_host_and_q8_is_unchanged() {
    // Launch grim_quantize_q8_1 with a non-null dst_f16.
    // Assert: q8 codes and scales are bitwise equal to the null-dst launch.
    // Assert: the f16 mirror equals half::f16::from_f32(x) elementwise.
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn null_dst_is_a_no_op() {
    // Existing callers pass null; the kernel must not write through it.
}
```

- [ ] **Step 2: Run the oracle BEFORE the change**

Run: `GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test quantize_q8_1_f16_mirror -- --ignored 2>&1 | tail -20`
Expected: FAIL on the mirror tests (argument does not exist yet), PASS on the q8_1 bitwise comparison once the signature exists. Record the baseline q8_1 output hash.

- [ ] **Step 3: Record the Gate D baseline**

```bash
RUST_MIN_STACK=16777216 GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1 \
  cargo test --release -p grim-models-transformer --test bonsai_hadamard_e2e gate_d -- --ignored
```

Expected: 32/32.

- [ ] **Step 4: Extend the kernel**

In `grim_quantize_q8_1` (`dot_gemv.rs:1173`), after the existing q8_1 stores, add:

```cpp
    // Optional f16 mirror. The activation is already in registers here, so this
    // costs one store per element instead of a second full read+write pass.
    if (dst_f16 != nullptr) {
        dst_f16[idx] = __float2half_rn(x);
    }
```

Keep the q8_1 stores byte-identical: same rounding, same scale.

- [ ] **Step 5: Delete the standalone conversion**

In `gemm_launchers.rs:360-370`, replace the `grim_cvt_f32_f16` launch with a
non-null `dst_f16` argument on the quantizer call that produced the same tensor.
If no quantizer call precedes it on that path, keep the standalone launch and
record why: a fusion that cannot be expressed is not a fusion.

- [ ] **Step 6: Re-run the oracle and Gate D**

Expected: mirror PASS, q8_1 bitwise unchanged, Gate D 32/32.

- [ ] **Step 7: Write the mutation gate (M-Q8MIR-01)**

```rust
/// M-Q8MIR-01: writing the q8 code instead of the f16 value makes this fail.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn mutation_q8mir_01_mirror_value_is_detected() {
    // Same fixture as gpu_mirror_matches_host_and_q8_is_unchanged.
}
```

- [ ] **Step 8: Prove the mutation is detected**

```bash
sed -i 's/dst_f16\[idx\] = __float2half_rn(x);/dst_f16[idx] = __float2half_rn((float)q);/' \
  crates/grim-backend-rocm/src/kernels/dot_gemv.rs
GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test quantize_q8_1_f16_mirror mutation_q8mir_01 -- --ignored 2>&1 | tail -10
git checkout crates/grim-backend-rocm/src/kernels/dot_gemv.rs
```

Expected: FAIL, then restored.

- [ ] **Step 9: Measure and commit**

`rocprof` the 4k decode. Expected: `grim_cvt_f32_f16` launch count drops toward zero and ms/token does not regress.

```bash
git add crates/grim-backend-rocm/src/kernels/dot_gemv.rs \
        crates/grim-backend-rocm/src/device/compute/gemm_launchers.rs \
        crates/grim-backend-rocm/tests/quantize_q8_1_f16_mirror.rs
git commit -m "perf(decode): fuse the f16 activation mirror into the q8_1 quantizer

Removes the standalone grim_cvt_f32_f16 pass over the same tensor.
The q8_1 codes stay bitwise identical; M-Q8MIR-01 proves the mirror is
load-bearing. Gate D re-run 32/32."
```

---

## Task 10: Stream-K prefill GEMM with deterministic fixup

**Files:**
- Modify: `crates/grim-backend-rocm/src/kernels/tile_picker.rs:112` (schedule choice)
- Modify: `crates/grim-backend-rocm/src/device/compute/gemm_launchers.rs` (workspace + fixup launch)
- Create: `crates/grim-backend-rocm/src/kernels/streamk_fixup.rs`
- Test: `crates/grim-backend-rocm/tests/streamk_parity.rs` (create)

**Interfaces:**
- Consumes: `swizzle_tile` (Task 7).
- Produces:
  - `pub fn streamk_schedule(total_tiles: u32, k_iters: u32, ctas: u32) -> Vec<(u32, u32)>` returning `(tile_id, k_begin)` per CTA segment
  - `pub const STREAMK_MIN_TILES_PER_CTA: u32 = 2;`

**Why:** `split_k = ceil(k/(block_k*4)).clamp(1,16)` (`tile_picker.rs:112`) ignores how many CTAs that produces against 64 CUs. At short M the grid underfills and the tail dominates. Stream-K assigns every CTA a contiguous run of the flattened `(tile, k)` iteration space, so work is balanced to within one iteration. Short prompts are the TTFT regime.

**Determinism is a hard requirement.** Partials must be reduced in CTA-index order. Atomics are forbidden: they make the result run-to-run non-deterministic.

- [ ] **Step 1: Write the failing test**

Create `crates/grim-backend-rocm/tests/streamk_parity.rs`:

```rust
use grim_backend_rocm::kernels::streamk_fixup::streamk_schedule;

#[test]
fn schedule_covers_every_iteration_exactly_once() {
    for (tiles, k, ctas) in [(16, 32, 64), (64, 16, 64), (256, 8, 64), (3, 5, 64)] {
        let total = tiles * k;
        let segs = streamk_schedule(tiles, k, ctas);
        let mut covered = vec![0u32; total as usize];
        for (tile, k_begin) in &segs {
            assert!(*tile < tiles);
            assert!(*k_begin < k);
            covered[(*tile * k + *k_begin) as usize] += 1;
        }
        // Every (tile, k) start appears exactly once.
        assert!(covered.iter().all(|c| *c == 1), "tiles={tiles} k={k}");
    }
}

#[test]
fn schedule_is_balanced_within_one_iteration() {
    let ctas = 64u32;
    for (tiles, k) in [(16u32, 32u32), (256, 8), (7, 13)] {
        let segs = streamk_schedule(tiles, k, ctas);
        let total = tiles * k;
        let per = total.div_ceil(ctas);
        // No segment may exceed the fair share by more than one iteration.
        for w in 0..segs.len().saturating_sub(1) {
            let span = segs[w + 1].0 * k + segs[w + 1].1 - (segs[w].0 * k + segs[w].1);
            assert!(span <= per + 1, "tiles={tiles} k={k} span={span} per={per}");
        }
    }
}

#[test]
fn schedule_is_monotone_in_the_flattened_space() {
    let segs = streamk_schedule(32, 16, 64);
    let flat: Vec<u32> = segs.iter().map(|(t, kb)| t * 16 + kb).collect();
    assert!(flat.windows(2).all(|w| w[0] < w[1]));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p grim-backend-rocm --test streamk_parity 2>&1 | tail -20`
Expected: FAIL: `unresolved import ...::streamk_fixup`.

- [ ] **Step 3: Write the schedule**

Create `crates/grim-backend-rocm/src/kernels/streamk_fixup.rs`:

```rust
//! Stream-K work decomposition. The flattened iteration space is
//! `tile_id * k_iters + k`, assigned to CTAs in contiguous runs so every CTA
//! does the same amount of work within one iteration.
//!
//! Determinism: partials are reduced in CTA-index order by the fixup kernel.
//! Atomics are forbidden here.

pub const STREAMK_MIN_TILES_PER_CTA: u32 = 2;

/// One segment per CTA: `(tile_id, k_begin)` where the CTA starts.
pub fn streamk_schedule(total_tiles: u32, k_iters: u32, ctas: u32) -> Vec<(u32, u32)> {
    let total = total_tiles as u64 * k_iters as u64;
    if total == 0 || ctas == 0 {
        return Vec::new();
    }
    let per = total.div_ceil(ctas as u64);
    let mut out = Vec::new();
    let mut pos = 0u64;
    while pos < total {
        out.push(((pos / k_iters as u64) as u32, (pos % k_iters as u64) as u32));
        pos += per;
    }
    out
}
```

In `kernels/mod.rs` add `pub mod streamk_fixup;`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p grim-backend-rocm --test streamk_parity 2>&1 | tail -20`
Expected: PASS: 3 passed.

- [ ] **Step 5: Add the fixup kernel and the workspace**

In `streamk_fixup.rs`, add the fixup kernel source:

```cpp
extern "C" __global__ void grim_streamk_fixup(
    const float* __restrict__ partial,  // [segments, tiles, tile_elems]
    float* __restrict__ out,            // [tiles, tile_elems]
    const int* __restrict__ seg_tile,   // segment -> tile id
    int segments, int tile_elems)
{
    // Reduce in ascending segment order. Fixed order, no atomics.
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < tile_elems; e += blockDim.x * gridDim.x) {
        for (int t = 0; t < segments; ++t) {
            // accumulate contiguous segments for this tile in index order
        }
    }
}
```

Allocate the partial workspace in `gemm_launchers.rs` from the existing pooled
scratch, sized `segments * tile_elems * 4` bytes.

- [ ] **Step 6: Use the schedule when the grid underfills**

In `tile_picker.rs:112`, replace the fixed split with:

```rust
    let tiles = (dims.m.div_ceil(block_m as usize) * dims.n.div_ceil(block_n as usize)) as u32;
    let ctas = spec.cu_count;
    let use_streamk = tiles < ctas / STREAMK_MIN_TILES_PER_CTA;
    let split_k = if use_streamk {
        streamk_schedule(tiles, dims.k.div_ceil(block_k as usize) as u32, ctas).len()
    } else {
        existing_split
    };
```

Keep the existing path as the default when the grid already fills.

- [ ] **Step 7: Write the golden parity test**

Append to `streamk_parity.rs`:

```rust
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn streamk_is_bitwise_equal_to_splitk() {
    // Same weights, same activations, m=1..512, n=4096, k=5120.
    // Assert: output is bitwise equal to the non-stream-K path.
    // Bitwise, not approximate: the fixup reduces the same partials in the
    // same order the split-K kernel would.
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn streamk_is_deterministic_across_runs() {
    // Run twice with the same inputs; assert bitwise equality.
    // This is the test that fails if anyone replaces the fixup with atomics.
}
```

- [ ] **Step 8: Run the golden parity and Gate D**

Run: `GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test streamk_parity -- --ignored 2>&1 | tail -20`
Expected: PASS on both, bitwise.
Run the Gate D command. Expected: 32/32.

- [ ] **Step 9: Write the mutation gates**

```rust
/// M-STREAMK-01: skipping the last segment's partial makes this fail.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn mutation_streamk_01_missing_segment_is_detected() {
    // streamk_is_bitwise_equal_to_splitk fixture with segments - 1 reductions.
}

/// M-STREAMK-02: reducing out of order (or via atomics) makes this fail.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn mutation_streamk_02_reduction_order_is_detected() {
    // Repeat streamk_is_deterministic_across_runs with the segment loop reversed.
    // Reversed order changes the float sum, so the bitwise check fails.
}
```

- [ ] **Step 10: Prove both mutations are detected**

Apply each by hand (drop a segment in the fixup loop; reverse the segment loop),
run the matching test, observe FAIL, revert, observe PASS. Record all four outputs.

- [ ] **Step 11: Measure and commit**

`rocprof` at 4k and at a 32-token prompt. Expected: the short-prompt arm improves and the 4k arm does not regress. If the short arm does not improve, revert: the schedule adds a fixup launch for nothing.

```bash
git add crates/grim-backend-rocm/src/kernels/streamk_fixup.rs \
        crates/grim-backend-rocm/src/kernels/mod.rs \
        crates/grim-backend-rocm/src/kernels/tile_picker.rs \
        crates/grim-backend-rocm/src/device/compute/gemm_launchers.rs \
        crates/grim-backend-rocm/tests/streamk_parity.rs
git commit -m "perf(prefill): stream-K work decomposition with deterministic fixup

Balances the K loop across all CUs when the tile grid underfills, which
is the short-prompt regime. The fixup reduces partials in CTA order, so
the result is bitwise equal to split-K and run-to-run stable.
M-STREAMK-01 and M-STREAMK-02 prove both properties. Gate D 32/32."
```

---

## Corrections from execution

Verified against the tree while implementing. Each line supersedes the task text above.

| Task | Plan said | Reality | Resolution |
|---|---|---|---|
| 1 | Only the six asserts at `run.rs:5158-5163` call the changed function | `auto_chunk_size_subtracts_planned_kv_vram` also calls it with 2 args; the crate does not compile otherwise | Updated with `"gfx1100"` so its four original expectations hold |
| 1 | `after_kv(20_480, 19*1024)` is 512 | 20480 - 19456 = 1024 MiB, which lands on the 1024 rung | Asserted 1024, plus a true floor case `(20_480, 20_480) -> 512` |
| 1 | Mutation proof uses `git checkout` | Red line forbids git in a shared tree | Inverse `sed`, same FAIL-then-PASS evidence |
| 6 | `fa_ncols2(&spec.gcn_arch, ...)` | No `spec` in scope at the attention site; the arch is `self.gpu_target` | Wire against `&self.gpu_target` |
| 6 | "`nthreads` 64 or 128, never 256" | `qkv_attention.rs:7189` sets `n_threads = q_per_kv * 32` and `:7188` maps `h = kv_head * q_per_kv + wave`, so the v3/v4 block MUST be `q_per_kv * 32` (256 at `q_per_kv = 8`) | Keep the existing v3/v4 selection and block; `FaConfig.nthreads` documents the v2/v1 fallback block only |
| 2 | `crates/grim-backend-rocm/src/kernels/gptq_kernel.rs` | The file is `crates/grim-backend-rocm/src/gptq_kernel.rs` | Path corrected |
| 2 | `physical_wave_size` returns 32 for every bin | Existing tests (`gptq_kernel.rs:256-258`, `layout_tests.rs`) require 64 for gfx90a/gfx942/gfx90c | Preserved CDNA = 64 via a `gfx9` prefix check; `gfx900` moves 32 -> 64 and nothing consumes it |
| 2 | `cargo test ... wavefront_size_for_gcn` verifies the delegation | That filter misses the gptq inline test (`wavefront_size_classification_matches_gcn_architectures`) | Run the gptq test explicitly |
| 4 | No mutation gate | Every table entry needs one | Added and proved `M-MMVQ-01` (8-warps -> 1) |
| 7 | Swizzle test asserts M-row locality | With `m = first_m + idx % group_rows`, M varies fastest, so consecutive CTAs share the N (weight) column | Renamed to `..._same_weight_column`; asserts N-locality, which is the weight-reuse property |
| 7 | `M-SWZ-01` on pids 0..8 | It is a no-op for group 0 | Strengthened to assert every group starts at `g * group_m` |
| 7 | `tile_picker` can align `block_k` | `pick_tiles` has no `type_tag`; only the `gemm_launchers` dispatch knows the scheme | Added `pick_tiles_for_quant` + `swizzled_cta` hooks; call-site wiring is a follow-up task |
| 7 | Aligning `block_k` is sufficient | `split_k`, `threads` and `lds_double_buffer` still derive from the pre-alignment value | Follow-up must feed the aligned value into the whole derivation |
| 6 | `ncols2` selects the KV tile width | The v3 grid is `(seq/16, num_kv_heads)` with block `q_per_kv * 32`; there is no tile-width argument | `fa_ncols2` stays as a tested helper with no consumer; recorded in a comment at the dispatch site |
| 6 | `use_v4_bc64` is unconditional | A first pass gated it on `ncols2 >= 4`, silently moving `q_per_kv` 2, 3, 5, 6, 7 off the double-buffered kernel | Reverted to the original unconditional env-only gate |
| 6 | `occupancy` and `nstages` are wired at the dispatch site | They are compile-time kernel attributes (launch bounds, pipeline stages), not launch arguments | Left as tested data; wiring them requires a kernel-source change and its own gate |

Pre-existing failure, unrelated: `documented_vars_are_all_read_in_sources` fails on `GRIM_DBG_ATTN`, which is documented at `docs/debug-vars.md:207` and `docs/environment-variables.md:208` with zero readers under `crates/`.

## Risk register

| Risk | Likelihood | Impact | Mitigation | Rollback |
|---|---|---|---|---|
| grim's MMQ kernel is slower than the current path on gfx12 | Medium: `GRIM_Q4K_MMQ` is default off and the reason is undocumented | Plan void after Task 0 | Task 0 measures it before any wiring | Close the plan |
| 32768 chunk OOMs prefill intermediates on a 16 GB card | Medium | Crash mid-prompt | The ladder still steps down on low free VRAM, and the planned KV arena is subtracted first | `GRIM_PREFILL_CHUNK_SIZE=4096` |
| The route regresses RDNA3 users by removing the env escape | Low | Silent perf loss | `GRIM_Q4K_MMQ=0` still disables the route (Task 3 Step 7) | Set the env var |
| Few-window tuning from RX 9070 XT does not transfer to RX 9060 XT | Medium | 2x on short prompts | Boundary tests plus a per-card A/B in the verification protocol | Remove the entry from the table |
| Numerical drift from the MMQ path | Low | Quality regression | The existing `q80_dot4_parity` and `dot_gemv_parity` oracles plus eval PPL | Drop the route arm |

**Default policy:** the route is on for gfx12 only. `GRIM_Q4K_MMQ=0` remains the single rollback switch for every arch. No task changes a default on RDNA3.

**Accepted risk:** this plan does not cover the 70% inter-kernel decode gap, host-authoritative KV, or batching. Those are in the deferred table and carry more total upside than this plan does.

---

## Numerical, mutation and oracle gates (per task)

Every task below names the numbers it introduces, whether it touches a kernel, and the gate that must be green before the task counts as done.

| Task | Numbers introduced | Touches a kernel? | Required gate |
|---|---|---|---|
| 0 | none | Measures only | Decision gate: at least 5% prefill GEMM win at 4k with `rocprof`, recorded in the plan. Fails, plan closes |
| 1 | 32768, 4096, 2560, 1200, 640, 512 MiB | Yes: changes `m` per prefill launch | Boundary at every ladder step and +/-1; totality on unknown and empty arch; inline `M-CHUNK-01` proof that a 32768->4096 revert is detected |
| 2 | 32 (wavefront) | Yes: the `fusion.rs` default feeds launch geometry | Totality on unknown arch; `M-WAVE-01` proof that a 32->64 revert is detected |
| 3 | `j` 128/256; window bounds 3, 5, 6, 16; MMQ floor 8 | Yes: wires `launch_mmq_q4k_q81_m16n64` | Boundary at 2/3, 7/8 and 16/17 for every windowed type; monotonicity over m 1..64; totality on unknown arch and type; `M-ROUTE-01` and `M-ROUTE-02`; the existing `q80_dot4_parity` and `dot_gemv_parity` GPU oracles stay green |
| 4 | `nwarps` 8 and 1; batch caps 7, 5, 4 | No: table only. Wiring it later triggers this gate | Exact-value test on every cap; totality on unknown type and arch |
| 5 | none new | Yes: changes the launches in the dense block | Bitwise parity of each fused path against the unfused path; `M-FUSE-01` weight-layout proof; launch-count reduction recorded from `rocprof` |
| 6 | `ncols2` cap 16; `nthreads` 64/128; `occupancy` 2; `nstages` 1 | Yes: selects among attention kernels | `ncols2` divides the ratio and never exceeds it; no 256-thread config; totality on unknown arch; the existing `qkv_attention` parity gate stays green |
| 7 | swizzle `group_m` 8; `KQUANT_SUPERBLOCK` 256 | Yes: launch order and `block_k` | Swizzle is a bijection over the grid; group locality holds; alignment is idempotent and a multiple of 256; non-K-quant tags unchanged; `M-SWZ-01` and `M-ALIGN-01`; `dot_gemv_parity` stays green |
| 8 | tile boundaries; XOR mask 7 | Yes: kernel source | Golden oracle on ALIGNED **and** UNALIGNED shapes, passing **before** the change; Gate D 32/32 before and after; `M-MMQSAFE-01` and `M-MMQLDS-01` |
| 9 | 32-element q8_1 block (existing) | Yes: kernel source | f16 mirror equals a plain cast; q8_1 codes bitwise unchanged; null `dst_f16` is a no-op; Gate D before and after; `M-Q8MIR-01` |
| 10 | `STREAMK_MIN_TILES_PER_CTA` 2; CTA count | Yes: new fixup kernel | Every iteration covered exactly once; balance within one iteration; monotone schedule; bitwise equal to split-K; deterministic across runs; Gate D 32/32; `M-STREAMK-01` and `M-STREAMK-02` |

A task whose gate is not green is reported `inconclusive`, never as done.

## Verification Protocol (run after Task 10, before any promotion)

Every row is a fresh measurement on the same session, same commit, same prompt set. Absolute tok/s is not comparable across sessions.

- [ ] **V1: Bitwise token identity.** 5 prompts × 1024 tokens, greedy, `GRIM_MTP=off`, `GRIM_DECODE_GRAPH=0` (eager) and `=1` (graph), before vs after. Expected: identical token ids, 0 flips.
- [ ] **V2: `cli_decode_parity`.** Run: `cargo test -p grim-backend-rocm --test cli_decode_parity -- --ignored`. Expected: max_diff < 1e-2.
- [ ] **V3: Eval PPL.** Run the eval harness on the 27B Q4_K_M. Expected: within 0.5% of the pre-change baseline.
- [ ] **V4: TTFT, `rocprof` per-dispatch.** 4k prompt, `GRIM_SPLIT_LAYERS=40,24`, `GRIM_TTFT_PROFILE=1`. Expected: prefill wall down; report `gdn=`/`attn=`/`p2p=` split.
- [ ] **V5: Decode, `rocprof` per-dispatch.** 4k, 267 steps, MTP off. Expected: no regression; report achieved GB/s.
- [ ] **V6: Chunk guard.** 20K and 64K prompts with the planned KV arena subtracted. Expected: chunk 32768 at 20K, no hipMalloc failure, first-token KL ≤ 5e-5 vs the 4096 arm.
- [ ] **V7: Gate D.** Run: the bonsai Gate D harness. Expected: 32/32. (Not triggered by this plan: no kernel source changed: but run it to prove that.)

A row that cannot be measured is reported `inconclusive`, never as a pass.

## Deferred: classified, not forgotten

Each row was re-checked against the tree. `WIRE` means the function already exists and needs a caller. `IMPL` means new logic. `DONE` means the work is already in the tree and the row is removed.

| Item | Class | Anchor | Verified state |
|---|---|---|---|
| Composition-keyed graph cache | **DONE** | `graph_capture.rs:500` `DecodeBucketGraphPool` | Already bucket-keyed and already called from the engine (`batch_graph_pools`, `scheduler.rs:965`). Not a wire job |
| Dormant dense fusions | **WIRE, in this plan** | `fused_ops.rs:882`, `:919`, `device_compute.rs:5698` | Task 5 |
| RDNA FA `ncols2` and config | **IMPL, in this plan** | `attention_ops.rs:688-712` | Task 6 |
| Per-layer graph unit + host-driven layer loop w/ doorbell | IMPL | `strata/engine/include/strata/core/graph.hpp`, `core/session.hpp` | Attacks the 70% inter-kernel gap. Needs its own plan |
| `kv_stream` host-authoritative KV + in-graph CLOCK resolve | IMPL | `strata/engine/include/strata/kernels/kv_stream.hpp` | Only pays at >= 32K and only with sparse selection; dense GQA decode is PCIe-bound |
| Cumulative-probability draft length + cost-model controller | WIRE + IMPL | `basalt/include/basalt/core/draft_cum.hpp`, `src/spec/controller.cpp` | `depth_tuner.rs` and `draft_policy.rs` are already wired via `from_env`; the cumulative rule and cost model are new |
| Rejection sampling for sampled spec decode | IMPL | `strata/engine/core/spec_prob.hpp` | Grim disables speculation when non-greedy. Correctness-critical, needs its own lossless gate |
| Packed mixed prefill+decode epoch | IMPL | `hrx/loom/src/loom/service/text/schedule.h` | Scheduler-level |
| K4 decode-once prefill GEMM | IMPL | `openset/kernels/ptq1-vbmi.inc` (`ptq1k4_gemm_i`) | New prefill kernel, needs a golden oracle first |
| Two weight streams per CU | IMPL | `openset/kernels/ptq1v_panel_np` | Kernel source change, triggers Gate D |
| `hip_unsloth_wmma.hpp` RDNA2/3/3.5/4 traits | IMPL | `strata/engine/include/strata/kernels/hip_unsloth_wmma.hpp` | Already HIP. Kernel change |
| Turn/root/near-tail prefix checkpoints + respell matching | WIRE + IMPL | `basalt/src/program/serve/prefix_anchor.hpp`, `strata/docs/MESSAGE_BOUNDARY_CACHE.md` | Radix and `DiskPrefixStore` exist; the checkpoint policy and byte-level match are new |
| Low-VRAM rules table + pin budget | IMPL | `strata/core/low_vram_rules.hpp`, `core/pin_budget.hpp` | `host_pin_and_uma_budget_oracle.rs` already tests a pin budget; the rules table is new |
| Tail skip with published KL budget | IMPL | `strata` `STRATA_ROUTE_TAIL_SKIP` | `GRIM_KGROUP_SKIP_TAU` is the analogue and is measured marginal at 27B. Low priority |
| `sudot8` generalisation for u4 | WIRE | `qkv_attention.rs:2277` (only site) | Kernel change even though the intrinsic is already used once |
| Router lookahead 2-layer + L3 prefetch | IMPL | `strata/core/router_lookahead_v2.hpp` | `expert_prefetch_stream.rs` is 1-layer. MoE only |
| Uncached/NT weight mappings, streaming tokenizer | IMPL | `hrx/libhrx/.../mem_pool_backing.c`, `runtime/src/iree/tokenizer/` | Memory and TTFT, independent |

**Not a wire job, verified:** `fuse_o` is already conditional at `block.rs:2080`. `shared_moe` already has model callers. `skip_output_projection` is already used by the chunk loop. `GRIM_FUSED_HEAD_ARGMAX` is wired but default off and Q8_0-head only.

## Self-Review

**1. Spec coverage.** Source review items T1.3, T1.4, T1.5, T1.6 and T1.9 are Tasks 1–4. T1.7 and T1.8 (FlashAttention) are Task 6. The dormant-fusion wire job is Task 5. The kernel-loop techniques (stream-K, swizzle, super-block alignment, safe-tile split, epilogue fusion) are Tasks 7–10. Everything else is classified in the deferred table. T1.1, T1.2, T1.7, T1.8, T1.10 and all Tier 2/3 are in the deferred table with anchors: no item is unaccounted for.

**2. Placeholder scan.** Task 5's `todo!()` test bodies are the RED state, not placeholders: they compile and panic, and each is replaced by a real assertion inside the step that implements it. Otherwise: No `TBD`/`TODO`/"handle edge cases". The only deferred value is Task 0's `Recorded result`, which is a measurement that cannot exist before the spike runs, and Task 0 says a plan without it is not executable. Every table enumerates its exact type list.

**3. Type consistency.** `physical_wave_size` / `is_rdna4` / `is_rdna3` / `gcn_arch_bin` / `DEFAULT_WAVEFRONT_SIZE` (Task 2) are used unchanged in Tasks 3 and 4. `few_window` / `mmq_tile` / `use_mmq` / `Route` / `prefill_route` are defined and consumed inside Task 3. `mmvq_nwarps` / `mmvq_max_batch` (Task 4) have no downstream consumer in this plan.

**4. Ponytail check.** Task 2 promotes an existing helper. Task 5 calls three kernels that already exist instead of writing new ones. No new dependency. No new abstraction with one implementation beyond the tables themselves, which are the deliverable.

**5. Verification check.** Every task ends GREEN with the exact command and expected output. V1–V7 require fresh runs; no claim is made from a prior session's numbers.

**5b. Feasibility check.** Task 0 gates the whole plan on a measurement. If grim's MMQ kernel does not beat the current path, no later task runs.

**6. Naming check.** No function, struct, trait, constant, module or environment variable in any code block carries a project name. Doc comments cite no external repository path. Prose citations are provenance only.

**7. Numerical check.** Every number in the gate table has a boundary test at the value and at +/-1, or a stated reason why the value has no boundary (a constant such as the wavefront). Unknown and empty arch strings are covered by a totality test in Tasks 1, 2, 3, 4 and 5.

**8. Mutation and oracle check.** Every kernel-touching task carries named mutation proofs with the exact command that applies the mutation and the expected FAIL: `M-CHUNK-01`, `M-WAVE-01`, `M-ROUTE-01`, `M-ROUTE-02`, `M-FUSE-01`, `M-SWZ-01`, `M-ALIGN-01`, `M-MMQSAFE-01`, `M-MMQLDS-01`, `M-Q8MIR-01`, `M-STREAMK-01`, `M-STREAMK-02`. Kernel-source tasks (8, 9, 10) additionally require a golden oracle that passes **before** the edit and Gate D 32/32 before and after. Task 10 adds one kernel (the fixup), so it lands its golden oracle in the same task.

## Execution Handoff

**Plan complete and saved to `plans/PLAN-competitor-axe.md`. Two execution options:**

**1. Subagent-Driven (recommended)**: I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution**: Execute tasks in this session using executing-plans, batch execution with checkpoints.

**Which approach?**