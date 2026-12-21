# Purpose

`grim-quant` is the foundation crate that defines grim's weight-quantization formats and
their CPU reference codecs. It owns the block geometry and the reference encode/decode for
the GGUF k-quants and IQ variants (Q2_K..Q6_K, Q8_0, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S,
IQ4_NL/XS), the float families (FP4, NF4, FP8, MXFP4/8, NVFP4, Nutcracker), the group-int
formats (GPTQ, AWQ, OSTQuant W4A4, WNA16, Marlin), and grim-native schemes (TreePie,
ScrubJay, GreyRaven 2:4, WhiteCrow, CityCrow, GSQ-RCO, PQ2_0, PTQ1_0). It also carries the
CPU packed-GEMM fast paths and quantization-planning math (accuracy gates, GSQ fitting, RCO
bitwidth search, SpQR salience, Hadamard rotation). Backends implement kernels; this crate
is the definition they must match.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev` currently
  acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; work lands via pull
  requests. No narrower owner is declared for this crate.

# Skills

Inherit the root chain; narrow it as follows.

- Quant format / kernel work
  - Source: `grim-kernel`
  - Trigger: changing a block layout, codec, format constant, or packed-GEMM path.
- Rust change in this crate
  - Source: `rust`, `rust-testing`, `rust-errors`
  - Trigger: any source change; `rust-unsafe` additionally for the SIMD intrinsics in
    `packed_gemm`.
- Kernel measurement
  - Source: `benchmarking`
  - Trigger: claiming a speed change for a packed GEMM or dequant path.
- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.

# Local Contracts

- **One format enum.** `QuantFormat` and `KQuantScheme` are defined in
  `grim-tensor::dtype`; `grim-quant` re-exports `QuantFormat` and must never declare a
  parallel enum. Format constants are shared with every backend (root contract).
- **Reference layouts.** Block layouts follow the llama.cpp/ggml GGUF reference. IQ tables
  in `iq_tables.rs` are copied verbatim from `ggml-common.h` and pinned by the
  `iq_tables_match_llama_cpp` test, which re-parses the reference header entry-for-entry.
- **Errors, not panics.** Decoders/encoders return `grim_tensor::error::Result`; a short
  buffer, non-block-aligned length, or out-of-range group is `Error::Backend`.
- **Round-trip is mandatory.** Every quantizer must round-trip through its own decoder, and
  golden tests assert exact values hand-derived from the format spec (`tests/golden_*.rs`),
  not values produced by the crate's own encoder.
- **Same bytes, different decode, never the same tag or kernel.** Upstream `Q2_0` decodes
  `(q - 1) * d` while GSQ-RCO decodes `(q - 2) * d` (one level of `d` apart, silently wrong
  if aliased); `NvFp4` and Nutcracker share the 9-byte/16-value interleaved layout with
  different scale decode.
- **Fixed geometry (checked in code).** Q8_0 34 B/32; Q4_K 144 B/256; Q5_K 176 B/256;
  Q6_K 210 B/256; Q2_K 84 B/256; Q3_K 110 B/256; IQ4_NL 18 B/32; IQ3_S 110 B/256;
  Q2_0/GSQ-RCO 18 B/64; PQ2_0 34 B/128; PTQ1_0 28 B/128; TreePie exactly 5.0 bpw
  (32 values per 5 i32).
- **Blocked permutations carry their shape requirement.** WhiteRaven/`Fp8Block16` and
  `Fp8Blocked16` are permutations of FP8 codes that require `n % 16 == 0` and
  `k % 16 == 0`; a blocked tensor must never reach the row-major kernel.
- **Packed GEMM mirrors the scalar reference.** `packed_gemm` is private; each SIMD path
  must agree with the scalar implementation in `lib.rs`. x86-64 AVX2 is runtime-detected;
  the Q6_K NEON body is behind the off-by-default `q6k_neon_simd` feature and is not
  compile-verified on the development host (the default NEON path delegates to scalar,
  bit-identical).
- **Rewrite entry point.** `rewrite_tensor_data` refuses GPU-residency formats (`NvFp4`,
  `W4A16`) and Fisher-dependent sparse formats (`Fp8Sparse24`) rather than emitting a
  shape-less or dense-under-a-sparse-name blob; it returns `RewrittenTensorData` with the
  `wavefront_tiled` hint.
- **Features.** `default = ["rocm-mem"]`; `rocm-mem` is an empty flag, `rocm = ["rocm-mem"]`,
  and `q6k_neon_simd` is opt-in.
- **Scope boundary.** Weight/parameter quantization only: KV-cache compression is
  `grim-kvquant`, container/file I/O is `grim-format`, and GPU kernels are the backend
  crates.
- **Lints.** Workspace lints deny warnings; `unsafe` needs a safety justification and
  `unsafe_op_in_unsafe_fn` is denied.

# Work Guidance

- Type-check: `cargo check -p grim-quant` (or
  `cargo check -p grim-quant --lib --no-default-features`, the CI shape).
- Run unit tests: `cargo test -p grim-quant --lib`; one target:
  `cargo test -p grim-quant --test <target>`; everything:
  `cargo test -p grim-quant --no-fail-fast`.
- The `iq1_vs_llama_cpp_oracle`, `iq2s_vs_llama_cpp_oracle`, and
  `iq_all_vs_llama_cpp_oracle` gates need oracle binaries compiled from
  `old/repo/llama.cpp-master` (generators in `tools/*.py`). They fail loudly when the
  binaries are absent; do not weaken the gate.
- When changing a layout, compare against the llama.cpp/ggml source in `old/repo` and add a
  hand-built golden test.

# Verification

- 2026-12-20, this host:
  `cargo check -p grim-format -p grim-quant --lib --no-default-features` -> exit 0.
- 2026-12-20: `cargo test -p grim-quant --lib --no-default-features` -> 201 passed,
  0 failed.
- 2026-12-20: `cargo test -p grim-quant --no-fail-fast` -> all targets passed except the
  three IQ oracle targets named above, which panic because their compiled llama.cpp oracle
  binaries are not installed under `/tmp`.
- CI (`.github/workflows/ci.yml`, manual dispatch): fmt check; clippy
  `-p grim-quant --lib --no-default-features -- -D warnings`; `cargo test -p grim-quant`
  among the CPU crates.

# Child TLDR Index

No child TLDRs.
