# Purpose

`grim-format` is the foundation crate that owns every checkpoint/container boundary:
reading GGUF, safetensors, the native `.grim` container (v1 and v2), AWQ/GPTQ/OSTQuant
group-int checkpoints, PyTorch `.pth`, ONNX, FTW expert banks, and the `.grim.train`
sidecar, plus tokenizer metadata and chat-template rendering. Each container is exposed as
a `TensorProvider`, so loaders can walk a checkpoint without caring which file format it
came from. The crate also provides the host-side loading machinery (`HostBank` lazy mmap
with pin-after-fill, post-repack mmap page drop) and the GGUF-to-`.grim` conversion entry
points used by the oxidizer.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev` currently
  acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; work lands via pull
  requests. No narrower owner is declared for this crate.

# Skills

Inherit the root chain; narrow it as follows.

- Rust change in this crate
  - Source: `rust`, `rust-testing`, `rust-errors`
  - Trigger: any source change; `rust-unsafe` for mmap/mlock/O_DIRECT code in `bank`,
    `mmap_drop`, and `tprov`.
- Quant tag / storage geometry
  - Source: `grim-kernel`
  - Trigger: touching `GgufDType`, dtype-to-`Storage` mapping, or `.grim` tensor
    descriptors.
- Load-path measurement
  - Source: `benchmarking`
  - Trigger: claiming a loading, mmap, or direct-I/O performance change.
- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.

# Local Contracts

- **`TensorProvider` is the boundary.** Every container type implements
  `grim_tensor::provider::TensorProvider`, including `GgufProvider`, `GrimProvider`,
  `SafetensorsProvider`, `SplitGgufProvider`, `RemappingTensorProvider`, `AwqProvider`,
  `GptqProvider`, `OstQuantProvider`, `PthProvider`, and `OnnxProvider`. Consumers depend
  on the trait, not on a container type.
- **GGUF conformance.** `read_gguf` accepts GGUF versions 2 and 3 and rejects anything
  else; `GGUF_MAGIC` is `"GGUF"` little-endian and `GGUF_VERSION` is 3. Tensor byte sizes
  come from the ggml block/type tables (`block_size`, `type_size_per_block`), and the data
  region starts at the reader position aligned to `general.alignment` (default 32).
  A dtype with no implemented geometry is an error, never a zero-byte tensor.
- **Tag space is shared and ordered.** Upstream tags are used for upstream formats.
  grim-native tags occupy 660..677 (660..668 4-bit kernels, 669..677 8-bit kernels) and
  resolve only under grim; non-upstream formats sit on private ids (79, 80, 81, 142, 143)
  rather than squatting a standard tag. `GgufDType::is_grim_native` gates handing a file
  to another reader.
- **Declared dtype must match the payload.** `expected_tensor_bytes` and
  `dtype_contradictions` cross-check dtype, dims, and data length; never silently
  reinterpret.
- **`.grim` v1.** 17-byte header: magic `GRIM` + version byte (`GRIM_VERSION_V1`), u64
  metadata length, u32 tensor count; then JSON metadata, the tensor registry, wave-aligned
  payloads, and an optional `GRIMATT` trailer whose attachments (mmproj/imatrix/mtp) carry
  SHA-256.
- **`.grim` v2.** Magic `GRIM` + `GRIM_VERSION_V2`; a fixed 128-byte header with section
  offsets and a CRC-32 over the header, tagged tensor descriptors, a TLV extension record
  per tensor, and a sidecar directory with four kinds (vision, mtp, loop, lora), each
  sidecar SHA-256'd. Readers project v2 onto the v1 in-memory `GrimFile`; both versions
  must stay readable.
- **Alignment.** `WaveSize` selects the coalesced segment: Wave32 (default, RDNA) 128 B,
  Wave64 (CDNA) 256 B. The direct-I/O unit is 4096 B and the THP pool is 2 MiB;
  `FillFlags::ODirect` requires sector-aligned offset and length.
- **`HostBank`.** Lazily maps anonymous memory, fills it, then pins with `mlock`; pinning
  degrades gracefully when `RLIMIT_MEMLOCK` is exhausted. `GRIM_MMAP_DROP=0` disables the
  post-repack `MADV_DONTNEED` page drop.
- **Format changes are compatibility changes.** On-disk layouts are versioned contracts:
  bump the version, keep the old reader path, and add a golden round-trip test
  (`tests/golden_gguf.rs`, `tests/integration.rs`, `tests/golden_grim_export_roundtrip.rs`).
- **Layering.** Foundation crate: runtime dependencies are `grim-tensor` and `grim-quant`
  only (`grim-backend-cpu` is a dev-dependency). Do not depend on backends, models,
  runtime, or services.
- **Lints.** Workspace lints deny warnings; `unsafe` is confined to mmap/mlock/direct-I/O
  code and needs a safety justification (`unsafe_op_in_unsafe_fn` is denied).

# Work Guidance

- Type-check: `cargo check -p grim-format`.
- Run everything: `cargo test -p grim-format`; one suite:
  `cargo test -p grim-format --test <target>` (e.g. `golden_gguf`, `integration`,
  `malformed_inputs`, `metadata_roundtrip`, `mmap_drop`); unit tests only:
  `cargo test -p grim-format --lib`.
- Fuzzing (from `fuzz/`, needs cargo-fuzz and a nightly toolchain):
  `cargo fuzz run gguf_header`, `safetensors_header`, `torch_pickle`, or
  `tokenizer_json`.
- The `examples/` binaries (`list_tensors`, `dump_meta`, `dump_layout`, `gguf_tokenize`,
  `dump_pth`, ...) inspect real checkpoints during debugging.
- Conversion is GPU-architecture-gated: `convert_to_grim`/`convert_gguf_to_grim` accept
  only `gfx9*`, `gfx10*`, `gfx11*`, or `gfx12*` targets.

# Verification

- 2026-12-20, this host:
  `cargo check -p grim-format -p grim-quant --lib --no-default-features` -> exit 0.
- 2026-12-20: `cargo test -p grim-format --lib` -> 206 passed, 0 failed.
- 2026-12-20: `cargo test -p grim-format` -> all test targets passed (no failing targets
  reported by cargo).
- CI (`.github/workflows/ci.yml`, manual dispatch): fmt check; clippy
  `-p grim-format --lib --no-default-features -- -D warnings`; `cargo test -p grim-format`
  among the CPU crates; `cargo deny check licenses advisories`.

# Child TLDR Index

No child TLDRs.
