# Purpose

`docs/metal-parity/` tracks Metal-to-CUDA kernel parity for the Apple backend.
`README.md` (generated 2026-12-20 from kernel names in
`crates/grim-backend-cuda/src/kernels` - 110 names - and
`crates/grim-backend-metal/src/kernels.msl` - 88 names) maps CUDA-only kernel names to
their Metal equivalent or to a gap ticket. The `MP-1`..`MP-9` tickets group gaps by
subsystem: sampling, packed readback, quant GEMM, MoE, attention/KV, recurrent,
multi-GPU, elementwise/misc, and standalone dequant.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`. The binding backend contract is
`crates/grim-backend-metal/TLDR.md`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. Add:

- `grim-kernel`
  - Source: workspace skill registry
  - Trigger: checking kernel names, dispatch, or quantization formats against a backend source.

# Local Contracts

- **README is the index; MP tickets are the detail.** A gap is listed once in the README
  table with its ticket, and worked in the matching `MP-<n>-<subsystem>.md`.
- **Parity is name-based and evidence-based.** An "equivalent" entry names the Metal
  kernel that does the work; anything without one is a gap, not an equivalence.
- **These documents track the compatibility backend.** They do not override the Metal
  backend's own TLDR or its runtime library-resolution rules.

# Work Guidance

- When a Metal kernel is added or renamed, update the README row and the MP ticket in
  the same change; close a gap only when the kernel exists in `kernels.msl`.
- Keep the generated header (source counts and date) honest when regenerating.
- Note missing features per subsystem rather than adding a new ticket file unless a new
  subsystem appears.

# Verification

- Re-derive kernel names from both sources before editing:
  `grep` kernel names in `crates/grim-backend-cuda/src/kernels` and
  `crates/grim-backend-metal/src/kernels.msl`.
- Every Metal kernel named in a table must exist in `kernels.msl`.

# Child TLDR Index

No child TLDRs.
