# Purpose

`docs/design/` holds durable design notes for cross-crate features: problem statement,
memory/compute footprint, options considered, and the chosen placement or architecture.
It currently contains `qwen4exp-placement.md` (Q7 design note on two-device placement for
Qwen3.8-Flash-Next: dense/shared trunk split across two GPUs, routed experts host-backed
with a bounded per-layer staging cache, PLE n-gram table kept on host RAM). Design notes
are proposals and analyses, not contracts - the implemented contract lives in code and
the owning crate TLDR.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. Add:

- `technical-writer`
  - Source: workspace skill registry
  - Trigger: writing or restructuring a design note.

# Local Contracts

- **Non-normative.** A design note records reasoning; it never overrides a crate TLDR or
  the code. When the design lands, update the owning crate TLDR instead of treating the
  note as the contract.
- Notes state the problem and constraints first, then options and a decision, and quote
  concrete numbers (sizes, VRAM, layer counts) from the tree.
- Name notes by subject (`<topic>.md`); put the date in the document header if it matters.

# Work Guidance

- Add a note when a change spans crates or needs a placement/architecture decision
  recorded; keep it current only while it is the reference for a live decision.
- Link the note from the relevant crate TLDR or `../index.md` if readers should find it.
- When a note is superseded, write the replacement and say at the top of the old one what
  superseded it - or delete it if it no longer informs anything.

# Verification

- Claims about code, memory, or layer counts must match the current tree; re-check before
  quoting a note.
- The owning crate TLDR is the authority when a note and the implementation disagree.

# Child TLDR Index

No child TLDRs.
