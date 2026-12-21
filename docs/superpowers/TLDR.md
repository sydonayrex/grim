# Purpose

`docs/superpowers/` archives implementation plans written for agentic execution under
`plans/`: `2026-08-30-spock-vulkan-parity.md` (Vulkan backend toward ROCm parity: GPU
backward passes, graph capture, multi-GPU, FSDP, training-hot-path kernels),
`2026-09-03-grim-tui-ux-10x.md` (grim-cli TUI features: queueing, autosave, history
search, context compaction, checkpoints, MCP client), and `2026-10-29-grim-cl-hip.md`
(vendor cubecl-hip 0.10.0 into grim). Each opens with a "REQUIRED SUB-SKILL" header
pointing at `superpowers:subagent-driven-development` or `superpowers:executing-plans`.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. Add:

- `writing-plans`
  - Source: workspace skill registry
  - Trigger: authoring or revising an implementation plan.

# Local Contracts

- **Plans are working documents, not contracts** - the same status the root TLDR gives
  the `plans/` archive: consult them for intent and task breakdown, never treat their
  checkboxes, file paths, or APIs as current.
- **Dated, immutable history.** `plans/<YYYY-MM-DD>-<slug>.md`; do not edit an executed
  plan to match the present - write a new one.
- A plan opens with Goal, Architecture, Tech Stack, and Global Constraints before its
  task phases.

# Work Guidance

- Add a plan under `plans/` when a multi-step change needs agent-executable structure:
  phases with checkboxes, exact files, and verification per task.
- Mark a plan's status in its header (`Status: planned` as in the 2026-10-29 plan) rather
  than deleting it when done.
- Keep the sub-skill header so an executing agent knows the expected workflow.

# Verification

- Before executing a plan, re-read the current tree: referenced files and APIs may have
  moved, and the owning crate TLDR wins over the plan.
- Each completed task must pass its own verification step before the checkbox is ticked.

# Child TLDR Index

No child TLDRs.
