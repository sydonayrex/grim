# Purpose

`docs/benchmarks/` is the canonical home for dated benchmark records: Markdown reports
produced from the `TEMPLATE.md` template, plus raw machine output (`.json`, `.jsonl`,
`.txt`, `.summary.json`) kept beside them. Records cover kernel occupancy and bandwidth,
MoE placement, MTP cost/depth, prefix TTFT, quant GEMV, graph-captured decode, and
similar measurements. The evidence rules they must satisfy are in `../benchmarks.md`.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. Add:

- `benchmarking`
  - Source: workspace skill registry
  - Trigger: recording, comparing, or reviewing performance numbers.

# Local Contracts

- **Every record pins provenance.** Card, model file, context (and KV cap when lower),
  baseline commit, working set, and correctness gate - as columns or a provenance block.
  A table missing one is historical, not evidence.
- **Ratios only for speedups.** Quote same-session on/off ratios; never compare absolute
  tok/s across sessions (root contract: "Numbers before claims").
- **Correctness gate is `PASS`, `FAIL`, or `NOT RUN` - never blank.**
- **Drafts are not citable.** A record still containing `<...>` placeholders is a draft.
- **Raw output is supporting data.** `.json`/`.jsonl`/`.txt` files are evidence only when
  a report cites them.
- **Naming.** `TEMPLATE.md` prescribes `docs/benchmarks/<YYYY-MM-DD>-<slug>.md`; existing
  records also use `<slug>-<YYYY-MM-DD>` forms, so match the surrounding family.
- **Never rewrite a record.** Supersede it with a new dated file; keep the raw output that
  backs it.

# Work Guidance

- New record: copy `TEMPLATE.md`, rename, fill every field, keep section order
  (Provenance, Results, Correctness gate detail, Notes).
- Store the harness output next to the report with a matching prefix (for example
  `ab-heat-2026-12-20.md` with `ab-heat-2026-12-20.summary.json`).
- Name the harness command in the correctness gate detail; the scripts live in
  `scripts/` (for example `scripts/moe_placement_ab.sh`, `scripts/run_heat_ab.sh`,
  `scripts/parity-vs-ollama.sh`).
- Campaign-level rollups (for example `campaign-moe-mtp-2026-12-20.md`) may summarize
  several records but must link each underlying record.

# Verification

- Provenance table complete and correctness gate non-blank before citing a record.
- Any cited harness path exists under `scripts/`; run it or confirm its output file exists.
- Cross-check a summary number against the raw file it came from.

# Child TLDR Index

No child TLDRs.
