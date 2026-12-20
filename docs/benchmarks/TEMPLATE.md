# Benchmark record template (T7.2)

Copy this file to `docs/benchmarks/<YYYY-MM-DD>-<slug>.md`, fill every field,
and keep the section order. A record that still contains a `<...>` placeholder
is a DRAFT and must not be cited as evidence.

Rules (from `docs/benchmarks.md` -> "Benchmark evidence standard"):

- Pin card, model file, context, baseline commit, working set and correctness
  gate for every table. A table missing one of them is historical, not evidence.
- Quote speedups only as same-session on/off ratios. Never compare absolute
  tok/s across sessions.
- The correctness gate column is `PASS`, `FAIL` or `NOT RUN` - never blank.
- No numbers in this template: T7.3 fills them from the matrix evidence.

## Provenance

| Field | Value |
|:--|:--|
| Card | `<gfx1200 / gfx1201>, <product name>, <VRAM> GB, <GPU count>` |
| Model file | `<repo-relative path or GGUF name>` (sha256 `<hash>` or size `<bytes>`) |
| Context | `<context tokens>` (`kv cap <tokens>` if lower) |
| Baseline commit | `<sha>` (`<arm / tag>`); tree `<clean / dirty: paths>` |
| Working set | `<MiB / GiB>` (`<fits Infinity Cache / streams DRAM>`) |
| Correctness gate | `<command>` -> `<PASS / FAIL / NOT RUN>` |
| Date / host | `<YYYY-MM-DD>`, `<CPU>`, `<ROCm version>` |

## Results

| Card | Model file | Context | Baseline commit | Working set | Correctness gate | Scenario | Metric | Baseline | Measured | Ratio |
|:--|:--|--:|:--|:--|:--|:--|:--|--:|--:|--:|
| `<card>` | `<model>` | `<ctx>` | `<sha>` | `<MiB>` | `<PASS>` | `<scenario>` | `<metric>` | `<n>` | `<n>` | `<x>` |

## Correctness gate detail

- Command: `<e.g. scripts/parity-vs-ollama.sh, or cargo test -p <crate> <test>>`
- Result: `<PASS / FAIL / NOT RUN>`
- Evidence: `<test output path, token ids, or parity harness output>`

## Notes

- What this record proves: `<...>`
- What it does not prove: `<...>`
- Follow-ups: `<...>`
