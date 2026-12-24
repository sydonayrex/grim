# Provenance: the 23-prompt greedy identity set

`prompts.jsonl` is the 23-prompt set the Inkling MTP identity gate (O5b) runs
greedy: 22 short prompts plus one ~1,500-token structured prompt
(`p23_long_1500tok`, 8,917 characters of repeated prose plus a question).

## Where it came from

- **Source script:** `scripts/check_identity`, function `default_prompts()`.
- **Recovered from:** commit `d896cf2cf7b7848916fb4befa80fb9546818fffa`
  (`fix(gates): pass --repeat-penalty 1.0 for true greedy E1 identity`,
  2026-12-21), the last commit that touched the file. The script is **not in the
  working tree at HEAD `88ed79243`**; at extraction time it was reachable from
  the remote-tracking `origin/main` (`6f133022f`) history, on the
  `grim_chunkingmtp_adoption` branch line (PRs #47/#49).
- **Referenced by:** `plans/Grim Seppia adoption plan.md` section 15 (E1) and
  `plans/PLAN-grim-majesty-remediation.md` T0.8b.
- **Extraction:** `git show d896cf2cf:scripts/check_identity` was loaded as a
  Python module and `default_prompts()` was serialized verbatim. The prompt
  text is unchanged; `id` and `index` (1-based) were added.

## Integrity

- 23 rows, one JSON object per line: `{"id", "index", "prompt"}`.
- sha256 of `prompts.jsonl` at creation: `c0607867224eeaee05c2368ea9dbe76f6869420b41f06e094e232dd79a78b6df`.
- The set is frozen: the identity gate is only comparable across runs on the
  same prompt text, so edits require re-recording the gate.

## Caveat

The script was never merged into the local HEAD tree, so this file is a
reconstruction from git history, not a copy of a tracked artifact. The
`p23_long_1500tok` prompt is ~1,500 tokens by construction (one paragraph
repeated 42 times plus a question), not by measurement against a tokenizer.
