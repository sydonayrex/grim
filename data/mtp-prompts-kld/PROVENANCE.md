# Provenance: the 128-prompt sampled-KLD set

`prompts.jsonl` is the fixed 128-prompt set for the sampled-KLD quality gate
(O5b): 128 prompts x 256 generated tokens, full-vocab KLD, mean per token,
against the plain arm. The gate is INCONCLUSIVE without this file.

## How it was built

No historical 128-prompt artifact exists in the repository, so this set was
**constructed** for the remediation, not recovered. It is a deterministic
enumeration of **16 topic stems x 8 instruction forms**:

- Stems (index `stem` 0-15): a B-tree index in a relational database, the water
  cycle, how a transformer's attention mechanism works, mergesort versus
  quicksort, the history of the printing press, sourdough fermentation, the
  rules of chess, how vaccines train the immune system, compound interest, TCP
  congestion control, the solar system, jazz harmony, hiking in the Alps, the
  Rust borrow checker, how film editing shapes a scene, container gardening.
- Forms (index `form` 0-7): explain in a paragraph; list five key facts;
  compare with the closest alternative; beginner's guide; three common
  mistakes; summarize in three bullets; describe for a ten-year-old; a
  150-word essay introduction.
- Row `kNNN` (1-based) is stem `(NNN-1) / 8` and form `(NNN-1) % 8`.

Each row is `{"id", "stem", "form", "prompt"}`. No model output is included;
the prompts are ordinary English of mixed length and domain so the KLD is not
measured on a single distribution shape.

## Integrity

- 128 rows, ids `k001`-`k128`, one JSON object per line.
- sha256 of `prompts.jsonl` at creation: `4e47828887863240e75c1449e88ac5e966ea6ce0c251177b384e0dfcf21df05c`.
- The set is frozen once checked in: KLD numbers are only comparable across
  runs on the same prompt text and the same 256-token window.

## Honesty note

This is a documented construction, not the original Seppia/Radiance corpus
(none is published in this repo). Its role is a stable, varied distribution for
a relative KLD measurement; it is not a benchmark claim on its own.
