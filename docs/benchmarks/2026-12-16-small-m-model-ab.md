# Small-M model-level paired A/B, Inkling 2 mini (2026-12-16)

Provenance: repo main at `963bdbb8` (release binary `target/release/grim-cli`, built
before the docs-only commits that followed); model
`models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim`; GPU RX 9070 XT (gfx1201), device 0;
prompt "The capital of France is", greedy (`--temperature 0`), 8 tokens (7 decode steps);
6 pairs with the arm order reversed on odd pairs; the policy is resolved by the CLI from
the model flavor and pushed around the decode loop.

Arms: `base` = `GRIM_DOT_GEMV=1` (the seed default), `dot0` = `GRIM_DOT_GEMV=0`,
`exact1` = `GRIM_EXACT_DECODE_GEMV=1`.

## Samples (ms/token average, one per run)

| pair | base | dot0 | exact1 |
|-|-|-|-|
| 0 | 58.45 | 147.17 | 58.84 |
| 1 | 57.96 | 150.62 | 57.98 |
| 2 | 59.90 | 147.67 | 63.20 |
| 3 | 60.89 | 150.59 | 57.74 |
| 4 | 57.85 | 150.57 | 57.62 |
| 5 | 60.10 | 150.50 | 59.51 |

## Verdicts (per-pair relative deltas, positive = candidate faster)

| comparison | median delta | judge (3% median rule) | sign test p | independent (sign + CI) | agreement |
|-|-|-|-|-|-|
| dot0 vs base | -150.4% | Rollback | 1.000 | Rollback | AGREE |
| exact1 vs base | +0.4% | Rollback | 1.000 | Rollback | AGREE |

## Notes

- The negative arm is unambiguous: disabling the dot4 GEMV costs ~2.5x decode time, and
  both verdicts agree on Rollback.
- `exact1` is neutral, so no width is accepted from this run.
- A POSITIVE arm was not available at the model level: the seed policy is already the
  tuned default, so nothing pre-registrable beats it here. The positive side of the
  protocol is covered by the kernel-level sweep (`2026-12-16-small-m-paired-ab.md`,
  iq2xxs: judge Accept and independent Accept).
- A one-sample pilot suggested dot0 was ~3% FASTER; the 6-pair run refutes it. Single
  samples are not evidence.
- A first A/B attempt was discarded: the shell does not word-split an unquoted order
  string, so all runs were the baseline under misleading labels (zsh array iteration was
  verified before the relaunch).
