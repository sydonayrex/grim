# K8V4 inventory (item 7)

## What
- `KV_ARENA_BITS_K8V4 = 84` (4-bit KV arena, packed). Enabled via `GRIM_KV_ARENA=k8v4`
  (the longctx-profile default). Default base profile = Q8_1.

## Memory (4k, 65536 cap, 2 cards)
| format | KV/card | note |
|---|---|---|
| Q8_1 (default) | 1152 MB | 8-bit |
| K8V4 | 896 MB | 4-bit, ~22% less |

=> At fixed VRAM, K8V4 allows ~1.28x more KV context (1152/896).

## Decode (4k, M=1 graph)
| format | tok/s | ms/step |
|---|---|---|
| Q8_1 | 17.2 | 58.3 |
| K8V4 | 10.4 | 95.9 |

K8V4 is ~1.65x SLOWER decode (extra dequant). It trades speed for memory/context.

## Accuracy cost on real code tasks
NOT yet measured (needs a code-task eval harness). TODO: run a code-completion/QA eval
with K8V4 vs Q8_1 vs fp16 KV and report accuracy delta.
