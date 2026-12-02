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

## Decode + memory (4k, M=1 graph)
| format | KV/card | decode tok/s | note |
|---|---|---|---|
| K8V4 | 896 MB | 10.4 | 4-bit, most memory saving, slowest |
| Q8_1 (default) | 1152 MB | 17.2 | 8-bit |
| F16 | 2048 MB | FAIL | graph decode seed fails (pre-existing: KV arenas not ROCm-resident) |

## Max context at fixed VRAM
K8V4 ~1.28x Q8_1 (1152/896); Q8_1 ~1.78x F16 (2048/1152).

## Accuracy cost (code prompt, greedy, repeat_penalty 1.1)
"Write a Python function to reverse a linked list." K8V4 vs Q8_1: first 40 tokens IDENTICAL,
firstdiff idx40 (quantization drift). => K8V4 is close but not bit-exact; low accuracy cost
on short code (drift after ~40 tok).

## llama.cpp kernel-time comparison
TODO: needs llama.cpp built with the same model; compare per-kernel decode times. The grim
4k breakdown is in docs/decode_profile_13pct.md (GEMV-dominated + cvt_f32_f16/quantize).
