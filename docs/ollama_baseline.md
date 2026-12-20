# Ollama vs grim graph_m2 baseline (speed only)

Date: 2026-12-02. Machine: 2× RDNA (gfx1201 640 GB/s + gfx1200 320 GB/s), split 32/32.
Model: **same GGUF** — Qwen3.5/3.8 27.3B **Q4_K_M**, 262k ctx.
Ollama 0.32.13 `qwen38-exact:latest` (ROCm). Grim `graph_m2` = `GRIM_DECODE_GRAPH=1
GRIM_MTP=on`, Q8_1 KV arena (default), rowwise ops are eager-only (NOT in graph_m2 yet).
Medians of **3 runs**, model warm, **fresh prefill each run** (Ollama prefix-cache defeated
by a leading nonce; grim reloads the model each process). Decode capped at 128 tokens.
`ulimit -c 0`, `RUST_BACKTRACE=1`, one GPU run at a time. Placement line identical (32/32)
across all grim runs.

| prompt | Ollama TTFT (s) | grim graph_m2 TTFT (s) | Ollama decode (tok/s) | grim graph_m2 decode (tok/s) |
|---|---|---|---|---|
| short | 0.372 | 0.354 | 27.3 | 23.7 |
| 4k | 4.17 | 7.95 | 31.7 | 22.8 |
| 32k | 37.3 | 73.4 | 19.7 | 19.8 |

## Reading

- **grim graph_m2 has NOT beaten Ollama** on TTFT (4k ~1.9× slower, 32k ~2.0× slower) or on
  decode at short/4k; decode is ~equal only at 32k. The headline speed goal is unmet by the
  current graph_m2 path.
- Grim graph_m2 is **not token-lossless** yet (MTP verify differs from MTP-off); these are
  speed-only numbers, not a correctness claim.
- KV format differs by engine default (Ollama f16 KV, grim Q8_1); both are each engine's
  current default. K8V4 (grim) is not measured here — see the K8V4 item.
- Ollama run0 (cold model load) was excluded from the median; the warm runs are reported.
## Refresh with FIXED M=1 path (MTP-off), base prompt, warm, 1 run

| engine | decode tok/s | notes |
|---|---|---|
| Ollama qwen38-exact | 15.44 | 614 tok gen, prefill 265 tok/s |
| grim M=1 (fixed, ea156a11) | 13.4 | 63 tok, 1.00 tok/step, repeat_penalty 1.1 |

Grim M=1 (fixed) is ~1.15× SLOWER than Ollama on decode (base). The M=1 conv-ring
seed fix (ea156a11) is correctness-only (no speed change; M=1 was already 1.00 tok/step).
M=2 graph (approximate, 23.9 tok/s) is the only path that beats Ollama, but is gate-red.
