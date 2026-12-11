# Decode performance record check - 2026-12-10

Question asked: "previous Qwen3.8-27B runs achieved 40 tok/s; we are nowhere near".
Answer: **no 40 tok/s record exists for the 27B.** The `38.4 vs target 40`
line is in `.100x/STATE.md`, and that run state belongs to the Inkling2 decode
session (its commits and open items are Inkling2), a different, smaller model.

## Verified 27B records (commit notes + docs)

| source | number |
|---|---|
| `3afabc09` perf(mtp) | **28.2 tok/s** on Qwen3.8-27B, depth 2, 2.68 tok/step, 463.7 GB/s (4row_u4_multi + M>=2 spec commit) |
| `5159081a` docs | matched llama.cpp 4k: grim **17.1 tok/s** (58.38 ms/tok) vs llama.cpp **18.5**; prefill ~400 vs 960 t/s |
| `45c36677` docs | llama.cpp ROCm llama-bench: 21.36 tok/s vs grim 13.4 / 17.2 |
| `docs/benchmarks.md` Phase 5 | 27B dual-GPU graph wall **96.4 ms/token** (~10.4 tok/s) in the TP experiments |

## Measured today (same binary as this commit)

- **Production path (`grim run`, decode graph ACTIVE): plain 18.4 tok/s**
  (54.30 ms/token, 315.0 GB/s GEMV, 66 tokens) at ctx 4096. This matches the
  best recorded plain numbers - the plain decode path has not regressed.
- Eager bench (`grim bench --mode decode`, what the MTP speed rows use):
  plain 14.4-14.9 tok/s; MTP+plane 16.4-17.3 tok/s (**1.14x** ctx 512,
  1.175x ctx 4096, 1.71x ctx 32k on K8V4).

## Where the remaining gap to 28.2 is

`3afabc09` ran MTP depth 2 with the fast multi-row arms. Depth 2 is now slower
than depth 1 (the ledger: 3.73 vs 4.86 tok/s) because the third verify row costs
sequential GDN/attention work, and the Q8_1 M-row attention residual keeps the
2-row window on per-row attention launches. That is the documented verify cost
wall (`docs/mtp_step_ledger_2026-12-09.md`), not a regression in plain decode.
