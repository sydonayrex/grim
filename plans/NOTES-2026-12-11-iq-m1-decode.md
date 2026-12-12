# IQ m=1 decode experiments - 2026-12-11

Scope: IQ2_XXS / IQ3_S m=1 decode on gfx1201 (RX 9070 XT, 644.6 GB/s spec peak).
All A/Bs drive the production entry or the named kernel, interleaved min-of-4
rounds, bit-exact parity asserted before timing. Nothing here was wired into the
dispatch.

## Classification (K=5120, production N)

| format | prod N GB/s | 2x N GB/s | % peak (prod / 2x) | VGPR |
|---|---|---|---|---|
| IQ2_S | 493.7-496.9 | 549.7 | 76.6-77.1 / 85.3 | 55 |
| IQ2_XXS | 429.1-438.4 | 427.4-429.6 | 66.6-68.0 | 47 |
| IQ3_S | 586.4-589.4 | 565.4-575.2 | 91.0-91.4 | 53 |

The ~64 MB arms sit at the 64 MB Infinity Cache; the 2x arms exceed it. No L2
advantage was observed, and the 36 MB arms are launch-floor dominated (~16 us
per call), so classification is from the absolute % of peak.

## Null results - do not retry

- IQ3_S multi-wave CTA with one table preload per 128-thread CTA
  (`grim_dot4_iq3s_q81_gemv_mw4`): bit-exact, 1.007x then 0.979x. Null.
  IQ3_S is at ~91% of peak; the table preload is hidden.
- IQ2_XXS eight columns per wave (`grim_dot4_iq2xxs_q81_gemv_c8`): bit-exact,
  1.014x. Null - activation traffic is not the limiter.

## Alignment probe - POSITIVE, a repack is justified

- `grim_dot4_iq2xxs_q81_gemv_pad80` vs the packed 66 B layout, N=48640, K=5120:
  output bit-exact (all used bytes preserved; only address alignment changes).
- packed 66 B: 173.24 us = 370.6 GB/s
- pad80 (16 B header + 64 B payload, stride 80): 159.68 us = 402.1 GB/s logical
  = **487.4 GB/s on bytes actually moved** (80/66 = 1.212x)
- => 8.5% faster in wall time while reading 21% more bytes, ~31% more bytes/s.
  The 66 B block stride / 2-mod-8 load alignment is a real limiter. A proper
  16-byte-aligned load-time repack is justified for IQ2_XXS; not implemented.

## Stride-80 control - alignment CONFIRMED

One process, interleaved, 4 rounds, spread in brackets:
- base 66 B: 159.42 us [159.42, 170.12]
- tail-padded 80 B (`qs` at +2): 177.47 us [177.47, 187.89]
- header-padded 80 B (`qs` at +16): 142.22 us [142.22, 152.98]

At equal stride and equal bytes, header-padded beats tail-padded **1.231x**
(all header rounds are faster than all tail rounds). Base-vs-tail is 0.898x,
i.e. the extra 21% bytes cost ~11% - so the earlier 8.5% win is the alignment
gain minus the padding cost, and a zero-padding repack should capture the full
alignment gain with no byte penalty. Stride / cache-line layout is NOT the
cause.

Why IQ2_S reaches 92% with the same `qs` at +2: it moves 24% more bytes per
block for the same number of load instructions (82 vs 66), so the
misalignment penalty is amortised per byte, and its kernel issues narrower
loads (b32/u8) instead of one uint4. IQ3_S (110 B) is amortised further,
consistent with its 91%.

## Profiler gap

- ROCm 10.2.0 (amd-smi), rocprofv3 1.4.2
  (git 43fa692e568e65a1fb84f2d1c74415b042839f10).
- PC sampling: unsupported on both gfx1201 and gfx1200 ("not supported on any
  of the agents"), for stochastic and host_trap.
- PMC: every counter rejected on gfx1201. On gfx1200 only SQ_WAVES and
  GRBM_COUNT populated; GL2C_EA_RDREQ*/TCP_REQ*/SQ_INSTS_* returned zero even
  as a single-counter group, despite `rocprofv3-avail pmc-check` listing them.
- RGP not tried.

## Preserved experimental code

`plans/experiments-2026-12-11-iq-m1.patch` holds the c8, mw4 and pad80
kernel/launcher additions (reverse-applied from the tree after this note).
