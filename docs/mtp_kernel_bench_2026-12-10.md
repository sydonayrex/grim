# Kernel benchmarks for the Qwen3.5-27B hot kernels - 2026-12-10

All runs on gfx1201 (RX 9070 XT) under `flock /tmp/grim-gpu.lock`, binaries from
this commit. Raw logs: `benches/baseline/decode_2026-12-10/kernels/`.

## MTP verify window vs one M=1 step (`mtp_window_gemv_bench`, real 27B shapes)

Byte-weighted m2/m1 over the 15.08 GiB of dense GEMV weights: **1.354**
(only 9.6% of bytes are at ratio <= 1.15, the plan's stop rule).

| shape | quant | m1 | m2 | m2/m1 |
|---|---|---|---|---|
| lm_head | Q6K | 1652.8 us | 3289.4 us | **1.99** |
| ssm_out | Q5K | 22.4 | 39.2 | **1.75** |
| ffn_down | Q6K | 78.9 | 114.6 | 1.45 |
| attn_qkv | Q6K | 50.5 | 70.1 | 1.39 |
| ffn_gate / ffn_up | Q4K | 44.4 | 55.4 | 1.25 |
| attn_q | Q4K | 40.0 | 46.9 | 1.17 |
| attn_gate | Q4K | 27.4 | 29.1 | 1.06 |

The head alone is the largest single waste (1.99x on 1.27 GB), then ssm_out.

## GDN scan (`kda_scan_bench`, 9B geometry nv=32 nk=16 d=128, seq 4056)

**74.0 ms per launch** (`v5_chunk64`). The prefill drives it once per recurrent
layer (32x), i.e. ~2.4 s of the ~12.6 s 4k prefill.

## dot4 GEMV per-launch floor (`dot4_gemv_floor_probe`)

| arm | per launch | weight GB/s |
|---|---|---|
| small Q4K, one launch | 230.7 us | 163.6 |
| small Q4K, 200 launches | 124.4 us | 303.4 |
| big Q4K (lm-head scale) | 1841.3 us | 310.7 |
| WhiteCrow W4A4 | 93.6 us | **375.1** |
| Q5K / Q6K small | 250 / 266 us | 185 / 207 |

The big shape moves 15.2x the bytes for 8.0x the time: the fixed per-launch cost
(~120-160 us) is a large share of every small GEMV.

## M=1 decode regime (`m1_decode_regime_probe`, 27B dominant shape n=17408 k=5120)

- Q5K fit: warm `t = 34.6 us + 0.0112 us/col` (marginal **315 GB/s**), cold
  `49.1 us + 0.0100` (**353 GB/s**) - the fixed per-launch cost dominates at
  decode widths.
- Minimal dot4 Q5K launch (n=4 k=256): **7.28 us** = launch + prologue + reduction.
- I8 WMMA peak: **21.3 TFLOP/s** (f16 18.1).

## IQ/quant census (one launch each, n=4096 k=5120)

IQ4XS 71.9 us (154.9 GB/s), iq3xxs 81.4 (98.6), iq3s 82.3 (109.4), Q80 96.2,
Q4K 107.9, Q2K 115.4, Q3K 129.8, Q5K 148.2, Q6K 154.1.

## Q5_K `ssm_out` (the largest remaining window waste)

- m=1 21.7 us, m=2 39.1 us -> ratio **1.805** on the default per-row window.
- The shared `_multi` arm exists but is NOT bitwise: the parity gate at
  n=256, k=512, m=2 shows row 0 differs from an M=1 call (measured again
  2026-12-10 with `GRIM_MTP_WINDOW_MULTI=1`). Its expression tree already
  matches the m=1 kernel, so the difference is elsewhere (weight unpack or
  super-block partition) - open.
- The Q4_K `rows_r2` route (`GRIM_Q4K_WINDOW_ROWS=1`) measures 0.90 on ffn
  but changes tokens on 3/12 corpus runs, so it is not admitted either.

## Bandwidth summary (27B real shapes, default arms)

Byte-weighted m2/m1 over the 15.08 GiB of dense GEMV weights: **1.290**
(shared arm 1.304); 24.8% of bytes at ratio <= 1.15. Per shape: lm_head Q6K
1.007 (after the shared head), ffn_down Q6K 1.089, attn_qkv Q6K 1.161,
ffn_gate/up Q4K 1.248-1.254, ssm_out Q5K 1.805. m=1 bandwidth: lm_head
~630 GB/s (roofline), everything else 160-310 GB/s (per-launch floor
dominates at decode widths).

## Q5_K `ssm_out` bakeoff - closed (2026-12-11)

The corrected rows_r2 (float tail = the m=1 tree) is bitwise-gated for Q5_K
(n=256/512, m=2, `window_shared_rows...` sibling run under
`GRIM_MTP_WINDOW_MULTI=1`) and is now the m=2 default for Q5_K: measured
1.062 vs 1.805 on ssm_out (25.2 vs 39.1 us), and the 8-run K8V4 soak with it
as default is 0 divergences. The `_multi` Q5_K arm is re-confirmed NOT bitwise
(row 0 differs), so it stays excluded. This closes the Q5_K todo and the
"ported radiance-style reduction ordering" item - the ordering port IS the
float-tail fix.
