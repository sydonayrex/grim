# Small-M paired A/B sweep (2026-12-16)

Provenance: repo main at `963bdbb8` (repeated-pairs harness) on top of
`69674d1c5`; binary `target/release/grim-cli`; GPU RX 9070 XT (gfx1201), device 0;
command `grim-cli tune --small-m --device 0`; sweep n=k=4096, m in {64,128,256},
`SWEEP_PAIRS=6` alternating child pairs per arm (`GRIM_IQ_MMQ_PREFILL=0` vs `1`),
`mcut_sweep::time_matmul` reps=5 per child; the route of each launch comes from
`kernel_route_snapshot`.

Method: per (format, m) the two arms' samples are paired; pairs where both arms took
the same route are dropped; a width is recorded only when the 3% median judge
(`judge_seed_change`) AND the independent verdict (`paired_seed_verdict`: exact
two-sided sign test + deterministic bootstrap 95% CI on the median delta) agree.

## Results (us per matmul, medians over the pairs)

| format | m | default | mmq | judge | independent |
|-|-|-|-|-|-|
| iq4xs | 64 | 569.9 | 355.9 | Accept | Accept |
| iq4xs | 128 | 415.3 | 360.2 | Accept | Rollback |
| iq4xs | 256 | 500.3 | 680.4 | Rollback | Rollback |
| iq3s | 64 | 604.5 | 353.6 | Accept | Accept |
| iq3s | 128 | 432.9 | 457.9 | Rollback | Rollback |
| iq3s | 256 | 521.5 | 562.5 | Rollback | Rollback |
| iq2xxs | 64 | 1534.1 | 346.7 | Accept | Accept |
| iq2xxs | 128 | 2856.6 | 432.4 | Accept | Accept |
| iq2xxs | 256 | 5198.8 | 545.5 | Accept | Accept |

## Recorded m_cut (gfx1201, n=4096, k=4096)

- iq4xs: 63 (m=128 excluded - the verdicts disagreed)
- iq3s: 63
- iq2xxs: 63

The persisted table was NOT changed by this run: its 3 entries already held these
values (backup diff: 3 entries, identical values) - the sweep re-confirms the existing
crossovers.

## Notes

- iq4xs m=128 is the near-threshold case the design warns about: the median says ~13%
  faster, the paired test says the improvement is not consistent across pairs. It was
  not recorded.
- q4k, q5k, q6k and q8_0 produced no distinct-route pairs (both arms launch the same
  kernels at these widths), so nothing was recorded for them - the static window
  stays.
- 72 route-equal pairs were skipped; no child process failed.
