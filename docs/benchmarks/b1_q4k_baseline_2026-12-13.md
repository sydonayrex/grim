# B1: Q4_K Decode Arms Baseline & `sub_v3` A/B (2026-12-13)

Branch: `pt/lane-B`
Test harness: `crates/grim-backend-rocm/tests/b1_q4k_arm_ladder.rs`
Entry point: `RocmDevice::linear_decode_into` (includes Q8_1 activation quantization + Q4_K dot4/WMMA GEMV).
Timing: 5 warmup + 21 synchronized iterations, same-session median (µs).
Accuracy: rel-L2 against `f64` CPU reference (`Q4_K` dequantized in `f64` + `f64` dot product, first 128 output columns).

## Commands Run

```bash
export CARGO_TARGET_DIR=/drive/bigfast/grim/target
flock /tmp/grim-gpu.lock bash -c 'GRIM_B1_GPU=0 cargo test -p grim-backend-rocm --features rocm --test b1_q4k_arm_ladder -- --nocapture --test-threads=1'
flock /tmp/grim-gpu.lock bash -c 'GRIM_B1_GPU=1 cargo test -p grim-backend-rocm --features rocm --test b1_q4k_arm_ladder -- --nocapture --test-threads=1'
```

---

## 1. Baseline m-Ladder (`linear_decode_into`, default dispatch)

### GPU[0]: RX 9070 XT (`gfx1201`)

#### Shape `N=4096, K=4096` (weight = 9.44 MB)

| m | dispatched_arm | median_us | eff_GB_s | rel_L2_vs_f64 |
|---:|---|---:|---:|---:|
| 1 | `grim_dot4_q4k_q81_gemv_4row_u4` | 65.5 | 144.1 | 7.074e-3 |
| 2 | `grim_dot4_q4k_q81_gemv_rows_r2` | 60.4 | 156.4 | 6.636e-3 |
| 4 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 80.6 | 117.2 | 7.122e-3 |
| 8 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 126.5 | 74.6 | 7.265e-3 |
| 16 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 159.5 | 59.2 | 8.363e-3 |
| 32 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 187.0 | 50.5 | 7.700e-3 |
| 64 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 359.6 | 26.2 | 7.629e-3 |

#### Shape `N=14336, K=4096` (weight = 33.03 MB)

| m | dispatched_arm | median_us | eff_GB_s | rel_L2_vs_f64 |
|---:|---|---:|---:|---:|
| 1 | `grim_dot4_q4k_q81_gemv_4row_u4` | 67.3 | 490.8 | 7.074e-3 |
| 2 | `grim_dot4_q4k_q81_gemv_rows_r2` | 65.9 | 501.3 | 6.636e-3 |
| 4 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 110.8 | 298.2 | 7.122e-3 |
| 8 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 316.1 | 104.5 | 7.265e-3 |
| 16 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 239.9 | 137.7 | 8.363e-3 |
| 32 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 459.3 | 71.9 | 7.700e-3 |
| 64 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 444.4 | 74.3 | 7.629e-3 |

---

### GPU[1]: RX 9060 XT (`gfx1200`)

#### Shape `N=4096, K=4096` (weight = 9.44 MB)

| m | dispatched_arm | median_us | eff_GB_s | rel_L2_vs_f64 |
|---:|---|---:|---:|---:|
| 1 | `grim_dot4_q4k_q81_gemv_4row_u4` | 89.0 | 106.0 | 7.074e-3 |
| 2 | `grim_dot4_q4k_q81_gemv_rows_r2` | 72.2 | 130.8 | 6.636e-3 |
| 4 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 107.1 | 88.1 | 7.122e-3 |
| 8 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 233.6 | 40.4 | 7.265e-3 |
| 16 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 229.8 | 41.1 | 8.363e-3 |
| 32 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 196.5 | 48.0 | 7.700e-3 |
| 64 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 318.4 | 29.6 | 7.629e-3 |

#### Shape `N=14336, K=4096` (weight = 33.03 MB)

| m | dispatched_arm | median_us | eff_GB_s | rel_L2_vs_f64 |
|---:|---|---:|---:|---:|
| 1 | `grim_dot4_q4k_q81_gemv_4row_u4` | 119.6 | 276.2 | 7.074e-3 |
| 2 | `grim_dot4_q4k_q81_gemv_rows_r2` | 105.7 | 312.4 | 6.636e-3 |
| 4 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 191.2 | 172.8 | 7.122e-3 |
| 8 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 303.3 | 108.9 | 7.265e-3 |
| 16 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 249.7 | 132.3 | 8.363e-3 |
| 32 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 449.8 | 73.4 | 7.700e-3 |
| 64 | `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 856.7 | 38.6 | 7.629e-3 |

---

## 2. A/B: `sub_v3` vs `u4` vs `rows` (`GRIM_Q4K_FORCE_ARM=sub_v3|u4|rows`)

Positive percentages indicate `sub_v3` is faster than the comparator arm.

### GPU[0]: RX 9070 XT (`gfx1201`)

#### Shape `N=4096, K=4096`

| m | sub_v3_us | u4_arm | u4_us | rows_arm | rows_us | sub_v3_vs_u4 | sub_v3_vs_rows | sub_v3_rel_L2 |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 1 | 64.2 | `grim_dot4_q4k_q81_gemv_4row_u4` | 73.1 | `grim_dot4_q4k_q81_gemv_rows_r2` | 61.6 | +12.1% | -4.2% | 7.074e-3 |
| 2 | 49.4 | `grim_dot4_q4k_q81_gemv_2row_u4` | 76.0 | `grim_dot4_q4k_q81_gemv_rows_r2` | 66.4 | +35.0% | +25.6% | 6.636e-3 |
| 3 | 56.8 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 81.3 | `grim_dot4_q4k_q81_gemv_rows_r4` | 73.1 | +30.1% | +22.2% | 6.501e-3 |
| 4 | 104.2 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 99.6 | `grim_dot4_q4k_q81_gemv_rows_r4` | 80.3 | -4.6% | -29.7% | 7.122e-3 |
| 6 | 75.3 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 64.0 | `grim_dot4_q4k_q81_gemv_rows_r4` | 57.4 | -17.8% | -31.2% | 6.954e-3 |
| 8 | 158.8 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 79.0 | `grim_dot4_q4k_q81_gemv_rows_r4` | 63.4 | -101.0% | -150.5% | 7.265e-3 |

#### Shape `N=14336, K=4096`

| m | sub_v3_us | u4_arm | u4_us | rows_arm | rows_us | sub_v3_vs_u4 | sub_v3_vs_rows | sub_v3_rel_L2 |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 1 | 58.5 | `grim_dot4_q4k_q81_gemv_4row_u4` | 69.9 | `grim_dot4_q4k_q81_gemv_rows_r2` | 61.9 | +16.3% | +5.4% | 7.074e-3 |
| 2 | 83.2 | `grim_dot4_q4k_q81_gemv_2row_u4` | 88.5 | `grim_dot4_q4k_q81_gemv_rows_r2` | 63.7 | +5.9% | -30.6% | 6.636e-3 |
| 3 | 104.1 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 100.6 | `grim_dot4_q4k_q81_gemv_rows_r4` | 72.9 | -3.5% | -42.7% | 6.501e-3 |
| 4 | 125.7 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 109.7 | `grim_dot4_q4k_q81_gemv_rows_r4` | 77.5 | -14.6% | -62.1% | 7.122e-3 |
| 6 | 166.6 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 131.3 | `grim_dot4_q4k_q81_gemv_rows_r4` | 105.0 | -26.9% | -58.6% | 6.954e-3 |
| 8 | 207.6 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 155.7 | `grim_dot4_q4k_q81_gemv_rows_r4` | 111.0 | -33.3% | -87.1% | 7.265e-3 |

---

### GPU[1]: RX 9060 XT (`gfx1200`)

#### Shape `N=4096, K=4096`

| m | sub_v3_us | u4_arm | u4_us | rows_arm | rows_us | sub_v3_vs_u4 | sub_v3_vs_rows | sub_v3_rel_L2 |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 1 | 96.5 | `grim_dot4_q4k_q81_gemv_4row_u4` | 122.9 | `grim_dot4_q4k_q81_gemv_rows_r2` | 93.0 | +21.5% | -3.7% | 7.074e-3 |
| 2 | 93.8 | `grim_dot4_q4k_q81_gemv_2row_u4` | 131.4 | `grim_dot4_q4k_q81_gemv_rows_r2` | 100.3 | +28.6% | +6.5% | 6.636e-3 |
| 3 | 111.3 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 143.5 | `grim_dot4_q4k_q81_gemv_rows_r4` | 113.7 | +22.4% | +2.1% | 6.501e-3 |
| 4 | 174.2 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 126.3 | `grim_dot4_q4k_q81_gemv_rows_r4` | 95.5 | -37.9% | -82.4% | 7.122e-3 |
| 6 | 165.5 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 142.4 | `grim_dot4_q4k_q81_gemv_rows_r4` | 158.2 | -16.2% | -4.6% | 6.954e-3 |
| 8 | 211.1 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 171.3 | `grim_dot4_q4k_q81_gemv_rows_r4` | 139.9 | -23.3% | -50.9% | 7.265e-3 |

#### Shape `N=14336, K=4096`

| m | sub_v3_us | u4_arm | u4_us | rows_arm | rows_us | sub_v3_vs_u4 | sub_v3_vs_rows | sub_v3_rel_L2 |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 1 | 121.8 | `grim_dot4_q4k_q81_gemv_4row_u4` | 149.8 | `grim_dot4_q4k_q81_gemv_rows_r2` | 115.1 | +18.7% | -5.8% | 7.074e-3 |
| 2 | 179.2 | `grim_dot4_q4k_q81_gemv_2row_u4` | 175.8 | `grim_dot4_q4k_q81_gemv_rows_r2` | 126.8 | -1.9% | -41.3% | 6.636e-3 |
| 3 | 234.6 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 213.4 | `grim_dot4_q4k_q81_gemv_rows_r4` | 152.6 | -9.9% | -53.7% | 6.501e-3 |
| 4 | 293.1 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 248.6 | `grim_dot4_q4k_q81_gemv_rows_r4` | 165.4 | -17.9% | -77.2% | 7.122e-3 |
| 6 | 403.9 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 316.2 | `grim_dot4_q4k_q81_gemv_rows_r4` | 246.0 | -27.7% | -64.2% | 6.954e-3 |
| 8 | 534.5 | `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 297.9 | `grim_dot4_q4k_q81_gemv_rows_r4` | 200.0 | -79.4% | -167.3% | 7.265e-3 |

---

## 3. Verdict: **WIRE at `m == 1` behind `GRIM_SUB_ROWS=1` (KILL for `m >= 2`)**

- **`m == 1`**: `grim_dot4_q4k_q81_gemv_sub_v3_prefetch` beats the current `gfx12` default `4row_u4` by **+12.1% to +16.3%** on RX 9070 XT (`gfx1201`) and **+18.7% to +21.5%** on RX 9060 XT (`gfx1200`), with identical accuracy (`rel_L2 = 7.074e-3` vs `f64`, `max_diff < 1e-3` vs `4row_u4`). Wired behind opt-in `GRIM_SUB_ROWS=1` at `m == 1` only, with accuracy gate + mutation proof (`b1_sub_rows_opt_in_accuracy_and_mutation_proof`). Default dispatch is unchanged.
- **`m >= 2`**: `sub_v3` does not share weight loads across rows (`grid.y = m`), regressing **-30.6% to -41.3%** vs `rows_r2` at `m=2` (33 MB) and **-3.5% to -79.4%** vs `4row_u4_multi` at `m=3..8` (33 MB). Not wired for `m >= 2`.
- **Follow-up note**: `rows_r4` consistently outperformed `4row_u4_multi` at `m=3..8` across both cards (e.g., 111.0 µs vs 155.7 µs at `m=8, N=14336` on `gfx1201`; 200.0 µs vs 297.9 µs on `gfx1200`), already toggleable via `GRIM_Q4K_WINDOW_ROWS=1`.
