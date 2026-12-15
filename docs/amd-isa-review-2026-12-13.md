# AMD ISA review for the quant kernels (2026-12-13, RDNA4 reference)

Source: `old/amd-isa/rdna4-instruction-set-architecture.pdf` ("RDNA4"
Instruction Set Architecture Reference Guide, April 2025). RDNA1/2/3 guides
are in the same folder for comparison. This note keeps only what is
actionable for grim's ROCm quant kernels and the prototype quest
(`plans/prototypes/legacy-quants-20261213/QUEST.md`).

## Integer dot products

The RDNA4 ISA lists four packed integer dot opcodes (VOP3P):

- `V_DOT4_I32_IU8`, `V_DOT4_U32_U8` - 4-way 8-bit dot.
- `V_DOT8_I32_IU4`, `V_DOT8_U32_U4` - 8-way 4-bit dot.

For the IU forms the `NEG[0]`/`NEG[1]` bits are repurposed as per-operand
signedness flags (0 = unsigned, 1 = signed), NOT as negation. For
`V_DOT8_I32_IU4` the ISA pseudo-code reads `A[i] = NEG[0] ? signext(A4) :
zeroext(A4)` and the same for B with `NEG[1]`.

Implication: the hardware dot8 can consume **signed 4-bit weights as well as
unsigned**, which the prototype `proto_dot8` did not use (it fixed B
unsigned). Any future dot8 arm for a signed codebook has a native form.

## WMMA / SWMMAC forms

From Table 41 (WMMA instructions):

- `V_WMMA_I32_16X16X16_IU8` (A 16x16 IU8, B 16x16 IU8, C 16x16 I32) - what the
  MMQ engine uses today.
- `V_WMMA_I32_16X16X16_IU4`.
- `V_WMMA_I32_16X16X32_IU4` (K = 32 of 4-bit) - **twice the K per
  instruction** of the IU8 form.
- Sparse `V_SWMMAC_I32_16X16X32_IU8` and `V_SWMMAC_I32_16X16X64_IU4`.

Implication: for 4-bit operands RDNA4 has a native K=32 MMA
(`V_WMMA_I32_16X16X32_IU4`) that the u4-lane/W4A4 space (quest Q9) and the
MMA-operand permutation idea (quest Q10) could exploit - half the MMA
instructions of the current 16x16x16 IU8 chain. The SWMMAC forms are
structured-sparse (A shown after sparse expansion, i.e. 2:4 metadata), so
they are not drop-in replacements for dense weights.

## Memory instruction widths

- Data share: `DS_LOAD_B32`, `DS_LOAD_B64`, `DS_LOAD_B128` all exist.
- Global/flat: `GLOBAL_LOAD_B128` exists.

Implication: the ldstile inner loop can read 4 weights with one
`DS_LOAD_B128` and 4 activations with one `GLOBAL_LOAD_B128`. The current
SASS uses `ds_load_b32` + `global_load_b32` per MAC. This is the next lever
recorded in quest Q2 after the no-norm fix (1.45x).

## V_DUAL is VALU-only

The VOPD pair table lists only VALU ops (`V_DUAL_FMAC_F32`, `V_DUAL_MUL_F32`,
`V_DUAL_ADD_NC_U32`, ...). No memory instruction appears as a dual-issue
partner.

Implication: the per-MAC load instructions (LDS + global) cannot be folded
into the VALU dual-issue budget; cutting their count (vector widths above)
is the only way to reduce issue pressure.

## Other notes that explain observed SASS

- `S_DELAY_ALU` is an explicit dependency-delay hint; the `s_delay_alu` /
  `s_wait_alu` pairs throughout the ldstile disassembly are compiler-inserted
  dependency waits, normal for RDNA4 and not a defect.
- Wave size is 32 on RDNA (wave32), which is the assumption behind the MMQ
  32-lane row mapping and the ldstile thread mapping.
- `V_WMMA_I32_16X16X16_IU8` with IU operands: NEG[0] = A signedness,
  NEG[1] = B signedness (same repurpose as the dot instructions).

## Machine-readable ISA spec (checked 2026-12-13)

`/opt/radeon-gpu-profiler/utils/isa_spec/amdgpu_isa_rdna4.xml` (12.5 MB,
Radeon GPU Profiler) is the RDNA4 ISA in XML: 1264 instructions with
encodings, operand types/sizes, aliases and functional groups. It has **no
throughput, latency, cycle or bandwidth fields** and no hardware constants
(no LDS size, bank count or wave size), so it cannot explain a kernel's
limiter. It does corroborate details used above: `DS_LOAD_B128` (alias
`DS_READ_B128`), `V_DOT8_I32_IU4` with both sources as `FMT_NUM_PK8_IU4`
(packed 8 x int-or-unsigned 4-bit, i.e. per-operand signedness), and
`V_WMMA_I32_16X16X32_IU4`.

## Ranked leads from this review

1. Hoist the `do_norm` branch in the ldstile kernel - already prototyped at
   1.45x (FINDINGS batch 2e).
2. Vectorize the inner loop with `DS_LOAD_B128` + `GLOBAL_LOAD_B128`, 4 MACs
   per load pair (quest Q2) - **tried**: ~1% at M>=64 once the transposed LDS
   row stride is bank-padded (without padding it is 6.5x slower). The no-norm
   hoist is the worthwhile change; see FINDINGS batch 2f.
3. Try `V_WMMA_I32_16X16X32_IU4` for the 4-bit MMA paths (quest Q9/Q10).
4. Signed-B dot8 for signed codebooks if a dot8 arm is revisited.
