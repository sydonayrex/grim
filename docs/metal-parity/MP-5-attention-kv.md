---
id: MP-5
state: resolved
area: attention-kv
---

Attention/KV extras (MP-5): pre-shuffled paged attention, reshape-and-cache pre-shuffled, MLA absorbed prefill, fused qk-norm+rope and rerope have no Metal kernels; mla_q_kv_norm_split is still a host split (now via grim_copy_strided).

Evidence: kernel-name mapping in [README.md](README.md).
- `rerope` implemented (inverse RoPE at the old position, forward at the new one, interleaved and half-split) with a property-based parity test.
- `mla_absorbed_prefill` implemented (causal multi-query variant of the decode kernel) with a causal parity test.
- `qkv_attention_alibi` implemented (own online-softmax kernel with ALiBi slope bias) with a parity test.
- `mla_absorbed_decode_scaled` implemented (decode kernel now takes an explicit inv_sqrt_d) with a two-scale parity test.
- `qkv_attention_i8` implemented (int8 KV codes with per-position/head scales) with a parity test.
- `qkv_attention_i4` implemented (4-bit packed KV codes) with a parity test.
- `qkv_attention_i2v4` implemented (2-bit K / 4-bit V packed codes) with a parity test.
- `qkv_attention_paged_quant` implemented for the Int8 format (per-tensor scales expanded into the per-slot scale arrays, existing paged-dequant kernel); other formats return Unsupported. Parity test added.
- `qkv_attention_whitecrow` implemented (67-byte blocks: nibbles + bf16 scale + u8 zero) with a parity test.
- `qkv_attention_paged_quant` extended to Fp8E4M3 with a parity test (Int8 path kept signed).
- `qkv_attention_paged_quant` extended to Fp8E5M2 with a parity test.
- `qkv_attention_paged_quant` extended to Int4 (signed packed nibbles) with a parity test.
- `qkv_attention_paged_quant` extended to Fp4E2M1 with a parity test. MxFp4 decode added to the kernel but not yet enabled (parity mismatch under investigation); MxFp8, NvFp4 and NutFp4 remain.
- `qkv_attention_paged_quant` extended to MxFp8 with an isolated decode parity test.
- `qkv_attention_paged_quant` extended to NvFp4 with an isolated decode parity test. NutFp4 remains.
- `qkv_attention_paged_quant` extended to NutFp4 (special magnitudes selected by the scale byte). All nine PagedKvQuantFormat variants are now implemented.
