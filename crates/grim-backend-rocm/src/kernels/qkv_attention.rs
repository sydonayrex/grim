//! Phase-1 fused QKV-attention HIP kernel. [see: `grim_qkv_attention_kernel_spec.md`, `rocm-hip-kernels`]

extern crate alloc;

/// Pure parser for the legacy `GRIM_F16_KV` flag. Split out of
/// [`kv_f16_enabled`] so the mapping is unit-testable without touching the
/// process-global environment (which parallel tests share), and so the
/// Qwen35 resolver can share one definition instead of re-parsing the flag
/// with different spellings.
///
/// `None` (unset) is `false`. Only an explicit `0`/`false`/`off`/`no`
/// (case-insensitive) disables; any other value — including garbage — reads
/// as "enabled".
pub fn parse_f16_kv_env(v: Option<&str>) -> bool {
    match v {
        Some(v) => {
            let v = v.trim();
            !(v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no"))
        }
        None => false,
    }
}

/// GRAVE Phase 1: store the LFM2-family KV arena in f16 (2 bytes/element)
/// instead of f32 — halves attention bytes. Read at arena allocation sites
/// (launchers derive representation from storage instead). LFM2-family
/// only; other models' arenas are unaffected while the default is off.
pub fn kv_f16_enabled() -> bool {
    parse_f16_kv_env(std::env::var("GRIM_F16_KV").ok().as_deref())
}

/// The `GRIM_F16_KV` flag read in the **disabled** sense: `true` only when the
/// value is an explicit off spelling. Models whose DEFAULT is f16 (they opt
/// OUT of f16 rather than in) must use this, because
/// [`parse_f16_kv_env`] treats *unset* as "off" — correct for the f32-default
/// backend, wrong for a f16-default model.
///
/// Invariant (pinned by `f16_kv_flag_senses_are_complements`):
/// `parse_f16_kv_env(v) == !f16_kv_explicitly_disabled(v)`.
pub fn f16_kv_explicitly_disabled(v: Option<&str>) -> bool {
    match v {
        Some(v) => {
            let v = v.trim();
            v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no")
        }
        None => false,
    }
}

/// Phase-3 KV-eviction ring policy handed to the graph kernels.
///
/// `cap_rows <= 0` means "no cap": the arena grows with the context and every
/// kernel behaves exactly as before eviction existed. Otherwise the arena
/// holds `cap_rows` token rows — `sink_rows` pinned attention sinks followed
/// by the newest `cap_rows - sink_rows` tokens, overwritten in place. See
/// `grim_kv_ring_row` for the mapping and why the live set stays contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRingPolicy {
    pub cap_rows: i32,
    pub sink_rows: i32,
}

impl KvRingPolicy {
    /// No eviction: the identity for every ring kernel.
    pub const UNLIMITED: Self = Self {
        cap_rows: 0,
        sink_rows: 0,
    };

    /// Build a policy, clamping sinks into `[0, cap_rows - 1]` so a bad
    /// `GRIM_KV_SINKS` can never consume the whole arena (which would make the
    /// ring degenerate to `t % cap_rows` and drop the sinks).
    pub fn new(cap_rows: usize, sink_rows: usize) -> Self {
        if cap_rows == 0 {
            return Self::UNLIMITED;
        }
        let cap = i32::try_from(cap_rows).unwrap_or(i32::MAX);
        let sink = i32::try_from(sink_rows)
            .unwrap_or(i32::MAX)
            .min(cap - 1)
            .max(0);
        Self {
            cap_rows: cap,
            sink_rows: sink,
        }
    }

    pub fn is_limited(self) -> bool {
        self.cap_rows > 0
    }

    /// Host twin of `grim_kv_ring_row`: the arena row an ABSOLUTE token row
    /// maps to. `KvRingPolicy::row_matches_device_arithmetic` pins this against
    /// the inlined device formula, and every host-side caller (the eager
    /// append, the capture-topology validators) goes through here so there is
    /// exactly one copy of the mapping in Rust.
    pub fn row(self, t: usize) -> usize {
        if self.cap_rows <= 0 {
            return t;
        }
        let t = t as i64;
        let cap = self.cap_rows as i64;
        if t < cap {
            return t as usize;
        }
        let span = cap - self.sink_rows as i64;
        if span <= 0 {
            return (t % cap) as usize;
        }
        (self.sink_rows as i64 + (t - self.sink_rows as i64) % span) as usize
    }
}

/// Dense KV-arena representation on ROCm.
///
/// `GRIM_KV_ARENA=f32|f16|int8` wins when set; otherwise the legacy
/// `GRIM_F16_KV` maps on (any non-`0`/`false`) to F16 and anything else to
/// F32. Global default is F32 — models opt into narrower formats through
/// their own `kv_arena_dtype` (Qwen35 defaults to F16; int8 is always
/// explicit). Launchers never read this: they derive the representation
/// from arena storage (storage truth).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KvArenaFormat {
    F32,
    F16,
    Int8,
    Int4,
    /// Q8_1 Dot4 KV Format: 36 bytes per 32 values [d: fp16][sum: fp16][32 x int8 codes].
    /// Vectorized dot4 decode on RDNA3/4 via v_dot4_i32_iu8 (3.7x faster than F16, 2.4x faster than I8).
    Q8_1,
    /// Asymmetric K8V4: Q8_1 Keys (36 B/32 elems) + Q4_1 Values (20 B/32 elems: [d: fp16][m: fp16][16 B u4 nibbles]).
    /// Saves -1.00 GiB/card at 262,144 context while keeping K at full 8-bit precision.
    K8V4,
    /// Asymmetric K6V4: 6-bit Keys (28 B/32 elems: [d: f16][pad: f16][24 B = 32 x
    /// 6-bit two's-complement codes, LSB-first]) + Q4_1 Values (20 B/32 elems).
    /// 0.75 B per KV element vs K8V4's 0.875. The 2-byte pad keeps every block
    /// 4-byte aligned so the K decode can use 32-bit loads; codes are
    /// sign-extended to int8 so the existing `sudot4` path is reused.
    K6V4,
    /// Asymmetric 2-bit keys / 4-bit values (WS-3A). The representation is
    /// declared here so the selector is first-class and cannot be mistaken for
    /// another format, but its DEVICE KERNELS DO NOT EXIST YET — every arena
    /// entry point must refuse it rather than fall through (int2v4 and int8 are
    /// both byte-addressed, so a fallthrough would serve 2-bit codes as 8-bit).
    Int2V4,
    /// WhiteCrow (u4 group-128 OSTQuant): unsigned 4-bit codes quantized over
    /// **flat contiguous 128-value groups** of the arena (`grp = flat_idx/128`,
    /// exactly the paged `dequant_kv_element(format=9)` grouping), each carrying
    /// an inline bf16 scale + u8 zero — 67 bytes per 128 values.
    ///
    /// Unlike Int8/Int4/Int2V4, whose scale sidecars are per-(row, kv_head)
    /// f32 vectors, WhiteCrow's scale/zero ride INSIDE the interleaved 67-byte
    /// blocks in the arena itself; there is no separate f32 scale sidecar. The
    /// per-element width is the non-uniform 67/128 ≈ 0.523 (codes + inline
    /// scale/zero amortized over the group).
    WhiteCrow,
    /// FWHT + Lloyd-Max 4-bit KV quantization (`grim_kvq_lloyd_*`, KVQ-1..3).
    Kv4,
    /// FWHT + Lloyd-Max 5-bit KV quantization (`grim_kvq_lloyd_*`, KVQ-1..3).
    Kv5,
    /// FWHT + Lloyd-Max 6-bit KV quantization (`grim_kvq_lloyd_*`, KVQ-1..3).
    Kv6,
    /// FP4 E2M1 group-32 KV quantization (`grim_kv_append_fp4_e2m1` / `grim_kv_attend_fp4_e2m1`).
    /// 20 bytes per 32 values: `[scale: f32][16 x u8 packed E2M1 nibbles]` = 0.625 B/elem.
    Fp4,
}

impl KvArenaFormat {
    /// Bytes per stored element, excluding sidecars (scales ride separately).
    /// `Int2V4` is the average of its two widths: 2-bit K + 4-bit V.
    /// `WhiteCrow` is the amortized width of its interleaved 67-byte blocks
    /// (67 bytes per 128 values), since its scale/zero ride inline.
    ///
    /// The KVQ rows (`Kv4/Kv5/Kv6`) are an UPPER bound: 36/44/52 bytes per 64
    /// values is exact at `head_dim = 64` and overstates wider heads, where
    /// the 4-byte block header amortizes over more values. Arena sizing
    /// reserves from this figure, so the bound must hold -
    /// `kv_arena_size_tracks_the_representation` pins it at hd 64/128/256.
    pub fn bytes_per_elem(self) -> f32 {
        match self {
            KvArenaFormat::F32 => 4.0,
            KvArenaFormat::F16 => 2.0,
            KvArenaFormat::Int8 => 1.0,
            KvArenaFormat::Q8_1 => 36.0 / 32.0,
            KvArenaFormat::K8V4 => (36.0 + 20.0) / 64.0,
            KvArenaFormat::K6V4 => (28.0 + 20.0) / 64.0,
            KvArenaFormat::Int4 => 0.5,
            KvArenaFormat::Int2V4 => 0.375,
            KvArenaFormat::WhiteCrow => 67.0 / 128.0,
            KvArenaFormat::Kv4 => 36.0 / 64.0,
            KvArenaFormat::Kv5 => 44.0 / 64.0,
            KvArenaFormat::Kv6 => 52.0 / 64.0,
            KvArenaFormat::Fp4 => 20.0 / 32.0,
        }
    }

    /// Returns `Some(4 | 5 | 6)` for FWHT+Lloyd-Max KVQ formats, `None` otherwise.
    pub fn kvq_lloyd_bits(self) -> Option<u32> {
        match self {
            KvArenaFormat::Kv4 => Some(4),
            KvArenaFormat::Kv5 => Some(5),
            KvArenaFormat::Kv6 => Some(6),
            _ => None,
        }
    }

    /// True for representations whose device kernels are implemented. Every
    /// declared format is implemented as of WS-3A (`int2v4` gained its 2-bit-K
    /// quantizer and its mixed-width attention kernel); the query stays so a
    /// future format can declare itself incomplete and be refused centrally.
    pub fn has_device_kernels(self) -> bool {
        match self {
            // B3 landed the eager decode kernel only; the graph split-K pair is
            // still missing, so `graph_kernel_pair` remains false for K6V4.
            KvArenaFormat::K6V4 => true,
            KvArenaFormat::F32
            | KvArenaFormat::F16
            | KvArenaFormat::Int8
            | KvArenaFormat::Q8_1
            | KvArenaFormat::K8V4
            | KvArenaFormat::Int4
            | KvArenaFormat::Int2V4
            | KvArenaFormat::WhiteCrow
            | KvArenaFormat::Kv4
            | KvArenaFormat::Kv5
            | KvArenaFormat::Kv6
            | KvArenaFormat::Fp4 => true,
        }
    }

    /// True when a DEVICE-TOTAL (graph-capturable) append + attention pair
    /// exists for this format.
    ///
    /// Distinct from [`Self::has_device_kernels`], which is about the EAGER
    /// path: K2V4 has eager kernels and no graph pair, so the two questions have
    /// different answers and must not share a predicate. The capture sites ask
    /// THIS one, because the eager kernels cannot be captured — the K2V4
    /// attention kernel is single-slot (no `batch`, no `slot_stride`, no device
    /// `total_dev`), so capture would bake a host scalar into the graph.
    pub fn graph_kernel_pair(self) -> bool {
        matches!(
            self,
            KvArenaFormat::Q8_1
                | KvArenaFormat::K8V4
                | KvArenaFormat::K6V4
                | KvArenaFormat::Int8
                | KvArenaFormat::Int4
                | KvArenaFormat::WhiteCrow
                | KvArenaFormat::Kv4
                | KvArenaFormat::Kv5
                | KvArenaFormat::Kv6
        )
    }
}

/// Pure parser for an explicit `GRIM_KV_ARENA` value. `None` means "not one
/// of the known spellings" — the caller decides whether that is a typo
/// (warn, fall back) or simply unset. This is the SINGLE place the explicit
/// format spellings live; the Qwen35 model resolver delegates here too, so an
/// explicit `GRIM_KV_ARENA` can never be read two different ways.
pub fn parse_kv_arena_env(v: &str) -> Option<KvArenaFormat> {
    match v {
        "f32" => Some(KvArenaFormat::F32),
        "f16" => Some(KvArenaFormat::F16),
        "int8" | "i8" | "q8" => Some(KvArenaFormat::Int8),
        "q8_1" | "q81" | "dot4_q81" => Some(KvArenaFormat::Q8_1),
        "k8v4" | "q8v4" | "int8v4" => Some(KvArenaFormat::K8V4),
        "k6v4" => Some(KvArenaFormat::K6V4),
        "int4" | "i4" | "q4" => Some(KvArenaFormat::Int4),
        // WS-3A: asymmetric bits. Resolves, then every graph entry point
        // refuses it (`graph_kernel_pair` == false) instead of mis-serving;
        // the EAGER kernels for it exist (`has_device_kernels` == true).
        "int2v4" | "i2v4" | "k2v4" => Some(KvArenaFormat::Int2V4),
        // WhiteCrow u4 group-128 OSTQuant (sudot8-friendly on RDNA3/4).
        "whitecrow" | "w4a4" => Some(KvArenaFormat::WhiteCrow),
        // KVQ-2: FWHT + Lloyd-Max 4/5/6-bit KV quantization.
        "kv4" => Some(KvArenaFormat::Kv4),
        "kv5" => Some(KvArenaFormat::Kv5),
        "kv6" => Some(KvArenaFormat::Kv6),
        "fp4" | "e2m1" | "kv_fp4" => Some(KvArenaFormat::Fp4),
        _ => None,
    }
}

/// Pure core of [`kv_arena_format`]: resolve from already-read env strings.
/// Kept pure so the mapping is unit-testable without the process-global
/// environment.
pub(crate) fn resolve_kv_arena_format(arena: Option<&str>, f16_kv: Option<&str>) -> KvArenaFormat {
    match arena {
        Some(v) => parse_kv_arena_env(v).unwrap_or_else(|| {
            eprintln!("[kv] GRIM_KV_ARENA={v:?} unrecognized (f32|f16|int8|q8_1|int4); using KV4");
            KvArenaFormat::Kv4
        }),
        None => {
            if parse_f16_kv_env(f16_kv) {
                KvArenaFormat::F16
            } else {
                // Default to the KV4 Lloyd arena on ROCm: 0.5625 B per KV
                // element (half of Q8_1) and it clears the 8-bit quality bars
                // (99.48% top-1, mean KL 5e-4 vs f16). Every model without an
                // explicit GRIM_KV_ARENA gets it, so a caller that needs the
                // old behavior sets GRIM_KV_ARENA=q8_1.
                KvArenaFormat::Kv4
            }
        }
    }
}

/// Resolve the dense-arena representation (see [`KvArenaFormat`]).
pub fn kv_arena_format() -> KvArenaFormat {
    let arena = std::env::var("GRIM_KV_ARENA").ok();
    let f16 = std::env::var("GRIM_F16_KV").ok();
    resolve_kv_arena_format(arena.as_deref(), f16.as_deref())
}

/// Triangle attention (Track B / B1) kernel parameters `(sink, window)`.
///
/// Returns `(0, 0)` unless `GRIM_TRIANGLE_ATTENTION` is truthy. When enabled,
/// `GRIM_TRIANGLE_SINK` (default 4) and `GRIM_TRIANGLE_WINDOW` (default 256)
/// override the mask geometry. Kept in the backend crate (rather than reading
/// the transformer's helper) so every kernel launcher sees the same knobs.
pub fn triangle_mask_params() -> (i32, i32) {
    let on = match std::env::var("GRIM_TRIANGLE_ATTENTION") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"),
        Err(_) => false,
    };
    if !on {
        return (0, 0);
    }
    let parse = |name: &str, default: i32| -> i32 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .unwrap_or(default)
    };
    (
        parse("GRIM_TRIANGLE_SINK", 4),
        parse("GRIM_TRIANGLE_WINDOW", 256),
    )
}

/// HIP source for `grim_qkv_attention`. [see: `COMPUTE_KERNEL_SOURCE`, `lib.rs::RocmDevice::qkv_attention`, `j`, `__shared__`]
pub const KERNEL_SOURCE: &str = r#"
// HIPRTC compiles this unit standalone: provide the infinity constant the
// masked-tile softmax kernels rely on (C <math.h> is not pulled in).
#ifndef INFINITY
#define INFINITY (__builtin_huge_valf())
#endif
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,   // absolute position of q[head, 0, *]
    float inv_sqrt_d,
    int window_lo,      // sliding-window lower bound: max(0, abs_i - window + 1).
                        // Pass 0 for full causal attention (no window).
    float softcap,      // logit softcapping cap (e.g. 50.0f for Gemma-2). Pass <=0.0f to disable.
                        // WI-F2 - fused O-projection epilogue.
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    // ALiBi per-head slopes [num_heads]. When has_alibi != 0 the score for
    // query abs_i / key j gains slopes[h] * (j - abs_i). Pass null/0 to skip.
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    // Triangle attention (Track B / B1): keep key j for query abs_i iff
    // j < triangle_sink || j >= abs_i - triangle_window + 1. Both <= 0 disables.
    int triangle_sink,
    int triangle_window
) {
    // grid = (seq_len, num_heads, 1); block = (blockDim.x, 1, 1).
    // The host launches block_dim_x = 128 on RDNA2 (gfx1036, Wave32: 4 wavefronts) or 256 on.
    const int i = blockIdx.x;             // query position (0..seq_len)
    const int h = blockIdx.y;             // head index
    if (i >= seq_len || h >= num_heads) return;

    // GQA mapping: every (num_heads/num_kv_heads) query heads share one kv_head.
    // The host validates that num_heads % num_kv_heads == 0, so this is exact.
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;

    // Pointers to this head's q column / kv column.
    // Layouts (Phase-1 contract): q: [seq_len, num_heads, head_dim] -> q_offset = (i * num_heads + h).
    const int q_offset = (i * num_heads + h) * head_dim;

    // Cache offset: query position i within this call is at absolute position
    // (cache_offset + i). All past K/V positions are valid up to that.
    const int abs_i = cache_offset + i;

    // ────────────────────────────────────────────────────────────────────── Phase 1: online softmax.
    // Running max + running weighted sum, no full score vector materialized; kv_seq_len may exceed the.
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    // num_waves = actual launched block size / wave size.
    // Uses blockDim.x (not a compile-time constant) so it matches the real launch: 128 on gfx1036.
    const int num_waves = blockDim.x / wave_size;

    // Every head_dim axis loop must cover the SAME range as the q staging loop
    // (8 chunks). It used to be 4, which covered only 4*wave_size = 128 dims, so
    // for head_dim 256 the upper half of every output row was never written and
    // read back as whatever the allocation held - observed as exactly half the
    // output elements wrong. s_acc[8][260] and the head_dim>256 guard already
    // assumed 256.
    const int d = lane_id;
    const bool thread_active = d < head_dim;

    // Hardware-aware head-dim cap.
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    // Per-wavefront partials published to LDS for the wave-0 merge.
    // Sized to worst-case 8 wavefronts (RDNA iGPU Wave32 + block 256 host path) and head.
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    // Causal KV range for this query: [lo, hi) where: hi = min(abs_i + 1, kv_seq_len) (standard causal upper bound) lo = window_lo (0 for full attention; sliding lower
    // bound for SWA) `window_lo` is pre-computed on the host as max(0, abs_i - window + 1) so the kernel stays branch-free for the common full-causal case (window_lo == 0).
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;             // 0 for full causal; >= 0 for SWA
    const int range_len = hi - lo;        // may be 0 if lo >= hi (empty window)

    // Quarter-stride partitioning of [lo, hi) across the wavefronts.
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    // j_start / j_end are offsets into [0, range_len); add `lo` when accessing KV.
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // Fast-path GQA key/value stride pointers
    const float* __restrict__ k_head = &k_tensor[kv_head * head_dim];
    const float* __restrict__ v_head = &v_tensor[kv_head * head_dim];
    const int kv_stride = num_kv_heads * head_dim;

    // Stage this lane's strided slice of q into registers ONCE for the V
    // accumulation pass (each lane owns its strided output dims). The Q·K dot
    // product itself is computed sequentially on lane 0 below.
    float q_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        int dd = lane_id + chunk * wave_size;
        q_reg[chunk] = (dd < head_dim) ? q[q_offset + dd] : 0.0f;
    }

    // Inner loop: online-softmax over assigned range [lo + j_start, lo + j_end)
    const bool triangle_on = (triangle_sink > 0 || triangle_window > 0);
    const int triangle_lo = (triangle_window > 0) ? (abs_i - triangle_window + 1) : 0;
    for (int j = lo + j_start; j < lo + j_end; ++j) {
        if (triangle_on && j >= triangle_sink && j < triangle_lo) continue;
        // Sequential dot product Q.K on lane 0 using DOUBLE precision accumulation
        // (matching CPU reference which uses ggml_float=double for ggml_vec_dot_f32),
        // then broadcast score to all lanes. Replaces the __shfl_xor_sync butterfly
        // reduction which reassociates f32 adds across lanes and diverges from
        // host reference accumulation order.
        //
        // Critical: compute each product in f32 first (x[i]*y[i]), then convert to
        // double for accumulation — matching ggml_vec_dot_f32's scalar path where
        // each product is f32-rounded before double-precision accumulation.
        // __shfl_sync only carries 32 bits, so we split the double into high/low
        // halves, shuffle each, and reconstruct on all lanes.
        double score_d = 0.0;
        if (lane_id == 0) {
            for (int dd = 0; dd < head_dim; ++dd) {
                score_d += (double)(q[q_offset + dd] * k_head[j * kv_stride + dd]);
            }
        }
        const unsigned long long shfl_mask = 0xffffffffffffffffULL;
        unsigned int score_hi = 0, score_lo = 0;
        if (lane_id == 0) {
            unsigned int* score_bits = (unsigned int*)&score_d;
            score_hi = score_bits[1];
            score_lo = score_bits[0];
        }
        score_hi = __shfl_sync(shfl_mask, score_hi, 0);
        score_lo = __shfl_sync(shfl_mask, score_lo, 0);
        unsigned int score_bits_arr[2] = { score_lo, score_hi };
        float score = (float)(*(double*)score_bits_arr);
        score *= inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) {
            score += alibi_slopes[h] * (float)(j - abs_i);
        }

        // Online-softmax update
        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                if (score > old_max) {
                    out_acc[chunk] *= scale_old;
                }
                out_acc[chunk] += scale_new * v_head[j * (num_kv_heads * head_dim) + d];
            }
        }
    }

    // Publish per-wavefront partials to LDS. max/sum are wavefront-uniform (all lanes see same j_start/j_end loop range).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    // Wave 0 merges the partials from every wave into one (max, sum, acc[d]).
    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    // Reconstruct this lane's slice of the normalized attention vector.
    float attn_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        attn_reg[chunk] = 0.0f;
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            attn_reg[chunk] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = attn_reg[chunk];
            }
        }
    } else {
        // WI-F2 fused O-projection epilogue. Each wave-0 lane owns its strided slice of the head_dim axis; per output column oc
        // the lane partial is butterfly-reduced across the wavefront and lane 0 atomically accumulates into the (host-zeroed) fused output row.
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            #pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                int d = lane_id + chunk * wave_size;
                if (d < head_dim) {
                    partial += attn_reg[chunk] * o_proj_w[(h * head_dim + d) * o_dim + oc];
                }
            }
            #pragma unroll
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[i * o_dim + oc], partial);
            }
        }
    }

    if (tid == 0) {
        if (out_max != nullptr) {
            out_max[i * num_heads + h] = m_final;
        }
        if (out_sum != nullptr) {
            out_sum[i * num_heads + h] = sum_final;
        }
    }
}


// int8-KV variant of `grim_qkv_attention` (Phase 2 KV shrink): identical
// math, K/V rows read as biased-u8 codes with f32 per-(row,kv_head)
// scales. q, out, and all epilogues are untouched f32.
// SPEED-DOT4: Q8_1 KV Dot4 Variant 1 (Sequential dot4 across 32-elem blocks on lane 0)
// K and V tensors store contiguous 36-byte Q8_1 blocks: [d: f16][s: f16][qs: 32 x int8].
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_q81kv(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;

    const int lane_id = threadIdx.x % 32;
    const int wave_id = threadIdx.x / 32;
    const int num_waves = blockDim.x / 32;

    const int abs_i = cache_offset + i;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;
    const int range_len = hi - lo;

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int num_blocks = head_dim / 32;
    // Q stays in full f32 — the reference keeps Q in f16, and quantizing Q
    // to int8 per block (the previous sudot4 form) injected a per-block
    // error the reference does not have (Gate D token 3 near-tie flip).
    float q_reg[8];
    if (lane_id < head_dim) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
        }
    }

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const int blk_stride = 36;
    const int row_stride = num_kv_heads * num_blocks * blk_stride;

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        float score = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            if (idx < head_dim) {
                const unsigned char* k_blk = k_tensor + (long long)j * row_stride
                    + ((long long)kv_head * num_blocks + (idx >> 5)) * blk_stride;
                __half khalf;
                __builtin_memcpy(&khalf, k_blk, sizeof(khalf));
                float kd = __half2float(khalf);
                signed char kcode = ((const signed char*)(k_blk + 4))[idx & 31];
                score += q_reg[c] * ((float)kcode * kd);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            score += __shfl_xor(score, off);
        }
        score *= inv_sqrt_d;

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;

        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * 32;
            if (d < head_dim) {
                int blk = d / 32;
                int e = d % 32;
                const unsigned char* v_blk = v_tensor + (long long)j * row_stride + ((long long)kv_head * num_blocks + blk) * blk_stride;
                __half vhalf;
                __builtin_memcpy(&vhalf, v_blk, sizeof(vhalf));
                float vd = __half2float(vhalf);
                signed char code = ((const signed char*)(v_blk + 4))[e];
                float v_val = (float)code * vd;

                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_val;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            float acc_final = 0.0f;
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            out[q_offset + d] = acc_final * inv_sum;
        }
    }

    const int tid = threadIdx.x;
    if (tid == 0) {
        if (out_max != nullptr) out_max[i * num_heads + h] = m_final;
        if (out_sum != nullptr) out_sum[i * num_heads + h] = sum_final;
    }
}

// SPEED-DOT4: Q8_1 KV Dot4 Variant 2 (Cooperative Warp-Distributed Dot4 with Warp Shuffle Reduction)
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_q81kv_v2_coop(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;

    const int lane_id = threadIdx.x % 32;
    const int wave_id = threadIdx.x / 32;
    const int num_waves = blockDim.x / 32;

    const int abs_i = cache_offset + i;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;
    const int range_len = hi - lo;

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int num_blocks = head_dim / 32;
    // Q stays in full f32 — see the V1/graph-kernel notes: quantizing Q to
    // int8 per block injected an error the reference does not have.
    float q_reg[8];
    if (lane_id < head_dim) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
        }
    }

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const int blk_stride = 36;
    const int row_stride = num_kv_heads * num_blocks * blk_stride;

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        // Bounds guard: abs_i has no lower clamp, so when kv_seq_len < seq_len
        // (or window/lo math goes negative) the split range can produce j
        // outside the arena. Skipping is correct: such rows are fully masked.
        if (j < 0 || j >= kv_seq_len) continue;
        float lane_contrib = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            if (idx < head_dim) {
                const unsigned char* k_blk = k_tensor + (long long)j * row_stride
                    + ((long long)kv_head * num_blocks + (idx >> 5)) * blk_stride;
                __half khalf;
                __builtin_memcpy(&khalf, k_blk, sizeof(khalf));
                float kd = __half2float(khalf);
                signed char kcode = ((const signed char*)(k_blk + 4))[idx & 31];
                lane_contrib += q_reg[c] * ((float)kcode * kd);
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lane_contrib += __shfl_xor(lane_contrib, off);
        }
        float score = lane_contrib * inv_sqrt_d;

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;

        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * 32;
            if (d < head_dim) {
                int blk = d / 32;
                int e = d % 32;
                const unsigned char* v_blk = v_tensor + (long long)j * row_stride + ((long long)kv_head * num_blocks + blk) * blk_stride;
                __half vhalf;
                __builtin_memcpy(&vhalf, v_blk, sizeof(vhalf));
                float vd = __half2float(vhalf);
                signed char code = ((const signed char*)(v_blk + 4))[e];
                float v_val = (float)code * vd;

                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_val;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            float acc_final = 0.0f;
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            out[q_offset + d] = acc_final * inv_sum;
        }
    }

    const int tid = threadIdx.x;
    if (tid == 0) {
        if (out_max != nullptr) out_max[i * num_heads + h] = m_final;
        if (out_sum != nullptr) out_sum[i * num_heads + h] = sum_final;
    }
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_i8kv(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,   // absolute position of q[head, 0, *]
    float inv_sqrt_d,
    int window_lo,      // sliding-window lower bound: max(0, abs_i - window + 1).
                        // Pass 0 for full causal attention (no window).
    float softcap,      // logit softcapping cap (e.g. 50.0f for Gemma-2). Pass <=0.0f to disable.
                        // WI-F2 - fused O-projection epilogue.
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    // ALiBi per-head slopes [num_heads]. When has_alibi != 0 the score for
    // query abs_i / key j gains slopes[h] * (j - abs_i). Pass null/0 to skip.
    const float* __restrict__ alibi_slopes,
    int has_alibi
) {
    // grid = (seq_len, num_heads, 1); block = (blockDim.x, 1, 1).
    // The host launches block_dim_x = 128 on RDNA2 (gfx1036, Wave32: 4 wavefronts) or 256 on.
    const int i = blockIdx.x;             // query position (0..seq_len)
    const int h = blockIdx.y;             // head index
    if (i >= seq_len || h >= num_heads) return;

    // GQA mapping: every (num_heads/num_kv_heads) query heads share one kv_head.
    // The host validates that num_heads % num_kv_heads == 0, so this is exact.
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;

    // Pointers to this head's q column / kv column.
    // Layouts (Phase-1 contract): q: [seq_len, num_heads, head_dim] -> q_offset = (i * num_heads + h).
    const int q_offset = (i * num_heads + h) * head_dim;

    // Cache offset: query position i within this call is at absolute position
    // (cache_offset + i). All past K/V positions are valid up to that.
    const int abs_i = cache_offset + i;

    // ────────────────────────────────────────────────────────────────────── Phase 1: online softmax.
    // Running max + running weighted sum, no full score vector materialized; kv_seq_len may exceed the.
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    // num_waves = actual launched block size / wave size.
    // Uses blockDim.x (not a compile-time constant) so it matches the real launch: 128 on gfx1036.
    const int num_waves = blockDim.x / wave_size;

    // Every head_dim axis loop must cover the SAME range as the q staging loop
    // (8 chunks). It used to be 4, which covered only 4*wave_size = 128 dims, so
    // for head_dim 256 the upper half of every output row was never written and
    // read back as whatever the allocation held - observed as exactly half the
    // output elements wrong. s_acc[8][260] and the head_dim>256 guard already
    // assumed 256.
    const int d = lane_id;
    const bool thread_active = d < head_dim;

    // Hardware-aware head-dim cap.
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    // Per-wavefront partials published to LDS for the wave-0 merge.
    // Sized to worst-case 8 wavefronts (RDNA iGPU Wave32 + block 256 host path) and head.
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    // Causal KV range for this query: [lo, hi) where: hi = min(abs_i + 1, kv_seq_len) (standard causal upper bound) lo = window_lo (0 for full attention; sliding lower
    // bound for SWA) `window_lo` is pre-computed on the host as max(0, abs_i - window + 1) so the kernel stays branch-free for the common full-causal case (window_lo == 0).
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;             // 0 for full causal; >= 0 for SWA
    const int range_len = hi - lo;        // may be 0 if lo >= hi (empty window)

    // Quarter-stride partitioning of [lo, hi) across the wavefronts.
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    // j_start / j_end are offsets into [0, range_len); add `lo` when accessing KV.
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // Fast-path GQA key/value stride pointers
    // int8-KV variant (Phase 2): codes are u8 (biased +128, same element
    // layout as f32 rows, 1 B/elem); scales are f32 per (row, kv_head).
    const unsigned char* __restrict__ k_u8 =
        ((const unsigned char*)k_tensor) + (long long)kv_head * head_dim;
    const unsigned char* __restrict__ v_u8 =
        ((const unsigned char*)v_tensor) + (long long)kv_head * head_dim;
    const int kv_stride = num_kv_heads * head_dim;

    // Stage this lane's strided slice of q into registers ONCE.
    // The previous form re-fetched the whole q head from global memory on every KV token.
    float q_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        int dd = lane_id + chunk * wave_size;
        q_reg[chunk] = (dd < head_dim) ? q[q_offset + dd] : 0.0f;
    }

    // Inner loop: online-softmax over assigned range [lo + j_start, lo + j_end)
    for (int j = lo + j_start; j < lo + j_end; ++j) {
        // Sequential dot product Q.K on lane 0 (matching CPU reference order),
        // then broadcast score to all lanes. Replaces __shfl_xor_sync butterfly
        // reduction which reassociates f32 adds across lanes.
        float score = 0.0f;
        if (lane_id == 0) {
            for (int dd = 0; dd < head_dim; ++dd) {
                float k_dq = ((float)((int)k_u8[j * kv_stride + dd] - 128) / 127.0f)
                    * k_scales[(long long)j * num_kv_heads + kv_head];
                score += q[q_offset + dd] * k_dq;
            }
        }
        const unsigned long long shfl_mask = 0xffffffffffffffffULL;
        score = __shfl_sync(shfl_mask, score, 0);
        score *= inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) {
            score += alibi_slopes[h] * (float)(j - abs_i);
        }

        // Online-softmax update
        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                float v_dq = ((float)((int)v_u8[j * (num_kv_heads * head_dim) + d] - 128) / 127.0f)
                    * v_scales[(long long)j * num_kv_heads + kv_head];
                // Two-step accumulation matching CPU reference:
                //   acc *= scale_old;  acc += scale_new * v_dq
                out_acc[chunk] *= scale_old;
                out_acc[chunk] += scale_new * v_dq;
            }
        }
    }

    // Publish per-wavefront partials to LDS. max/sum are wavefront-uniform (all lanes see same j_start/j_end loop range).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    // Wave 0 merges the partials from every wave into one (max, sum, acc[d]).
    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    // Reconstruct this lane's slice of the normalized attention vector.
    float attn_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        attn_reg[chunk] = 0.0f;
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            attn_reg[chunk] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = attn_reg[chunk];
            }
        }
    } else {
        // WI-F2 fused O-projection epilogue. Each wave-0 lane owns its strided slice of the head_dim axis; per output column oc
        // the lane partial is butterfly-reduced across the wavefront and lane 0 atomically accumulates into the (host-zeroed) fused output row.
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            #pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                int d = lane_id + chunk * wave_size;
                if (d < head_dim) {
                    partial += attn_reg[chunk] * o_proj_w[(h * head_dim + d) * o_dim + oc];
                }
            }
            #pragma unroll
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[i * o_dim + oc], partial);
            }
        }
    }

    if (tid == 0) {
        if (out_max != nullptr) {
            out_max[i * num_heads + h] = m_final;
        }
        if (out_sum != nullptr) {
            out_sum[i * num_heads + h] = sum_final;
        }
    }
}

// int4-KV variant of `grim_qkv_attention` (Phase 3 KV shrink: ~2.2GB @ 262K):
// K/V rows read as packed nibbles (2 values per byte, low nibble first,
// biased by +7, range -7..+7 mapped to 0..14).
// Scales are f32 per (row, kv_head).
// q, out, and all epilogues are untouched f32.
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_i4kv(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;
    const int abs_i = cache_offset + i;

    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;
    const int range_len = hi - lo;

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // Packed int4 storage: 2 values per byte. Row stride in bytes is (num_kv_heads * head_dim) / 2.
    // Offset for head is (kv_head * head_dim) / 2 bytes.
    const int kv_stride_bytes = (num_kv_heads * head_dim) / 2;
    const int head_offset_bytes = (kv_head * head_dim) / 2;
    const unsigned char* __restrict__ k_bytes = k_tensor + head_offset_bytes;
    const unsigned char* __restrict__ v_bytes = v_tensor + head_offset_bytes;

    float q_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        int dd = lane_id + chunk * wave_size;
        q_reg[chunk] = (dd < head_dim) ? q[q_offset + dd] : 0.0f;
    }

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        float partial = 0.0f;
        const long long row_base_bytes = (long long)j * kv_stride_bytes;
        const float k_sc = k_scales[(long long)j * num_kv_heads + kv_head];
        #pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            int dd = lane_id + chunk * wave_size;
            if (dd < head_dim) {
                unsigned char packed = k_bytes[row_base_bytes + (dd >> 1)];
                int code = (dd & 1) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                float k_dq = ((float)(code - 7) / 7.0f) * k_sc;
                partial += q_reg[chunk] * k_dq;
            }
        }
        const unsigned long long shfl_mask = 0xffffffffffffffffULL;
        #pragma unroll
        for (int off = wave_size >> 1; off > 0; off >>= 1) {
            partial += __shfl_xor_sync(shfl_mask, partial, off);
        }
        float score = partial * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) {
            score += alibi_slopes[h] * (float)(j - abs_i);
        }

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;
        const float v_sc = v_scales[(long long)j * num_kv_heads + kv_head];
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                unsigned char packed = v_bytes[row_base_bytes + (d >> 1)];
                int code = (d & 1) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                float v_dq = ((float)(code - 7) / 7.0f) * v_sc;
                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_dq;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    float attn_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        attn_reg[chunk] = 0.0f;
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            attn_reg[chunk] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = attn_reg[chunk];
            }
        }
    } else {
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            #pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                int d = lane_id + chunk * wave_size;
                if (d < head_dim) {
                    partial += attn_reg[chunk] * o_proj_w[(h * head_dim + d) * o_dim + oc];
                }
            }
            #pragma unroll
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[i * o_dim + oc], partial);
            }
        }
    }

    if (tid == 0) {
        if (out_max != nullptr) {
            out_max[i * num_heads + h] = m_final;
        }
        if (out_sum != nullptr) {
            out_sum[i * num_heads + h] = sum_final;
        }
    }
}

// f16-KV variant of `grim_qkv_attention` (Phase 1 KV shrink): bit-identical
// math, K/V rows read as fp16 through u16 views. q, out, and all
// epilogues (max/sum/softcap/alibi/fused-O) are untouched f32.
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_f16kv(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,   // absolute position of q[head, 0, *]
    float inv_sqrt_d,
    int window_lo,      // sliding-window lower bound: max(0, abs_i - window + 1).
                        // Pass 0 for full causal attention (no window).
    float softcap,      // logit softcapping cap (e.g. 50.0f for Gemma-2). Pass <=0.0f to disable.
                        // WI-F2 - fused O-projection epilogue.
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    // ALiBi per-head slopes [num_heads]. When has_alibi != 0 the score for
    // query abs_i / key j gains slopes[h] * (j - abs_i). Pass null/0 to skip.
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int triangle_sink,
    int triangle_window
) {
    // grid = (seq_len, num_heads, 1); block = (blockDim.x, 1, 1).
    // The host launches block_dim_x = 128 on RDNA2 (gfx1036, Wave32: 4 wavefronts) or 256 on.
    const int i = blockIdx.x;             // query position (0..seq_len)
    const int h = blockIdx.y;             // head index
    if (i >= seq_len || h >= num_heads) return;

    // GQA mapping: every (num_heads/num_kv_heads) query heads share one kv_head.
    // The host validates that num_heads % num_kv_heads == 0, so this is exact.
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;

    // Pointers to this head's q column / kv column.
    // Layouts (Phase-1 contract): q: [seq_len, num_heads, head_dim] -> q_offset = (i * num_heads + h).
    const int q_offset = (i * num_heads + h) * head_dim;

    // Cache offset: query position i within this call is at absolute position
    // (cache_offset + i). All past K/V positions are valid up to that.
    const int abs_i = cache_offset + i;

    // ────────────────────────────────────────────────────────────────────── Phase 1: online softmax.
    // Running max + running weighted sum, no full score vector materialized; kv_seq_len may exceed the.
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    // num_waves = actual launched block size / wave size.
    // Uses blockDim.x (not a compile-time constant) so it matches the real launch: 128 on gfx1036.
    const int num_waves = blockDim.x / wave_size;

    // Every head_dim axis loop must cover the SAME range as the q staging loop
    // (8 chunks). It used to be 4, which covered only 4*wave_size = 128 dims, so
    // for head_dim 256 the upper half of every output row was never written and
    // read back as whatever the allocation held - observed as exactly half the
    // output elements wrong. s_acc[8][260] and the head_dim>256 guard already
    // assumed 256.
    const int d = lane_id;
    const bool thread_active = d < head_dim;

    // Hardware-aware head-dim cap.
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    // Per-wavefront partials published to LDS for the wave-0 merge.
    // Sized to worst-case 8 wavefronts (RDNA iGPU Wave32 + block 256 host path) and head.
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    // Causal KV range for this query: [lo, hi) where: hi = min(abs_i + 1, kv_seq_len) (standard causal upper bound) lo = window_lo (0 for full attention; sliding lower
    // bound for SWA) `window_lo` is pre-computed on the host as max(0, abs_i - window + 1) so the kernel stays branch-free for the common full-causal case (window_lo == 0).
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;             // 0 for full causal; >= 0 for SWA
    const int range_len = hi - lo;        // may be 0 if lo >= hi (empty window)

    // Quarter-stride partitioning of [lo, hi) across the wavefronts.
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    // j_start / j_end are offsets into [0, range_len); add `lo` when accessing KV.
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // Fast-path GQA key/value stride pointers
    const float* __restrict__ k_head = &k_tensor[kv_head * head_dim];
    const float* __restrict__ v_head = &v_tensor[kv_head * head_dim];
    // f16-KV variant: same math, K/V read through u16 views (arenas hold
    // fp16 when GRIM_F16_KV is on; q stays f32).
    //
    // STRIDE CORRECTNESS (do not "simplify"): the head base MUST be computed
    // in u16 units from the tensor base. `&k_tensor[kv_head*head_dim]` advances
    // kv_head*head_dim FLOATS (= ×4 bytes); reinterpreting that address as u16
    // puts every kv_head>0 at 2x its true offset (head 0 accidentally exact,
    // all later heads out-of-bounds). Index from the u16 base instead.
    const unsigned short* __restrict__ k_head16 =
        ((const unsigned short*)k_tensor) + kv_head * head_dim;
    const unsigned short* __restrict__ v_head16 =
        ((const unsigned short*)v_tensor) + kv_head * head_dim;
    (void)k_head;
    (void)v_head;
    const int kv_stride = num_kv_heads * head_dim;

    // Stage this lane's strided slice of q into registers ONCE.
    // The previous form re-fetched the whole q head from global memory on every KV token.
    float q_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        int dd = lane_id + chunk * wave_size;
        q_reg[chunk] = (dd < head_dim) ? q[q_offset + dd] : 0.0f;
    }

    // Inner loop: online-softmax over assigned range [lo + j_start, lo + j_end)
    const bool triangle_on = (triangle_sink > 0 || triangle_window > 0);
    const int triangle_lo = (triangle_window > 0) ? (abs_i - triangle_window + 1) : 0;
    for (int j = lo + j_start; j < lo + j_end; ++j) {
        if (triangle_on && j >= triangle_sink && j < triangle_lo) continue;
        // Sequential dot product Q.K on lane 0 using DOUBLE precision accumulation
        // (matching CPU reference which uses ggml_float=double for ggml_vec_dot_f32),
        // then broadcast score to all lanes. Replaces __shfl_xor_sync butterfly
        // reduction which reassociates f32 adds across lanes.
        // __shfl_sync only carries 32 bits, so we split the double into high/low
        // halves, shuffle each, and reconstruct on all lanes.
        double score_d = 0.0;
        if (lane_id == 0) {
            for (int dd = 0; dd < head_dim; ++dd) {
                // Compute product in f32 first (matching ggml_vec_dot_f32 scalar path),
                // then convert to double for accumulation.
                score_d += (double)(q[q_offset + dd] * fp16_bits_to_float_device(k_head16[j * kv_stride + dd]));
            }
        }
        const unsigned long long shfl_mask = 0xffffffffffffffffULL;
        unsigned int score_hi = 0, score_lo = 0;
        if (lane_id == 0) {
            unsigned int* score_bits = (unsigned int*)&score_d;
            score_hi = score_bits[1];
            score_lo = score_bits[0];
        }
        score_hi = __shfl_sync(shfl_mask, score_hi, 0);
        score_lo = __shfl_sync(shfl_mask, score_lo, 0);
        unsigned int score_bits_arr[2] = { score_lo, score_hi };
        float score = (float)(*(double*)score_bits_arr);
        score *= inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) {
            score += alibi_slopes[h] * (float)(j - abs_i);
        }

        // Online-softmax update
        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                if (score > old_max) {
                    out_acc[chunk] *= scale_old;
                }
                out_acc[chunk] += scale_new * fp16_bits_to_float_device(v_head16[j * (num_kv_heads * head_dim) + d]);
            }
        }
    }

    // Publish per-wavefront partials to LDS. max/sum are wavefront-uniform (all lanes see same j_start/j_end loop range).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    // Wave 0 merges the partials from every wave into one (max, sum, acc[d]).
    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    // Reconstruct this lane's slice of the normalized attention vector.
    float attn_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        attn_reg[chunk] = 0.0f;
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            attn_reg[chunk] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = attn_reg[chunk];
            }
        }
    } else {
        // WI-F2 fused O-projection epilogue. Each wave-0 lane owns its strided slice of the head_dim axis; per output column oc
        // the lane partial is butterfly-reduced across the wavefront and lane 0 atomically accumulates into the (host-zeroed) fused output row.
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            #pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                int d = lane_id + chunk * wave_size;
                if (d < head_dim) {
                    partial += attn_reg[chunk] * o_proj_w[(h * head_dim + d) * o_dim + oc];
                }
            }
            #pragma unroll
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[i * o_dim + oc], partial);
            }
        }
    }

    if (tid == 0) {
        if (out_max != nullptr) {
            out_max[i * num_heads + h] = m_final;
        }
        if (out_sum != nullptr) {
            out_sum[i * num_heads + h] = sum_final;
        }
    }
}

struct BlockTableEntry {
    unsigned int block_id;
    unsigned int page_size;
};

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_paged(
    const float* __restrict__ q,
    const BlockTableEntry* __restrict__ block_tables,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_blocks,
    int page_size,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo       // sliding-window lower bound: max(0, abs_i - window + 1).
                        // Pass 0 for full causal attention (no window).
) {
    const int batch_idx = blockIdx.x; // grid is (batch, num_heads, 1)
    const int h = blockIdx.y;         // head index
    
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    
    // Q is laid out as [batch, num_heads, head_dim]
    const int q_offset = (batch_idx * num_heads + h) * head_dim;
    const int abs_i = cache_offset; // absolute query position for this step

    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    // num_waves = actual launched block size / wave size.
    // Uses blockDim.x (not a compile-time constant) so it matches the real launch: 128 on gfx1036.
    const int num_waves = blockDim.x / wave_size;

    const int d = lane_id;
    const bool thread_active = d < head_dim;

    // Hardware-aware head-dim cap.
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    // WI 1.4.2: per-wavefront partials published to LDS for the wave-0 merge.
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    // Per-wavefront KV slice over [window_lo, abs_i+1), partitioned by wavefront.
    // window_lo == 0 is full causal; >=0 is the sliding-window lower bound.
    const int lo = window_lo;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int range_len = hi - lo;  // may be 0 if lo >= hi (empty window)
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // Get the block table for this batch
    const BlockTableEntry* my_table = block_tables + batch_idx * max_blocks;

    // Walk this wavefront's K/V slice [lo + j_start, lo + j_end).
    for (int j = lo + j_start; j < lo + j_end; ++j) {
        // KV index space is [0, kv_seq_len); causal upper bound is abs_i.
        // (lo already lowers the bound in the partition; this guards the edge on the last.
        if (j > abs_i || j >= kv_seq_len) break;

        // Decompose j into (block b, token t within page)
        const int b = j / page_size;
        const int t = j % page_size;
        const BlockTableEntry entry = my_table[b];
        const int physical_token_idx = entry.block_id * page_size + t;
        // K/V page layout: [num_pages, page_size, num_kv_heads, head_dim]
        const int kv_offset = (physical_token_idx * num_kv_heads + kv_head) * head_dim;
        
        float score = 0.0f;
        #pragma unroll
        for (int dim = 0; dim < 256; ++dim) {
            if (dim < head_dim) {
                score += q[q_offset + dim] * k_pages[kv_offset + dim];
            }
        }
        score *= inv_sqrt_d;
        
        float w = expf(score - running_max);
        if (score > running_max) {
            const float scale = expf(running_max - score);
            running_sum = running_sum * scale;
            for (int chunk = 0; chunk < 4; ++chunk) {
                out_acc[chunk] = out_acc[chunk] * scale;
            }
            running_max = score;
            w = 1.0f;
        }
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out_acc[chunk] += w * v_pages[kv_offset + d];
            }
        }
        running_sum += w;
    }

    // Publish per-wavefront partials to LDS.
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 4; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    // Wave 0 merges the partials from every wave into one (max, sum, acc[d]).
    if (wave_id != 0) return;

    for (int chunk = 0; chunk < 4; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float m_final = s_max[0];
            float sum_final = s_sum[0];
            float acc_final = s_acc[0][d];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w >= num_waves) break;
                const float mw = s_max[w];
                const float uw = s_sum[w];
                const float aw = s_acc[w][d];
                const float m_new = fmaxf(m_final, mw);
                const float scale_a = expf(m_final - m_new);
                const float scale_b = expf(mw - m_new);
                sum_final = sum_final * scale_a + uw * scale_b;
                acc_final = acc_final * scale_a + aw * scale_b;
                m_final = m_new;
            }
            const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
            out[q_offset + d] = acc_final * inv_sum;
        }
    }
}

__device__ bool is_ancestor(int j, int i, const unsigned int* tree_parents) {
    if (j == i) return true;
    int curr = i;
    while (curr > 0) {
        curr = (int)tree_parents[curr];
        if (curr == j) return true;
    }
    return false;
}

extern "C" __global__ __launch_bounds__(256)
void grim_tree_attention(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    const unsigned int* __restrict__ tree_parents,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int gamma,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d
) {
    const int i = blockIdx.x;             // tree position (0..gamma)
    const int h = blockIdx.y;             // head index
    const int batch_idx = blockIdx.z;     // batch index
    
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    
    // q and out are [batch, 1+gamma, num_heads, head_dim]
    const int q_offset = ((batch_idx * (1 + gamma) + i) * num_heads + h) * head_dim;
    
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    // num_waves = actual launched block size / wave size.
    // Uses blockDim.x (not a compile-time constant) so it matches the real launch: 128 on gfx1036.
    const int num_waves = blockDim.x / wave_size;

    const int d = lane_id;
    const bool thread_active = d < head_dim;

    // Hardware-aware head-dim cap.
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    // WI 1.4.2: per-wavefront partials published to LDS for the wave-0 merge.
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    // Per-wavefront KV slice [j_start, j_end) over the flattened page/token
    // index space [0, kv_seq_len). Same stride partition as the non-paged kernel.
    const int range_len = kv_seq_len;
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    for (int j = j_start; j < j_end; ++j) {
        bool attend = false;
        if (j < cache_offset) {
            attend = true;
        } else {
            int tree_node_idx = j - cache_offset;
            if (tree_node_idx <= i && is_ancestor(tree_node_idx, i, tree_parents)) {
                attend = true;
            }
        }
        if (!attend) continue;
        
        const int kv_offset = ((batch_idx * kv_seq_len + j) * num_kv_heads + kv_head) * head_dim;
        
        float score = 0.0f;
        #pragma unroll
        for (int dim = 0; dim < 256; ++dim) {
            if (dim < head_dim) {
                score += q[q_offset + dim] * k_tensor[kv_offset + dim];
            }
        }
        score *= inv_sqrt_d;
        
        float w = expf(score - running_max);
        if (score > running_max) {
            const float scale = expf(running_max - score);
            running_sum = running_sum * scale;
            for (int chunk = 0; chunk < 4; ++chunk) {
                out_acc[chunk] = out_acc[chunk] * scale;
            }
            running_max = score;
            w = 1.0f;
        }
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out_acc[chunk] += w * v_tensor[kv_offset + d];
            }
        }
        running_sum += w;
    }

    // Publish per-wavefront partials to LDS.
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 4; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    // Wave 0 merges the partials from every wave into one (max, sum, acc[d]).
    if (wave_id != 0) return;

    for (int chunk = 0; chunk < 4; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float m_final = s_max[0];
            float sum_final = s_sum[0];
            float acc_final = s_acc[0][d];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w >= num_waves) break;
                const float mw = s_max[w];
                const float uw = s_sum[w];
                const float aw = s_acc[w][d];
                const float m_new = fmaxf(m_final, mw);
                const float scale_a = expf(m_final - m_new);
                const float scale_b = expf(mw - m_new);
                sum_final = sum_final * scale_a + uw * scale_b;
                acc_final = acc_final * scale_a + aw * scale_b;
                m_final = m_new;
            }
            const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
            out[q_offset + d] = acc_final * inv_sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(64)
void grim_qkv_attention_wmma(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o
) {
    // One block = one wave = one 16-query tile of a single head.
    // The 16-query x 16-key score tile is staged in shared memory and filled with explicit.
    (void)o_proj_w; (void)o_dim; (void)fuse_o; (void)out_max; (void)out_sum;

    const int h = blockIdx.y;
    if (h >= num_heads) return;
    const int i0 = blockIdx.x * 16;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int kv_stride = num_kv_heads * head_dim;
    const int q_stride = num_heads * head_dim;
    const float* q_tile = q + ((long)i0 * num_heads + h) * head_dim;
    const float* k_tile = k_tensor + kv_head * head_dim;
    const float* v_tile = v_tensor + kv_head * head_dim;

    const int tid = threadIdx.x;
    const int wave_size = warpSize;

    __shared__ float s_scores[16][16];
    __shared__ float s_m[16];
    __shared__ float s_sum[16];
    __shared__ float s_acc[16][256];

    for (int idx = tid; idx < 16 * 256; idx += wave_size) {
        s_acc[idx / 256][idx % 256] = 0.0f;
    }
    for (int r = tid; r < 16; r += wave_size) {
        s_m[r] = -INFINITY;
        s_sum[r] = 0.0f;
    }

    const int last_row = i0 + 15 < seq_len ? i0 + 15 : seq_len - 1;
    const int abs_last = cache_offset + last_row;
    const int range_lo = window_lo > 0 ? window_lo : 0;
    int range_hi = abs_last + 1 < kv_seq_len ? abs_last + 1 : kv_seq_len;
    if (range_hi < range_lo) range_hi = range_lo;

    for (int j0 = range_lo; j0 < range_hi; j0 += 16) {
        int k_count = 16;
        if (j0 + 16 > range_hi) k_count = range_hi - j0;

        // Fill the score tile: s_scores[k][r] = Q[i0+r] . K[j0+k], masked
        // entries set to -INFINITY so softmax drops them.
        for (int idx = tid; idx < 256; idx += wave_size) {
            int k = idx / 16;
            int r = idx % 16;
            if (k >= k_count || i0 + r >= seq_len || j0 + k > cache_offset + i0 + r) {
                s_scores[k][r] = -INFINITY;
            } else {
                const float* q_row = q_tile + (long)r * q_stride;
                const float* k_row = k_tile + (long)(j0 + k) * kv_stride;
                float acc = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    acc += q_row[d] * k_row[d];
                }
                s_scores[k][r] = acc;
            }
        }
        __syncthreads();

        // Per-row online softmax over this key chunk. Key j attends to query
        // row i0+r only when j <= cache_offset + i0 + r (causal).
        for (int r = 0; r < 16 && i0 + r < seq_len; ++r) {
            const int abs_i = cache_offset + i0 + r;
            float m_new = s_m[r];
            for (int k = 0; k < k_count; ++k) {
                if (j0 + k <= abs_i) {
                    m_new = fmaxf(m_new, s_scores[k][r] * inv_sqrt_d);
                }
            }
            if (m_new == -INFINITY) continue;  // this chunk is fully masked

            const float scale = expf(s_m[r] - m_new);
            s_sum[r] *= scale;
            for (int d = tid; d < head_dim; d += wave_size) {
                s_acc[r][d] *= scale;
            }
            s_m[r] = m_new;

            for (int k = 0; k < k_count; ++k) {
                const int j = j0 + k;
                if (j > abs_i) continue;
                const float w = expf(s_scores[k][r] * inv_sqrt_d - m_new);
                s_sum[r] += w;
                const float* v_row = v_tile + (long)j * kv_stride;
                for (int d = tid; d < head_dim; d += wave_size) {
                    s_acc[r][d] += w * v_row[d];
                }
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < 16 && i0 + r < seq_len; ++r) {
        const float inv = s_sum[r] > 0.0f ? 1.0f / s_sum[r] : 0.0f;
        float* out_row = out + ((long)(i0 + r) * num_heads + h) * head_dim;
        for (int d = tid; d < head_dim; d += wave_size) {
            out_row[d] = s_acc[r][d] * inv;
        }
    }
}

__device__ inline float fp8_e4m3_scale_dev(unsigned char b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0x0F;
    int mant = b & 0x07;
    float v;
    if (exp == 0xF) {
        v = (mant == 7) ? 0.0f / 0.0f : 448.0f;
    } else if (exp != 0) {
        v = (1.0f + (float)mant / 8.0f) * ldexpf(1.0f, exp - 7);
    } else {
        v = (float)mant / 512.0f;
    }
    return sign ? -v : v;
}

__device__ inline float dequant_kv_element(
    const unsigned char* data,
    int idx,
    int quant_format,
    float scale,
    float bias
) {
    if (quant_format == 0) { // INT8 (signed i8)
        signed char val = (signed char)data[idx];
        return ((float)val) * scale + bias;
    } else if (quant_format == 1) { // INT4 / W4A16 (packed signed nibbles)
        int byte_idx = idx >> 1;
        unsigned char b = data[byte_idx];
        int nibble = (idx & 1) ? ((int)(b >> 4)) : ((int)(b & 0x0F));
        if (nibble >= 8) nibble -= 16;
        return ((float)nibble) * scale + bias;
    } else if (quant_format == 2) { // FP8_E4M3
        unsigned char b = data[idx];
        int sign = (b >> 7) & 1;
        int exp = (b >> 3) & 0x0F;
        int mant = b & 0x07;
        float val = 0.0f;
        if (exp == 0) {
            val = (float)mant / 8.0f * (1.0f / 64.0f);
        } else if (exp == 15 && mant == 7) {
            val = 0.0f;
        } else {
            val = (1.0f + (float)mant / 8.0f) * ldexpf(1.0f, exp - 7);
        }
        return (sign ? -val : val) * scale;
    } else if (quant_format == 3) { // FP8_E5M2
        unsigned char b = data[idx];
        int sign = (b >> 7) & 1;
        int exp = (b >> 2) & 0x1F;
        int mant = b & 0x03;
        float val = 0.0f;
        if (exp == 0) {
            val = (float)mant / 4.0f * (1.0f / 16384.0f);
        } else if (exp == 31) {
            val = 0.0f;
        } else {
            val = (1.0f + (float)mant / 4.0f) * ldexpf(1.0f, exp - 15);
        }
        return (sign ? -val : val) * scale;
    } else if (quant_format == 4) { // FP4_E2M1 (packed 4-bit)
        int byte_idx = idx >> 1;
        unsigned char b = data[byte_idx];
        int nibble = (idx & 1) ? (b >> 4) : (b & 0x0F);
        int sign = (nibble >> 3) & 1;
        int exp = (nibble >> 1) & 0x03;
        int mant = nibble & 1;
        // OCP E2M1 subnormal step is 0.5 (codes 0x1/0x9 -> +/-0.5), matching
        // mxfp4_to_float_hip and the CUDA NVFP4 LUT.
        float val = (exp == 0) ? ((float)mant * 0.5f) : ((1.0f + (float)mant * 0.5f) * ldexpf(1.0f, exp - 1));
        return (sign ? -val : val) * scale;
    } else if (quant_format == 5) { // MXFP4 (OCP E2M1 + E8M0 scale per 32)
        // 17 bytes per 32 values: 1 E8M0 scale byte then 16 code bytes.
        // This arm previously ignored the block scale and used the caller's
        // per-tensor `scale`, which is not MXFP4 at all.
        const int MXFP4_GROUP = 32;
        const int MXFP4_BYTES = 17;
        int grp = idx / MXFP4_GROUP;
        int in_grp = idx % MXFP4_GROUP;
        const unsigned char* g = data + grp * MXFP4_BYTES;
        float blk_scale = exp2f((float)(int)g[0] - 127.0f);
        unsigned char cb = g[1 + (in_grp >> 1)];
        int nibble = (in_grp & 1) ? (cb >> 4) : (cb & 0x0F);
        int sign = (nibble >> 3) & 1;
        int exp = (nibble >> 1) & 0x03;
        int mant = nibble & 1;
        float val = (exp == 0) ? ((float)mant * 0.5f) : ((1.0f + (float)mant * 0.5f) * ldexpf(1.0f, exp - 1));
        return (sign ? -val : val) * blk_scale * scale;
    } else if (quant_format == 6) { // MXFP8 (OCP E4M3 + E8M0 scale per 32)
        // 33 bytes per 32 values: 1 E8M0 scale byte then 32 E4M3 code bytes.
        const int MXFP8_GROUP = 32;
        const int MXFP8_BYTES = 33;
        int grp = idx / MXFP8_GROUP;
        int in_grp = idx % MXFP8_GROUP;
        const unsigned char* g = data + grp * MXFP8_BYTES;
        float blk_scale = exp2f((float)(int)g[0] - 127.0f);
        unsigned char b = g[1 + in_grp];
        int sign = (b >> 7) & 1;
        // E4M3 has FOUR exponent bits. This was masked with 0x07, truncating
        // every value >= 2^8 to the wrong binade.
        int exp = (b >> 3) & 0x0F;
        int mant = b & 0x07;
        float val = (exp == 0) ? ((float)mant / 512.0f) : ((1.0f + (float)mant / 8.0f) * ldexpf(1.0f, exp - 7));
        return (sign ? -val : val) * blk_scale * scale;
    } else if (quant_format == 7) { // NVFP4 (E2M1 + inline E4M3 scale per 16)
        // 9 bytes per 16 values: [E4M3 scale byte][8 code bytes]. Zero codes
        // decode to a real zero.
        int sub = idx >> 4;
        int in_sub = idx & 15;
        const unsigned char* blk = data + sub * 9;
        float blk_scale = fp8_e4m3_scale_dev(blk[0]);
        unsigned char code_byte = blk[1 + (in_sub >> 1)];
        int nibble = (in_sub & 1) ? (code_byte >> 4) : (code_byte & 0x0F);
        int sign = (nibble >> 3) & 1;
        int exp = (nibble >> 1) & 0x03;
        int mant = nibble & 1;
        float val = (exp == 0) ? ((float)mant * 0.5f) : ((1.0f + (float)mant * 0.5f) * ldexpf(1.0f, exp - 1));
        return (sign ? -val : val) * blk_scale;
    } else if (quant_format == 8) { // NUTCRACKER (E2M1 + inline per-16 block scale)
        // 9 bytes per 16 values: [scale byte][8 code bytes]. The scale byte is
        // [exp:6 | sel:2] — the low bits are stolen as the special-value
        // selector, so the caller's per-tensor `scale` is deliberately unused.
        int sub = idx >> 4;
        int in_sub = idx & 15;
        const unsigned char* blk = data + sub * 9;
        int sel = blk[0] & 0x3;
        float blk_scale = ldexpf(1.0f, (int)(blk[0] >> 2) - 31);
        unsigned char code_byte = blk[1 + (in_sub >> 1)];
        int nibble = (in_sub & 1) ? (code_byte >> 4) : (code_byte & 0x0F);
        if ((nibble & 0x7) == 0) {
            // Repurposed zero encoding: emit this block's special value. The
            // sign comes from the selector, not from the nibble's sign bit.
            float mag = (sel & 0x1) ? 2.5f : 5.0f;
            return ((sel & 0x2) ? -mag : mag) * blk_scale;
        }
        int sign = (nibble >> 3) & 1;
        int exp = (nibble >> 1) & 0x03;
        int mant = nibble & 1;
        float val = (exp == 0) ? ((float)mant * 0.5f) : ((1.0f + (float)mant * 0.5f) * ldexpf(1.0f, exp - 1));
        return (sign ? -val : val) * blk_scale;
    } else if (quant_format == 9) { // WhiteCrow (unsigned 4-bit group-128 OSTQuant)
        // 67 bytes per 128 values: 64 code bytes + 2 bf16 scale bytes + 1 zero byte
        int grp = idx / 128;
        int in_grp = idx % 128;
        const unsigned char* g = data + grp * 67;
        unsigned short sc_bits = (unsigned short)g[64] | ((unsigned short)g[65] << 8);
        unsigned int sc_u32 = ((unsigned int)sc_bits) << 16;
        float grp_scale;
        __builtin_memcpy(&grp_scale, &sc_u32, 4);
        int grp_zero = (int)g[66];

        int byte_idx = in_grp >> 1;
        unsigned char b = g[byte_idx];
        int nibble = (in_grp & 1) ? ((int)(b >> 4)) : ((int)(b & 0x0F));
        return grp_scale * ((float)(nibble - grp_zero));
    }
    return 0.0f;
}

// ── WhiteCrow sudot8 Q·K helpers ───────────────────────────────────────────
//
// The Q·K dot against a WhiteCrow KV arena is ALU-bound in the per-value
// dequant (measured 6.4-6.7x over an f32 baseline at every context length,
// constant ratio -> per-value penalty, ~80000x above the DRAM floor). These
// helpers replace the serial nibble-extract + per-value scale with the
// hardware 8-lane u4 dot (`__builtin_amdgcn_sudot8`, the same mixed-sign
// form proven in `grim_dot8_w4a4_gemv`):
//
//   sum_d q_d*k_d = qs*ks * ( iacc - z_k * sum_qa )
//
// Q is quantized to the arena's own u4 group-128 grid but SYMMETRICALLY
// (codes -8..7, amax/7 scale), so the signed-flag operand is Q and the
// unsigned operand is the row's WhiteCrow codes; the row's u8 zero folds
// into the algebraic correction. Groups align because head_dim % 128 == 0
// and both sides span the same 128 values.
//
// Lane partition (wave form): word w (8 values) = lane; group g = lane>>4.
// Valid while total_words = (head_dim/128)*16 <= wave_size, which always
// holds: head_dim <= 256 -> 32 words, wave_size >= 32. The 16-lane xor
// reductions (offsets 1..8) stay inside one group's lanes.

struct GrimWcQLane {
    unsigned int word;  // 8 signed nibble codes, low nibble = lowest dim
    float qs;           // group scale (amax/7)
    int codes_sum;      // sum of this lane's 8 codes
    int valid;          // lane owns a word
};

__device__ inline GrimWcQLane grim_whitecrow_quant_q_lane(
    const float* __restrict__ q,
    int q_offset,
    int head_dim,
    int lane)
{
    GrimWcQLane s;
    s.word = 0u; s.qs = 0.0f; s.codes_sum = 0; s.valid = 0;
    const int words_total = (head_dim >> 7) << 4;
    if (lane >= words_total) return s;
    s.valid = 1;
    const int g = lane >> 4;
    const int base = q_offset + g * 128 + (lane & 15) * 8;
    float qv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = q[base + j];
        amax = fmaxf(amax, fabsf(qv[j]));
    }
    // Group amax across the 16 lanes owning group g.
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    float qs = amax / 7.0f;
    unsigned int w = 0u;
    int csum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = (qs > 0.0f) ? (int)rintf(qv[j] / qs) : 0;
        c = c < -8 ? -8 : (c > 7 ? 7 : c);
        w |= ((unsigned int)(c & 0xF)) << (4 * j);
        csum += c;
    }
    s.word = w; s.qs = qs; s.codes_sum = csum;
    return s;
}

// Wave-uniform Q·K dot for one WhiteCrow K head row. `k_head` is the byte
// address of this kv_head's first 67-byte block; `row_base` the row's byte
// offset from it. Every lane must hold the GrimWcQLane returned by
// grim_whitecrow_quant_q_lane with the SAME lane index. Byte-composed word
// loads: 67-byte blocks are only 1-byte aligned at group granularity.
__device__ inline float grim_whitecrow_qk_dot(
    const unsigned char* __restrict__ k_head,
    long long row_base,
    const GrimWcQLane& s,
    int lane,
    int wave_size)
{
    float f = 0.0f;
    if (s.valid) {
        const int g = lane >> 4;
        const unsigned char* blk = k_head + row_base + (long long)g * 67;
        const unsigned char* p = blk + (lane & 15) * 4;
        unsigned int kw = (unsigned int)p[0] | ((unsigned int)p[1] << 8)
                        | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
        int iacc = __builtin_amdgcn_sudot8(true, s.word, false, kw, 0, false);
        int csum = s.codes_sum;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            iacc += __shfl_xor(iacc, off);
            csum += __shfl_xor(csum, off);
        }
        float ks = __uint_as_float((((unsigned int)blk[64] | ((unsigned int)blk[65] << 8)) << 16));
        int zi = (int)blk[66];
        f = s.qs * ks * (float)(iacc - zi * csum);
    }
    // Sum per-group partials across the wave (offsets >= 16 cross groups).
    for (int off = 16; off < wave_size; off <<= 1) f += __shfl_xor(f, off);
    return f;
}

// Scalar (per-thread) form for the paged kernel, whose score loop is uniform
// across lanes: quantize this head's Q and dot one WhiteCrow row. The paged
// format-9 layout groups over FLAT 128-value spans of the page buffer, so the
// group base byte is ((elem_offset >> 7) + g) * 67 (elem_offset is a multiple
// of 128: page_stride and head_dim both are).
__device__ inline float grim_whitecrow_qk_dot_scalar(
    const float* __restrict__ q,
    int q_offset,
    const unsigned char* __restrict__ data,
    int elem_offset,
    int head_dim)
{
    const int gph = head_dim >> 7;
    float total = 0.0f;
    for (int g = 0; g < gph; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 128; ++j) {
            amax = fmaxf(amax, fabsf(q[q_offset + g * 128 + j]));
        }
        float qs = amax / 7.0f;
        int csum = 0;
        unsigned int qw[16];
        for (int w = 0; w < 16; ++w) {
            unsigned int word = 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = (qs > 0.0f) ? (int)rintf(q[q_offset + g * 128 + w * 8 + j] / qs) : 0;
                c = c < -8 ? -8 : (c > 7 ? 7 : c);
                word |= ((unsigned int)(c & 0xF)) << (4 * j);
                csum += c;
            }
            qw[w] = word;
        }
        const unsigned char* blk = data + (long long)((elem_offset >> 7) + g) * 67;
        float ks = __uint_as_float((((unsigned int)blk[64] | ((unsigned int)blk[65] << 8)) << 16));
        int zi = (int)blk[66];
        int iacc = 0;
        for (int w = 0; w < 16; ++w) {
            const unsigned char* p = blk + w * 4;
            unsigned int kw = (unsigned int)p[0] | ((unsigned int)p[1] << 8)
                            | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
            iacc = __builtin_amdgcn_sudot8(true, qw[w], false, kw, iacc, false);
        }
        total += qs * ks * (float)(iacc - zi * csum);
    }
    return total;
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_paged_quant(
    const float* __restrict__ q,
    const BlockTableEntry* __restrict__ block_tables,
    const unsigned char* __restrict__ k_pages,
    const unsigned char* __restrict__ v_pages,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_blocks,
    int page_size,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    int quant_format,
    float k_scale,
    float k_bias,
    float v_scale,
    float v_bias
) {
    const int batch_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (batch_idx >= 1 && blockIdx.z > 0) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (batch_idx * num_heads + h) * head_dim;
    const int abs_i = cache_offset;

    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int range_lo = window_lo > 0 ? window_lo : 0;
    const int range_hi = abs_i + 1 < kv_seq_len ? abs_i + 1 : kv_seq_len;
    const int range_len = range_hi > range_lo ? range_hi - range_lo : 0;

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    const int j_start = range_lo + wave_id * base + (wave_id < rem ? wave_id : rem);
    const int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const int page_stride = page_size * num_kv_heads * head_dim;

    for (int j = j_start; j < j_end; ++j) {
        const int page_idx = j / page_size;
        const int page_offset = j % page_size;
        if (page_idx >= max_blocks) continue;

        const BlockTableEntry entry = block_tables[batch_idx * max_blocks + page_idx];
        const int physical_block = entry.block_id;

        const int elem_offset = physical_block * page_stride + (page_offset * num_kv_heads + kv_head) * head_dim;

        float score = 0.0f;
        // The paged format-9 arena groups over FLAT 128-value spans of the
        // page buffer, which only aligns with per-head Q groups when
        // head_dim % 128 == 0 (otherwise one K group mixes several heads'
        // dims). The sudot8 dot requires that alignment; anything else keeps
        // the per-element dequant with unquantized Q.
        if (quant_format == 9 && (head_dim & 127) == 0) {
            score = grim_whitecrow_qk_dot_scalar(q, q_offset, k_pages, elem_offset, head_dim);
        } else {
            #pragma unroll
            for (int dim = 0; dim < 256; ++dim) {
                if (dim < head_dim) {
                    float k_val = dequant_kv_element(k_pages, elem_offset + dim, quant_format, k_scale, k_bias);
                    score += q[q_offset + dim] * k_val;
                }
            }
        }
        score *= inv_sqrt_d;

        float w = expf(score - running_max);
        if (score > running_max) {
            const float scale = expf(running_max - score);
            running_sum = running_sum * scale;
            for (int chunk = 0; chunk < 4; ++chunk) {
                out_acc[chunk] = out_acc[chunk] * scale;
            }
            running_max = score;
            w = 1.0f;
        }

        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                float v_val = dequant_kv_element(v_pages, elem_offset + d, quant_format, v_scale, v_bias);
                out_acc[chunk] += w * v_val;
            }
        }
        running_sum += w;
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 4; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        }
    }
    __syncthreads();

    if (wave_id == 0) {
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d >= head_dim) continue;

            float m_final = s_max[0];
            float sum_final = s_sum[0];
            float acc_final = s_acc[0][d];

            for (int w = 1; w < num_waves; ++w) {
                float mw = s_max[w];
                float uw = s_sum[w];
                float aw = s_acc[w][d];
                if (uw == 0.0f) continue;
                if (sum_final == 0.0f) {
                    m_final = mw; sum_final = uw; acc_final = aw;
                    continue;
                }
                float m_new = m_final > mw ? m_final : mw;
                float scale_a = expf(m_final - m_new);
                float scale_b = expf(mw - m_new);
                sum_final = sum_final * scale_a + uw * scale_b;
                acc_final = acc_final * scale_a + aw * scale_b;
                m_final = m_new;
            }
            float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
            out[q_offset + d] = acc_final * inv_sum;
        }
    }
}


// ── Token-parallel (flash-decoding) split of the paged quant kernel ────────
//
// The single-workgroup serial loop is the family's dominant bottleneck
// (measured: even f32 runs ~2.8 us/token vs ~0.1 for a parallel kernel;
// post-sudot8 WhiteCrow sits at 3.4-3.9 us/token). This split moves the
// token range onto the GRID: block (i, h, c) computes an online-softmax
// PARTIAL over token chunk c, and `grim_qkv_attention_paged_merge` combines
// the partials with the standard LSE rescale. The inner-loop bodies (sudot8
// Q·K for format 9, per-element dequant otherwise) are unchanged, so the
// split inherits the sudot8 win and adds cross-CU parallelism on top.
//
// Partials layout (f32 device scratch, sized by the launcher):
//   pm: [n_chunks, batch, num_heads]   running max per chunk
//   pl: [n_chunks, batch, num_heads]   running sum per chunk
//   po: [n_chunks, batch, num_heads, head_dim]  UNNORMALIZED accumulator
// An empty chunk (window doesn't reach it) publishes l = 0, which the merge
// skips — no separate zero-init pass needed as long as the launcher sizes
// n_chunks from the SAME host-visible range the kernel clamps to.
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_paged_quant_split(
    const float* __restrict__ q,
    const BlockTableEntry* __restrict__ block_tables,
    const unsigned char* __restrict__ k_pages,
    const unsigned char* __restrict__ v_pages,
    float* __restrict__ partial_m,   // [n_chunks, batch, num_heads]
    float* __restrict__ partial_l,   // [n_chunks, batch, num_heads]
    float* __restrict__ partial_o,   // [n_chunks, batch, num_heads, head_dim]
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_blocks,
    int page_size,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    int quant_format,
    float k_scale,
    float k_bias,
    float v_scale,
    float v_bias,
    int chunk_len,   // tokens per chunk (> 0)
    int n_chunks
) {
    const int batch_idx = blockIdx.x;
    const int h = blockIdx.y;
    const int chunk = blockIdx.z;
    if (chunk >= n_chunks) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (batch_idx * num_heads + h) * head_dim;
    const int abs_i = cache_offset;

    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    // Same causal window as the serial kernel, sliced to this chunk.
    const int range_lo = window_lo > 0 ? window_lo : 0;
    const int range_hi = abs_i + 1 < kv_seq_len ? abs_i + 1 : kv_seq_len;
    int j_start = range_lo + chunk * chunk_len;
    int j_end = j_start + chunk_len;
    if (j_start < range_lo) j_start = range_lo;
    if (j_end > range_hi) j_end = range_hi;

    const int base = (j_end - j_start) / num_waves;
    const int rem  = (j_end - j_start) % num_waves;
    int w_start = j_start + wave_id * base + (wave_id < rem ? wave_id : rem);
    int w_end   = w_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const int page_stride = page_size * num_kv_heads * head_dim;

    for (int j = w_start; j < w_end; ++j) {
        const int page_idx = j / page_size;
        const int page_offset = j % page_size;
        if (page_idx >= max_blocks) continue;

        const BlockTableEntry entry = block_tables[batch_idx * max_blocks + page_idx];
        const int physical_block = entry.block_id;
        const int elem_offset = physical_block * page_stride + (page_offset * num_kv_heads + kv_head) * head_dim;

        float score = 0.0f;
        if (quant_format == 9 && (head_dim & 127) == 0) {
            score = grim_whitecrow_qk_dot_scalar(q, q_offset, k_pages, elem_offset, head_dim);
        } else {
            #pragma unroll
            for (int dim = 0; dim < 256; ++dim) {
                if (dim < head_dim) {
                    float k_val = dequant_kv_element(k_pages, elem_offset + dim, quant_format, k_scale, k_bias);
                    score += q[q_offset + dim] * k_val;
                }
            }
        }
        score *= inv_sqrt_d;

        float w = expf(score - running_max);
        if (score > running_max) {
            const float scale = expf(running_max - score);
            running_sum = running_sum * scale;
            for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
                out_acc[chunk_i] = out_acc[chunk_i] * scale;
            }
            running_max = score;
            w = 1.0f;
        }

        for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
            int d = lane_id + chunk_i * wave_size;
            if (d < head_dim) {
                float v_val = dequant_kv_element(v_pages, elem_offset + d, quant_format, v_scale, v_bias);
                out_acc[chunk_i] += w * v_val;
            }
        }
        running_sum += w;
    }

    // Cross-wave merge within this block (same protocol as the serial kernel).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
        int d = lane_id + chunk_i * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk_i];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id == 0) {
        float m_final = s_max[0];
        float sum_final = s_sum[0];
        float acc_final[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
            int d = lane_id + chunk_i * wave_size;
            if (d < head_dim) acc_final[chunk_i] = s_acc[0][d];
        }
        for (int w = 1; w < num_waves; ++w) {
            float mw = s_max[w];
            float uw = s_sum[w];
            if (uw == 0.0f) continue;
            if (sum_final == 0.0f) {
                m_final = mw; sum_final = uw;
                for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
                    int d = lane_id + chunk_i * wave_size;
                    if (d < head_dim) acc_final[chunk_i] = s_acc[w][d];
                }
                continue;
            }
            float m_new = m_final > mw ? m_final : mw;
            float scale_a = expf(m_final - m_new);
            float scale_b = expf(mw - m_new);
            sum_final = sum_final * scale_a + uw * scale_b;
            for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
                int d = lane_id + chunk_i * wave_size;
                if (d < head_dim) {
                    acc_final[chunk_i] = acc_final[chunk_i] * scale_a + s_acc[w][d] * scale_b;
                }
            }
            m_final = m_new;
        }
        // Publish the block partial UNNORMALIZED; the merge kernel does the
        // final LSE combine + normalization.
        float* pm = partial_m + ((long long)chunk * gridDim.x + batch_idx) * num_heads + h;
        float* pl = partial_l + ((long long)chunk * gridDim.x + batch_idx) * num_heads + h;
        float* po = partial_o
            + (((long long)chunk * gridDim.x + batch_idx) * num_heads + h) * head_dim;
        if (lane_id == 0) {
            *pm = m_final;
            *pl = sum_final;
        }
        for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
            int d = lane_id + chunk_i * wave_size;
            if (d < head_dim) {
                po[d] = (sum_final > 0.0f) ? acc_final[chunk_i] : 0.0f;
            }
        }
    }
}

// LSE merge of the split partials: grid (batch, num_heads), block (256).
// Each thread owns strided head_dim slices; the m/l scalars are re-read per
// thread (n_chunks is small, so this stays trivially cached).
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_paged_merge(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    float* __restrict__ out,
    int num_heads,
    int head_dim,
    int n_chunks,
    int batch
) {
    const int batch_idx = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int lane_id = tid % wave_size;

    const long long mh_base = (long long)batch_idx * num_heads + h;
    const long long po_base = mh_base * head_dim;
    const long long po_stride = (long long)batch * num_heads * head_dim;

    float m_final = -1e30f;
    for (int c = 0; c < n_chunks; ++c) {
        const long long ci = (long long)c * batch * num_heads;
        if (partial_l[ci + mh_base] > 0.0f && partial_m[ci + mh_base] > m_final) {
            m_final = partial_m[ci + mh_base];
        }
    }
    float sum_final = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < n_chunks; ++c) {
        const long long ci = (long long)c * batch * num_heads;
        float m = partial_m[ci + mh_base];
        float l = partial_l[ci + mh_base];
        if (l <= 0.0f) continue;
        const float scale = expf(m - m_final);
        sum_final += l * scale;
        const float* po_c = partial_o + (long long)c * po_stride + po_base;
        for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
            int d = lane_id + chunk_i * wave_size;
            if (d < head_dim) {
                acc[chunk_i] += po_c[d] * scale;
            }
        }
    }
    float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
    for (int chunk_i = 0; chunk_i < 4; ++chunk_i) {
        int d = lane_id + chunk_i * wave_size;
        if (d < head_dim) {
            out[po_base + d] = acc[chunk_i] * inv_sum;
        }
    }
}

// Phase 3 (KV eviction): map an ABSOLUTE token row to its arena row under a
// fixed-capacity ring with pinned attention sinks.
//
//   rows [0, sink_rows)            -> the first tokens, never evicted
//   rows [sink_rows, cap_rows)     -> the newest (cap_rows - sink_rows) tokens,
//                                     overwritten in place
//
// The live set is therefore ALWAYS the contiguous range [0, min(t, cap_rows)),
// which is why the attention kernels only need a capacity clamp and no gather.
// cap_rows <= 0 means "no cap" (today's grow-with-context behavior).
//
// The eager path passes absolute offsets and maps on the host; only the graph
// kernels need this on-device.
__device__ inline int grim_kv_ring_row(int t, int cap_rows, int sink_rows) {
    if (cap_rows <= 0 || t < cap_rows) return t;
    const int span = cap_rows - sink_rows;
    if (span <= 0) return t % cap_rows;  // sinks consumed the arena
    return sink_rows + (t - sink_rows) % span;
}

// Phase 2 (int8 KV arenas): append-quantize. One block per (slot, step, kv_head)
// head-vector quantizes `head_dim` f32 values to symmetric int8
// (q = clamp(round(x/scale), -127, 127), scale = maxabs/127, all-zero row
// stores scale 1.0 + zero codes) into the codes arena, plus one f32 scale
// into the scales sidecar. `head_dim` <= 256 (block 256, one thread/elem).
// Strides are in ELEMENTS of their own buffer.
extern "C" __global__ void grim_kv_append_i8(
    const float* __restrict__ k_rot,
    const int* __restrict__ past_dev,
    unsigned char* __restrict__ codes,
    float* __restrict__ scales,
    int kv_stride,
    int nkv_heads,
    int head_dim,
    int steps,
    int batch,
    int arena_slot_stride,
    int scale_slot_stride,
    int cap_rows,
    int sink_rows) {
    const int vec = blockIdx.x;  // one head-vector per block
    const int tid = threadIdx.x;
    const int vecs_per_slot = steps * nkv_heads;
    const int total_vecs = batch * vecs_per_slot;
    if (vec >= total_vecs) return;
    const int slot = vec / vecs_per_slot;
    const int rem = vec - slot * vecs_per_slot;
    const int step = rem / nkv_heads;
    const int kh = rem - step * nkv_heads;
    const int past = past_dev[slot];
    // Phase 3: codes and scales are indexed by the SAME (ring-mapped) token
    // row — they must never drift apart, or the reader pairs a row's codes
    // with another row's scale.
    const int abs_row = grim_kv_ring_row(past + step, cap_rows, sink_rows);
    // Last-writer-wins within a single dispatch: when the ring wraps several
    // steps onto the same row, only the newest step (largest t that maps to
    // this row) writes, matching the sequential overwrite order the eager path
    // uses and avoiding a block-level data race on the same destination bytes.
    bool _keep = true;
    for (int _j = step + 1; _j < steps; ++_j)
        if (grim_kv_ring_row(past + _j, cap_rows, sink_rows) == abs_row) { _keep = false; break; }
    if (!_keep) return;
    const long long src_base = ((long long)slot * steps + step) * kv_stride + (long long)kh * head_dim;
    const long long dst_base = (long long)slot * arena_slot_stride + (long long)abs_row * kv_stride + (long long)kh * head_dim;
    const long long sc_idx = (long long)slot * scale_slot_stride + (long long)abs_row * nkv_heads + kh;
    const int wave_size = warpSize;
    const int num_waves = blockDim.x / wave_size;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    float v = (tid < head_dim) ? k_rot[src_base + tid] : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = wave_size >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, off));
    // Cross-wave fold through shared (mirrors grim_qkv_attention), then
    // broadcast the winning scale: every quantizing thread needs the SAME
    // denominator, not its wave's partial max.
    __shared__ float s_max[8];
    __shared__ float s_scale;
    if (lane_id == 0) s_max[wave_id] = amax;
    __syncthreads();
    float mx = (tid < num_waves) ? s_max[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off));
    // NOTE: lanes outside wave 0 hold a partial max here; only lane 0's
    // value is final (contributors tids 0..num_waves-1 all live in wave 0
    // when num_waves <= wave_size, i.e. block 256 on wave32/wave64).
    float scale = 1.0f;
    if (tid == 0) {
        // Legacy int8 convention (matches `grim_kv_dequant_attention`): the
        // stored scale is the vector maxabs and codes are fractions of it,
        // dequant = (code-128)/127*scale. NOT the step size.
        scale = (mx > 1e-30f) ? mx : 1.0f;
        scales[sc_idx] = scale;
        s_scale = scale;
    }
    __syncthreads();
    scale = s_scale;
    if (tid < head_dim) {
        // Reciprocal of the BROADCAST winning scale (not the thread's
        // partial mx): every code in the vector shares one denominator.
        // Codes are fractions of maxabs: q = round(v/scale*127).
        float inv = (scale > 1e-30f) ? (127.0f / scale) : 0.0f;
        int q = (int)__builtin_roundf(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        // Stored biased by 128 (u8); readers subtract 128 (matches the
        // legacy int8 dequant convention `(int8-128)/127*scale` with the
        // sign folded into the byte).
        codes[dst_base + tid] = (unsigned char)(q + 128);
    }
}

// Phase 3 (graph i4 append): the int4 twin of `grim_kv_append_i8`. Same
// device-side `past` and same ring mapping, so capture bakes no host scalar;
// the difference is the PACKING. Two codes per byte, low nibble first, biased
// +7, per-(row, kv_head) amax - bit-for-bit the mapping
// `grim_kv_quantize_rows_i4` writes, which is what the parity gate pins.
//
// codes row stride is `kv_stride / 2` BYTES and a head's is `head_dim / 2`.
extern "C" __global__ void grim_kv_append_i4(
    const float* __restrict__ k_rot,
    const int* __restrict__ past_dev,
    unsigned char* __restrict__ codes,
    float* __restrict__ scales,
    int kv_stride,
    int nkv_heads,
    int head_dim,
    int steps,
    int batch,
    int arena_slot_stride,
    int scale_slot_stride,
    int cap_rows,
    int sink_rows) {
    const int vec = blockIdx.x;  // one head-vector per block
    const int tid = threadIdx.x;
    const int vecs_per_slot = steps * nkv_heads;
    const int total_vecs = batch * vecs_per_slot;
    if (vec >= total_vecs) return;
    const int slot = vec / vecs_per_slot;
    const int rem = vec - slot * vecs_per_slot;
    const int step = rem / nkv_heads;
    const int kh = rem - step * nkv_heads;
    const int past = past_dev[slot];
    // Codes and scales MUST land on the same ring-mapped row: a reader pairs
    // them by row index, so drift pairs one row's codes with another's scale.
    const int abs_row = grim_kv_ring_row(past + step, cap_rows, sink_rows);
    bool _keep = true;
    for (int _j = step + 1; _j < steps; ++_j)
        if (grim_kv_ring_row(past + _j, cap_rows, sink_rows) == abs_row) { _keep = false; break; }
    if (!_keep) return;
    const long long src_base = ((long long)slot * steps + step) * kv_stride
                             + (long long)kh * head_dim;
    // BYTES: half the element stride, and half the head.
    const long long dst_base = (long long)slot * arena_slot_stride
                             + (long long)abs_row * (kv_stride / 2)
                             + (long long)kh * (head_dim / 2);
    const long long sc_idx = (long long)slot * scale_slot_stride
                           + (long long)abs_row * nkv_heads + kh;

    const int wave_size = warpSize;          // 32 on RDNA, 64 on CDNA
    const int num_waves = blockDim.x / wave_size;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;

    float v = (tid < head_dim) ? k_rot[src_base + tid] : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = wave_size >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, off));
    __shared__ float s_max[8];
    __shared__ float s_scale;
    if (lane_id == 0) s_max[wave_id] = amax;
    __syncthreads();
    // `tid < num_waves` zero-fills the unused slots, so the 8-wide fold below
    // is correct for both wave32 (8 waves at block 256) and wave64 (4 waves).
    float mx = (tid < num_waves) ? s_max[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off));
    float scale = 1.0f;
    if (tid == 0) {
        // amax, NOT the step: dequant is (code - 7)/7 * scale, the same
        // convention `grim_dequant_iN` and the eager quantizer use.
        scale = (mx > 1e-30f) ? mx : 1.0f;
        scales[sc_idx] = scale;
        s_scale = scale;
    }
    __syncthreads();
    scale = s_scale;

    int q = 7;
    if (tid < head_dim) {
        float inv = (scale > 1e-30f) ? (7.0f / scale) : 0.0f;
        int val = (int)__builtin_roundf(v * inv);
        val = val < -7 ? -7 : (val > 7 ? 7 : val);
        q = val + 7;                       // 0..14; code 15 is unreachable
    }
    // Pack adjacent pairs. The partner lane is inside the same head-vector
    // because head_dim is even (the launcher enforces it), so no lane pairs
    // across a head boundary.
    int q_odd = __shfl_xor_sync(0xffffffffffffffffULL, q, 1);
    if ((tid & 1) == 0 && tid < head_dim) {
        unsigned char packed = (unsigned char)((q & 0x0f) | ((q_odd & 0x0f) << 4));
        codes[dst_base + (tid >> 1)] = packed;
    }
}

// ── WhiteCrow (u4 group-128) GRAPH-form append ─────────────────────────────
//
// Device-side append + quantize for the dense WhiteCrow arena: the int4 twin
// `grim_kv_append_i4`'s structure (device `past`, ring mapping, duplicate-skip)
// fused with `grim_kv_quantize_rows_whitecrow`'s EXACT quantizer body, so the
// graph path emits bit-identical bytes to the eager quantizer (pinned by
// `whitecrow_graph_append_matches_eager_quantizer`).
//
// Differences vs grim_kv_append_i4:
//   * one block per (slot, step, kv_head, GROUP) of 128 values — WhiteCrow
//     groups are 128 values, so block = 128 and grid covers
//     batch * steps * nkv * (head_dim/128).
//   * NO scales sidecar: the bf16 scale + u8 zero ride inline in each 67-byte
//     block; `arena_slot_stride` and the row stride are in BYTES.
// ── FUSED K-rope + WhiteCrow append (one node replaces two) ───────────────
//
// Per attention layer per decode step, the route ran grim_rope_dev_base (K
// arm) and grim_kv_append_whitecrow (K arm) back to back: rope reads k_buf
// and writes k_buf in place, then the append reads k_buf and quantizes into
// the arena. This kernel does both in one launch: each thread reads its PRE-
// rope K value directly from k_buf, applies the NeoX rotation to its pair
// (both pair members re-read from k_pre, which stays read-only for the whole
// launch), then quantizes the ROTATED group into the 67-byte arena block
// with byte-identical encode to grim_kv_append_whitecrow (affine bf16 scale,
// u8 zero, even/odd lane nibble pairing through shared memory).
//
// Geometry and ring/duplicate-skip semantics are identical to
// grim_kv_append_whitecrow. Only the K arm is fused: Q rope feeds attention
// (no append), V append has no rope — both keep their existing nodes.
//
// Graph-capture safe: caller-owned buffers + device pos only.
extern "C" __global__ void grim_rope_append_whitecrow_k(
    const float* __restrict__ k_pre,          // [batch, kv_stride] PRE-rope K (k_buf)
    const unsigned int* __restrict__ pos_base, // [batch] per-slot base positions
    unsigned char* __restrict__ dst,          // WhiteCrow arena (67-byte blocks)
    int kv_stride,                            // elements (nkv * head_dim)
    int nkv_heads,
    int head_dim,
    int steps,
    int batch,
    int arena_slot_stride,                    // BYTES per slot region
    int cap_rows,
    int sink_rows,
    float rope_base,
    int interleaved,
    int rotary_dim)
{
    const int groups_per_head = head_dim / 128;
    const int g = blockIdx.x;
    const int per_slot = steps * nkv_heads * groups_per_head;
    if (g >= batch * per_slot) return;
    const int slot = g / per_slot;
    const int r = g - slot * per_slot;
    const int step = r / (nkv_heads * groups_per_head);
    const int rem = r - step * nkv_heads * groups_per_head;
    const int kh = rem / groups_per_head;
    const int gi = rem - kh * groups_per_head;
    const int tid = threadIdx.x;        // 0..127, one per value

    const int past = pos_base[slot];
    const int abs_row = grim_kv_ring_row(past + step, cap_rows, sink_rows);
    for (int _j = step + 1; _j < steps; ++_j)
        if (grim_kv_ring_row(past + _j, cap_rows, sink_rows) == abs_row) return;

    const long long src_base = ((long long)slot * steps + step) * kv_stride
                             + (long long)kh * head_dim + (long long)gi * 128;
    const long long row_bytes = (long long)nkv_heads * groups_per_head * 67;
    const long long dst_base = (long long)slot * arena_slot_stride
                             + (long long)abs_row * row_bytes
                             + (long long)kh * groups_per_head * 67
                             + (long long)gi * 67;

    // ── NeoX/interleaved RoPE: per-ELEMENT rotation (pair re-read) ──
    // rope_dev_base has one thread per PAIR writing both out[a] and out[b];
    // here every tid owns exactly ONE element and computes its own rotated
    // value, reading the partner from k_pre (read-only for the whole launch):
    //   NeoX:       tid < rhalf            -> a-side, partner = tid + rhalf,
    //                                        v = x[t]*cos(f_t) - x[p]*sin(f_t)
    //               rhalf <= tid < 2*rhalf -> b-side, partner = tid - rhalf,
    //                                        v = x[t]*cos(f_p) + x[p]*sin(f_p)
    //   interleaved: even tid a-side (partner t+1), odd tid b-side (t-1),
    //                                        freq index = tid / 2
    //   tail [rotary_dim, head_dim) passes through.
    const int i = tid;
    const int rhalf = rotary_dim / 2;
    // rn-intrinsics force non-FMA mul/add so the in-register rotation is
    // BIT-identical to grim_rope_dev_base's memory-round-tripped result —
    // without them, FMA contraction shifts the last ulp and the quantizer's
    // roundf flips nibbles at rounding boundaries.
    float v;
    if (interleaved) {
        const int pair = i / 2;
        const float posf = (float)(past + step);
        const float freq = 1.0f / powf(rope_base, (2.0f * (float)pair) / (float)(2 * rhalf));
        const float ang = posf * freq;
        const float cos_v = __cosf(ang);
        const float sin_v = __sinf(ang);
        const bool a_side = (i % 2) == 0;
        const int p_off = a_side ? (i + 1) : (i - 1);
        const float xs = k_pre[src_base + i];
        const float xp = k_pre[src_base + p_off];
        v = a_side ? (__fadd_rn(__fmul_rn(xs, cos_v), -__fmul_rn(xp, sin_v)))
                   : (__fadd_rn(__fmul_rn(xp, cos_v), __fmul_rn(xs, sin_v)));
    } else if (i < rhalf) {
        const float posf = (float)(past + step);
        const float freq = 1.0f / powf(rope_base, (2.0f * (float)i) / (float)(2 * rhalf));
        const float ang = posf * freq;
        const float cos_v = __cosf(ang);
        const float sin_v = __sinf(ang);
        const float xs = k_pre[src_base + i];
        const float xp = k_pre[src_base + i + rhalf];
        v = __fadd_rn(__fmul_rn(xs, cos_v), -__fmul_rn(xp, sin_v));
    } else if (i < 2 * rhalf) {
        const int pi = i - rhalf;
        const float posf = (float)(past + step);
        const float freq = 1.0f / powf(rope_base, (2.0f * (float)pi) / (float)(2 * rhalf));
        const float ang = posf * freq;
        const float cos_v = __cosf(ang);
        const float sin_v = __sinf(ang);
        const float xs = k_pre[src_base + i];
        const float xp = k_pre[src_base + pi];
        // out[b] = x[b]*cos + x[a]*sin — the B element is xs, not xp.
        v = __fadd_rn(__fmul_rn(xs, cos_v), __fmul_rn(xp, sin_v));
    } else {
        v = k_pre[src_base + i];
    }

    // ── Affine bf16 quantization: byte-identical to grim_kv_append_whitecrow ──
    __shared__ float s_min[128];
    __shared__ float s_max[128];
    s_min[tid] = v;
    s_max[tid] = v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + off]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        }
        __syncthreads();
    }
    float mn = s_min[0];
    float mx = s_max[0];

    float d = fmaxf((mx - mn) / 15.0f, 1e-30f);
    unsigned int dbits = __float_as_uint(d);
    unsigned short sc16 = (unsigned short)(dbits >> 16);
    float d_bf16 = __uint_as_float(((unsigned int)sc16) << 16);
    float zero_f = __builtin_roundf(-mn / d_bf16);
    zero_f = fminf(fmaxf(zero_f, 0.0f), 15.0f);
    unsigned char zero = (unsigned char)zero_f;

    int nib = (int)__builtin_roundf(v / d_bf16) + (int)zero;
    nib = nib < 0 ? 0 : (nib > 15 ? 15 : nib);

    __shared__ unsigned char s_codes[64];
    if ((tid & 1) == 0) {
        s_codes[tid >> 1] = (unsigned char)(nib & 0x0F);
    }
    __syncthreads();
    if ((tid & 1) == 1) {
        s_codes[tid >> 1] |= (unsigned char)((nib & 0x0F) << 4);
    }
    __syncthreads();

    if (tid < 64) {
        dst[dst_base + tid] = s_codes[tid];
    } else if (tid == 64) {
        dst[dst_base + 64] = (unsigned char)(sc16 & 0xFF);
        dst[dst_base + 65] = (unsigned char)(sc16 >> 8);
        dst[dst_base + 66] = zero;
    }
}

// SPEED-DOT4: Graph-capturable Q8_1 KV append.
// Quantizes incoming f32 tokens into 36-byte Q8_1 blocks [d: fp16][sum: fp16][32 x int8]
// at the ring position past_dev[slot] + step.
extern "C" __global__ void grim_kv_append_q81(
    const float* __restrict__ k_rot,
    const int* __restrict__ past_dev,
    unsigned char* __restrict__ dst,
    int kv_stride,
    int nkv_heads,
    int head_dim,
    int steps,
    int batch,
    int arena_slot_stride,
    int cap_rows,
    int sink_rows) {
    const int g = blockIdx.x;
    const int num_blocks = head_dim / 32;
    if (num_blocks <= 0) return;
    const int per_slot = steps * nkv_heads * num_blocks;
    const int total = batch * per_slot;
    if (g >= total) return;
    const int slot = g / per_slot;
    const int r = g - slot * per_slot;
    const int step = r / (nkv_heads * num_blocks);
    const int rem = r - step * nkv_heads * num_blocks;
    const int kh = rem / num_blocks;
    const int blk = rem - kh * num_blocks;
    const int past = past_dev[slot];

    const int abs_row = grim_kv_ring_row(past + step, cap_rows, sink_rows);
    bool _keep = true;
    for (int _j = step + 1; _j < steps; ++_j) {
        if (grim_kv_ring_row(past + _j, cap_rows, sink_rows) == abs_row) { _keep = false; break; }
    }
    if (!_keep) return;

    const long long src_base = ((long long)slot * steps + step) * kv_stride
                             + (long long)kh * head_dim + (long long)blk * 32;
    const long long row_bytes = (long long)nkv_heads * num_blocks * 36;
    const long long dst_base = (long long)slot * arena_slot_stride
                             + (long long)abs_row * row_bytes
                             + (long long)kh * num_blocks * 36
                             + (long long)blk * 36;
    const int e = threadIdx.x; // 0..31

    float v = k_rot[src_base + e];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor(amax, off);
        if (other > amax) amax = other;
    }
    float d = (amax / 127.0f > 1e-30f) ? (amax / 127.0f) : 1e-30f;
    unsigned char* out_blk = dst + dst_base;
    if (e == 0) {
        __half dhalf = __float2half(d);
        __builtin_memcpy(out_blk, &dhalf, sizeof(dhalf));
        __half zero = __float2half(0.0f);
        __builtin_memcpy(out_blk + 2, &zero, sizeof(zero));
    }
    int q = __float2int_rn(v / d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    out_blk[4 + e] = (unsigned char)((signed char)q);
}

// K6V4 (2026-12-16): graph-capturable 6-bit K append. 28-byte blocks
// [d: fp16][pad: fp16][24 B = 32 x 6-bit two's-complement codes, LSB-first].
// d = amax/32, codes clamp to [-32, 31]. The four lanes that own each 6-byte
// span gather their eight codes with __shfl and write disjoint byte ranges, so
// there is no read-modify-write race; the K6V4 attention sign-extends the codes
// back to int8 for the existing sudot4 path.
extern "C" __global__ void grim_kv_append_k6(
    const float* __restrict__ k_rot,
    const int* __restrict__ past_dev,
    unsigned char* __restrict__ dst,
    int kv_stride,
    int nkv_heads,
    int head_dim,
    int steps,
    int batch,
    int arena_slot_stride,
    int cap_rows,
    int sink_rows) {
    const int g = blockIdx.x;
    const int num_blocks = head_dim / 32;
    if (num_blocks <= 0) return;
    const int per_slot = steps * nkv_heads * num_blocks;
    const int total = batch * per_slot;
    if (g >= total) return;
    const int slot = g / per_slot;
    const int r = g - slot * per_slot;
    const int step = r / (nkv_heads * num_blocks);
    const int rem = r - step * nkv_heads * num_blocks;
    const int kh = rem / num_blocks;
    const int blk = rem - kh * num_blocks;
    const int past = past_dev[slot];

    const int abs_row = grim_kv_ring_row(past + step, cap_rows, sink_rows);
    bool _keep = true;
    for (int _j = step + 1; _j < steps; ++_j) {
        if (grim_kv_ring_row(past + _j, cap_rows, sink_rows) == abs_row) { _keep = false; break; }
    }
    if (!_keep) return;

    const long long src_base = ((long long)slot * steps + step) * kv_stride
                             + (long long)kh * head_dim + (long long)blk * 32;
    const long long row_bytes = (long long)nkv_heads * num_blocks * 28;
    const long long dst_base = (long long)slot * arena_slot_stride
                             + (long long)abs_row * row_bytes
                             + (long long)kh * num_blocks * 28
                             + (long long)blk * 28;
    const int e = threadIdx.x; // 0..31

    float v = k_rot[src_base + e];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor(amax, off);
        if (other > amax) amax = other;
    }
    float d = (amax / 32.0f > 1e-30f) ? (amax / 32.0f) : 1e-30f;
    unsigned char* out_blk = dst + dst_base;
    if (e == 0) {
        __half dhalf = __float2half(d);
        __builtin_memcpy(out_blk, &dhalf, sizeof(dhalf));
        __half zero = __float2half(0.0f);
        __builtin_memcpy(out_blk + 2, &zero, sizeof(zero));
    }
    int q = __float2int_rn(v / d);
    q = q < -32 ? -32 : (q > 31 ? 31 : q);
    // Every lane runs the shuffles (warp-uniform mask); only e < 4 stores.
    unsigned long long acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned int c = (unsigned int)__shfl(q, 8 * (e & 3) + i) & 0x3Fu;
        if (e < 4) acc |= ((unsigned long long)c) << (6 * i);
    }
    if (e < 4) {
        unsigned char* o6 = out_blk + 4 + 6 * e;
        #pragma unroll
        for (int i = 0; i < 6; ++i) o6[i] = (unsigned char)((acc >> (8 * i)) & 0xFFu);
    }
}

extern "C" __global__ void grim_kv_append_whitecrow(
    const float* __restrict__ k_rot,
    const int* __restrict__ past_dev,
    unsigned char* __restrict__ dst,   // interleaved 67-byte blocks
    int kv_stride,                     // elements (nkv * head_dim)
    int nkv_heads,
    int head_dim,
    int steps,
    int batch,
    int arena_slot_stride,             // BYTES per slot arena region
    int cap_rows,
    int sink_rows) {
    const int g = blockIdx.x;          // one 128-value group per block
    const int groups_per_head = head_dim >> 7; // head_dim / 128
    if (groups_per_head <= 0) return;
    const int per_slot = steps * nkv_heads * groups_per_head;
    const int total = batch * per_slot;
    if (g >= total) return;
    const int slot = g / per_slot;
    const int r = g - slot * per_slot;
    const int step = r / (nkv_heads * groups_per_head);
    const int rem = r - step * nkv_heads * groups_per_head;
    const int kh = rem / groups_per_head;
    const int gi = rem - kh * groups_per_head;
    const int past = past_dev[slot];
    // Same ring mapping + duplicate-skip as grim_kv_append_i4: when the ring
    // wraps mid-call, a later step lands on the same abs_row as an earlier
    // one — only the LAST writer may keep it, so a stale earlier quantization
    // cannot overwrite the newer row.
    const int abs_row = grim_kv_ring_row(past + step, cap_rows, sink_rows);
    bool _keep = true;
    for (int _j = step + 1; _j < steps; ++_j)
        if (grim_kv_ring_row(past + _j, cap_rows, sink_rows) == abs_row) { _keep = false; break; }
    if (!_keep) return;

    const long long src_base = ((long long)slot * steps + step) * kv_stride
                             + (long long)kh * head_dim + (long long)gi * 128;
    // BYTES: a row holds nkv heads x groups_per_head x 67-byte blocks.
    const long long row_bytes = (long long)nkv_heads * groups_per_head * 67;
    const long long dst_base = (long long)slot * arena_slot_stride
                             + (long long)abs_row * row_bytes
                             + (long long)kh * groups_per_head * 67
                             + (long long)gi * 67;
    const int tid = threadIdx.x;        // 0..127, one per value

    float v = k_rot[src_base + tid];

    // Block-wide min/max reduction over the 128 values (identical to the
    // eager quantizer so the grid is bit-identical).
    __shared__ float s_min[128];
    __shared__ float s_max[128];
    s_min[tid] = v;
    s_max[tid] = v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + off]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        }
        __syncthreads();
    }
    float mn = s_min[0];
    float mx = s_max[0];

    // Affine grid: scale = (max-min)/15 (bf16-rounded, truncating to match the
    // host `to_bf16`), zero = round(-min/scale) clamped to [0,15].
    float d = fmaxf((mx - mn) / 15.0f, 1e-30f);
    unsigned int dbits = __float_as_uint(d);
    unsigned short sc16 = (unsigned short)(dbits >> 16);
    float d_bf16 = __uint_as_float(((unsigned int)sc16) << 16);
    float zero_f = __builtin_roundf(-mn / d_bf16);
    zero_f = fminf(fmaxf(zero_f, 0.0f), 15.0f);
    unsigned char zero = (unsigned char)zero_f;

    // Each value -> a nibble in [0,15].
    int nib = (int)__builtin_roundf(v / d_bf16) + (int)zero;
    nib = nib < 0 ? 0 : (nib > 15 ? 15 : nib);

    // Pack adjacent even/odd lanes into one byte (low nibble first), staged in
    // shared memory so the writer can be ordered before the OR.
    __shared__ unsigned char s_codes[64];
    if ((tid & 1) == 0) {
        s_codes[tid >> 1] = (unsigned char)(nib & 0x0F);
    }
    __syncthreads();
    if ((tid & 1) == 1) {
        s_codes[tid >> 1] |= (unsigned char)((nib & 0x0F) << 4);
    }
    __syncthreads();

    // Emit 64 code bytes + 2 scale bytes (LE bf16) + 1 zero byte.
    if (tid < 64) {
        dst[dst_base + tid] = s_codes[tid];
    } else if (tid == 64) {
        dst[dst_base + 64] = (unsigned char)(sc16 & 0xFF);
        dst[dst_base + 65] = (unsigned char)(sc16 >> 8);
        dst[dst_base + 66] = zero;
    }
}

// Item 3 — device-side KV append. Replaces the host-offset `copy_slice_into`:
// each thread reads `past = past_dev[slot]` ON DEVICE, computes its own destination
// offset `slot*arena_slot_stride + past*kv_stride + local`, and copies one element.
// Offsets are computed entirely on-device so the append is graph-capturable
// (no host scalar baked in). `batch==1` → slot is always 0 (legacy layout).
extern "C" __global__ void grim_kv_append(
    float* __restrict__ k_arena,
    const float* __restrict__ k_rot,
    const int* __restrict__ past_dev,
    int kv_stride,
    int steps,
    int batch,
    int arena_slot_stride,
    int f16,
    int cap_rows,
    int sink_rows
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int per_slot = steps * kv_stride;
    const int total = batch * per_slot;
    if (tid >= total) return;
    const int slot = (batch > 1) ? (tid / per_slot) : 0;
    const int local = tid - slot * per_slot;
    const int past = past_dev[slot];
    // Phase 3: map the token row through the eviction ring. `local` walks the
    // whole steps x kv_stride span, so the row advances every kv_stride
    // elements and the in-row column is the remainder.
    const int row_local = local / kv_stride;
    const int col = local - row_local * kv_stride;
    const int dst_tok = grim_kv_ring_row(past + row_local, cap_rows, sink_rows);
    long long off = (long long)slot * arena_slot_stride + (long long)dst_tok * kv_stride + col;
    if (f16) {
        // GRAVE Phase 1: arena holds f16 (2-byte) elements at the same
        // element offsets; convert on store.
        unsigned short* a16 = (unsigned short*)k_arena;
        a16[off] = f32_to_fp16_bits_device(k_rot[tid]);
    } else {
        k_arena[off] = k_rot[tid];
    }
}

// Item 3 — device-total attention variant. Identical math to `grim_qkv_attention`
// EXCEPT the KV length `kv_seq_len` is read from a device scalar (`total_dev`)
// instead of being baked in as a host parameter. This makes the attention node
// graph-capturable even though `past` changes every token: total_dev is a graph
// input pointer, replayed with the live value. Only the kv_seq_len parameter is
// replaced; cache_offset is dropped (decode is always steps==1 at abs position
// total-1, which the caller passes as part of total_dev semantics via total only).

// ─────────────────────────────────────────────────────────────────────────────
// Query-tiled prefill attention.
//
// `grim_qkv_attention` launches one block per (query, head) and each block reads
// its whole causal KV range from DRAM, so a K/V element is re-read once per
// query: at 3928 tokens that is 126.4 GB per launch, and the measured 287 ms is
// exactly that traffic at ~440 GB/s (this card is 256-bit GDDR6, ~640 GB/s
// theoretical). The kernel is at its memory roofline — the only lever is to
// read K/V less often.
//
// This variant puts QT consecutive queries in one block, so a K/V element read
// from DRAM is reused QT times out of registers. Traffic falls by ~QT.
//
// Contract: head_dim <= 256, block = 128 (4 waves), no sliding window, no
// softcap, no alibi — callers that need those keep the scalar kernel. Each
// query keeps its own online-softmax state and its own causal bound
// (abs_i = cache_offset + i), so the tiling does not change the result.
extern "C" __global__ void grim_qkv_attention_tiled(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d, int qt
) {
    constexpr int QMAX = 4;
    const int h = blockIdx.y;
    const int i0 = blockIdx.x * qt;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_waves = blockDim.x >> 5;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int kv_stride = num_kv_heads * head_dim;
    const int nqt = (qt < QMAX) ? qt : QMAX;
    // QMAX is the UNROLL width: unrolling wider than the tile makes every K/V
    // row do the wider tile's work and blows the register arrays (measured:
    // QMAX=8 with qt=4 was slower than the scalar kernel it replaced).

    __shared__ float s_m[QMAX][4];
    __shared__ float s_s[QMAX][4];
    __shared__ float s_acc[QMAX][4][260];

    // Per-query state: q in registers, online-softmax max/sum, and the
    // value accumulator (8 chunks of head_dim/32).
    float qreg[QMAX][8];
    float acc[QMAX][8];
    float rmax[QMAX];
    float rsum[QMAX];
    #pragma unroll
    for (int t = 0; t < QMAX; ++t) {
        rmax[t] = -1e30f;
        rsum[t] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc[t][c] = 0.0f;
            const int d = lane + c * 32;
            const int i = i0 + t;
            qreg[t][c] = (t < nqt && i < seq_len && d < head_dim)
                ? q[((long long)i * num_heads + h) * head_dim + d] : 0.0f;
        }
    }

    // Block KV range: [0, hi_max). A query t only owns keys up to its own
    // abs_i, and abs_i grows with t, so for a given j the participating
    // queries are exactly t >= j - (cache_offset + i0).
    const int abs_i_last = cache_offset + i0 + nqt - 1;
    const int hi = (abs_i_last + 1 < kv_seq_len) ? (abs_i_last + 1) : kv_seq_len;
    const int range_len = (hi > 0) ? hi : 0;
    const int base = range_len / num_waves;
    const int rem = range_len % num_waves;
    const int j_start = wave * base + (wave < rem ? wave : rem);
    const int j_end = j_start + base + (wave < rem ? 1 : 0);

    const unsigned short* k16 = (const unsigned short*)k_tensor;
    const unsigned short* v16 = (const unsigned short*)v_tensor;

    // Software-pipelined loads: row j+1 is fetched while row j is consumed.
    // Without this the loop serializes on its two HBM loads per iteration —
    // the kernel was latency-bound at ~50 GB/s achieved, well under the
    // ~440 GB/s the traffic alone would allow.
    auto load_kv_row = [&](int j, float* kr, float* vr) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = lane + c * 32;
            if (d < head_dim) {
                const long long off = (long long)kv_head * head_dim + (long long)j * kv_stride + d;
                kr[c] = fp16_bits_to_float_device(k16[off]);
                vr[c] = fp16_bits_to_float_device(v16[off]);
            } else {
                kr[c] = 0.0f;
                vr[c] = 0.0f;
            }
        }
    };
    float kreg[8];
    float vreg[8];
    if (j_start < j_end) load_kv_row(j_start, kreg, vreg);
    for (int j = j_start; j < j_end; ++j) {
        float knext[8];
        float vnext[8];
        if (j + 1 < j_end) load_kv_row(j + 1, knext, vnext);
        const int t_min = (j - cache_offset - i0 > 0) ? (j - cache_offset - i0) : 0;
        #pragma unroll
        for (int t = 0; t < QMAX; ++t) {
            if (t >= nqt || t < t_min) continue;
            float score = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) score += qreg[t][c] * kreg[c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) score += __shfl_xor(score, off);
            score *= inv_sqrt_d;
            const float m_new = fmaxf(rmax[t], score);
            const float sa = expf(rmax[t] - m_new);
            const float sb = expf(score - m_new);
            rmax[t] = m_new;
            rsum[t] = rsum[t] * sa + sb;
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc[t][c] = acc[t][c] * sa + sb * vreg[c];
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            kreg[c] = knext[c];
            vreg[c] = vnext[c];
        }
    }

    // Publish per-(query, wave) partials, then let wave 0 merge them.
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < QMAX; ++t) {
            s_m[t][wave] = rmax[t];
            s_s[t][wave] = rsum[t];
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = lane + c * 32;
        if (d < 256) {
            #pragma unroll
            for (int t = 0; t < QMAX; ++t) {
                s_acc[t][wave][d] = (t < nqt && d < head_dim) ? acc[t][c] : 0.0f;
            }
        }
    }
    __syncthreads();
    if (wave != 0) return;

    #pragma unroll
    for (int t = 0; t < QMAX; ++t) {
        if (t >= nqt) continue;
        const int i = i0 + t;
        if (i >= seq_len) continue;
        float m_final = s_m[t][0];
        float sum_final = s_s[t][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (w >= num_waves) break;
            const float mw = s_m[t][w];
            const float uw = s_s[t][w];
            const float m_new = fmaxf(m_final, mw);
            const float sa = expf(m_final - m_new);
            const float sb = expf(mw - m_new);
            sum_final = sum_final * sa + uw * sb;
            m_final = m_new;
        }
        const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
        float* orow = out + ((long long)i * num_heads + h) * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = lane + c * 32;
            if (d < head_dim) {
                float a = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (w >= num_waves) break;
                    a += s_acc[t][w][d] * expf(s_m[t][w] - m_final);
                }
                orow[d] = a * inv_sum;
            }
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
typedef _Float16 grim_attn_half8 __attribute__((ext_vector_type(8)));
typedef float grim_attn_float8 __attribute__((ext_vector_type(8)));

// RDNA4 (gfx1200/gfx1201) FlashAttention-2 WMMA prefill kernel for F16 KV.
// BR = 64 queries (4 waves x 16), BC = 32 keys (2 WMMA tiles of 16), head_dim <= 256 (multiple of 16).
// Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 for both QK^T and PV.
extern "C" __global__ void grim_qkv_attention_wmma_f16(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k_tensor,
    const unsigned short* __restrict__ v_tensor,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    constexpr int BR = 64;
    constexpr int BC = 32;
    const int h = blockIdx.y;
    const int i0 = blockIdx.x * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int kv_stride = num_kv_heads * head_dim;
    const int d_tiles = head_dim >> 4; // head_dim / 16 (<= 16)

    // LDS: sQ[64][264] (33.8 KB) + sKV union (18.4 KB) + sP[64][36] (4.6 KB) = 56.8 KB (< 64 KB)
    __shared__ _Float16 sQ[BR][264];
    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[BR][36];

    // 1. Load Q[i0..i0+BR, 0..head_dim] from F32 HBM into F16 LDS once.
    const int total_q_elems = BR * head_dim;
    for (int idx = tid; idx < total_q_elems; idx += 128) {
        const int r = idx / head_dim;
        const int d = idx % head_dim;
        const int qi = i0 + r;
        float val = (qi < seq_len) ? q[((long long)qi * num_heads + h) * head_dim + d] : 0.0f;
        sQ[r][d] = (_Float16)val;
    }

    // Per-wave output accumulators (up to 16 d_tiles x 8 floats = 128 VGPRs) and online softmax state.
    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const _Float16* k16 = reinterpret_cast<const _Float16*>(k_tensor);
    const _Float16* v16 = reinterpret_cast<const _Float16*>(v_tensor);

    const int total_kv_elems = BC * head_dim;
    const int wave_q0 = i0 + wave * 16;
    const int wave_max_abs_i = cache_offset + wave_q0 + 15;

    for (int j0 = 0; j0 < hi; j0 += BC) {
        // 2. Cooperative load K[j0..j0+BC, 0..head_dim] into sKV.k
        for (int idx = tid; idx < total_kv_elems; idx += 128) {
            const int c = idx / head_dim;
            const int d = idx % head_dim;
            const int kj = j0 + c;
            sKV.k[c][d] = (kj < hi)
                ? k16[(long long)kv_head * head_dim + (long long)kj * kv_stride + d]
                : (_Float16)0.0f;
        }
        __syncthreads();

        // 3. Wave-level QK^T via WMMA + online softmax -> sP
        if (wave_q0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const int q_row_a = wave * 16 + lane_r;
            for (int d0 = 0; d0 < head_dim; d0 += 16) {
                const int doff = d0 + lane_h * 8;
                grim_attn_half8 va = *reinterpret_cast<const grim_attn_half8*>(&sQ[q_row_a][doff]);
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb1, s1);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = wave_q0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;

                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;

                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * 16 + local_row][lane_r] = (_Float16)p0;
                sP[wave * 16 + local_row][16 + lane_r] = (_Float16)p1;

                if (alpha != 1.0f) {
                    for (int dt = 0; dt < d_tiles; ++dt) {
                        o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        // 4. Cooperative load V[j0..j0+BC, 0..head_dim] transposed into sKV.vt[head_dim][36]
        for (int idx = tid; idx < total_kv_elems; idx += 128) {
            const int c = idx / head_dim;
            const int d = idx % head_dim;
            const int vj = j0 + c;
            sKV.vt[d][c] = (vj < hi)
                ? v16[(long long)kv_head * head_dim + (long long)vj * kv_stride + d]
                : (_Float16)0.0f;
        }
        __syncthreads();

        // 5. Wave-level O += P * V via WMMA
        if (wave_q0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * 16 + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            for (int dt = 0; dt < d_tiles; ++dt) {
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize and store output
    if (wave_q0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = wave_q0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                for (int dt = 0; dt < d_tiles; ++dt) {
                    orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}

// RDNA4 (gfx1200/gfx1201) FlashAttention-2 WMMA v2 prefill kernel for F16 KV.
// Improvements over v1:
// 1. Keeps Q in VGPRs (grim_attn_half8 q_reg[16] = 64 VGPRs), eliminating 33.8 KB sQ LDS -> 23 KB total LDS (>= 2 WG/CU).
// 2. Coalesced 16-byte uint4 (8-half) HBM loads for both K and V (8 vector loads/thread instead of 64 scalar loads).
extern "C" __global__ void grim_qkv_attention_wmma_f16_v2(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k_tensor,
    const unsigned short* __restrict__ v_tensor,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    constexpr int BR = 64;
    constexpr int BC = 32;
    const int h = blockIdx.y;
    const int i0 = blockIdx.x * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int kv_stride = num_kv_heads * head_dim;
    const int d_tiles = head_dim >> 4;

    // LDS: sKV union (18.4 KB) + sP[64][36] (4.6 KB) = 23.0 KB -> >= 2 WGs/CU
    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[BR][36];

    // 1. Load this wave's Q fragment directly into VGPRs once (64 VGPRs for head_dim=256)
    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + wave * 16 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const _Float16* k16 = reinterpret_cast<const _Float16*>(k_tensor);
    const _Float16* v16 = reinterpret_cast<const _Float16*>(v_tensor);

    const int vec_per_row = head_dim >> 3; // head_dim / 8 (32 for hd=256)
    const int total_vecs = BC * vec_per_row;
    const int wave_q0 = i0 + wave * 16;
    const int wave_max_abs_i = cache_offset + wave_q0 + 15;

    for (int j0 = 0; j0 < hi; j0 += BC) {
        // 2. Coalesced uint4 (8-half) load of K[j0..j0+BC, 0..head_dim] into sKV.k
        for (int vidx = tid; vidx < total_vecs; vidx += 128) {
            const int c = vidx / vec_per_row;
            const int d = (vidx % vec_per_row) << 3;
            const int kj = j0 + c;
            if (kj < hi) {
                *reinterpret_cast<uint4*>(&sKV.k[c][d]) =
                    *reinterpret_cast<const uint4*>(&k16[(long long)kv_head * head_dim + (long long)kj * kv_stride + d]);
            } else {
                *reinterpret_cast<uint4*>(&sKV.k[c][d]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 3. QK^T via WMMA (Q in VGPRs, K in LDS) + online softmax -> sP
        if (wave_q0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = wave_q0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;

                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;

                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * 16 + local_row][lane_r] = (_Float16)p0;
                sP[wave * 16 + local_row][16 + lane_r] = (_Float16)p1;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        // 4. Coalesced uint4 load of V[j0..j0+BC, 0..head_dim] + register unpack transpose into sKV.vt
        for (int vidx = tid; vidx < total_vecs; vidx += 128) {
            const int c = vidx / vec_per_row;
            const int d = (vidx % vec_per_row) << 3;
            const int vj = j0 + c;
            grim_attn_half8 hv;
            if (vj < hi) {
                hv = *reinterpret_cast<const grim_attn_half8*>(
                    &v16[(long long)kv_head * head_dim + (long long)vj * kv_stride + d]);
            } else {
                hv = {
                    (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                    (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
                };
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                sKV.vt[d + u][c] = hv[u];
            }
        }
        __syncthreads();

        // 5. PV via WMMA
        if (wave_q0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * 16 + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize and store output
    if (wave_q0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = wave_q0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}

// RDNA4 (gfx1200/gfx1201) FlashAttention-2 WMMA prefill kernel for Q8_1 KV arenas.
// Same v2 WMMA body (Q in VGPRs, 23.0 KB LDS -> >= 2 WGs/CU), decoding 36-byte Q8_1
// blocks ([half d, half s, int8_t qs[32]]) directly into F16 LDS tiles sKV.k / sKV.vt.
extern "C" __global__ void grim_qkv_attention_wmma_q81(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    constexpr int BR = 64;
    constexpr int BC = 32;
    const int h = blockIdx.y;
    const int i0 = blockIdx.x * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int n_q8_blocks = head_dim >> 5; // head_dim / 32 (8 for hd=256)
    const int head_bytes = n_q8_blocks * 36;
    const long long row_bytes = (long long)num_kv_heads * head_bytes;
    const int d_tiles = head_dim >> 4;

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[BR][36];

    // 1. Load Q into VGPRs once
    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + wave * 16 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int total_blocks = BC * n_q8_blocks; // 32 * 8 = 256 blocks per tile
    const int wave_q0 = i0 + wave * 16;
    const int wave_max_abs_i = cache_offset + wave_q0 + 15;

    for (int j0 = 0; j0 < hi; j0 += BC) {
        // 2. Cooperative decode of Q8_1 K[j0..j0+BC] -> F16 sKV.k (4 waves x 32 lanes = 1 block per wave iter)
        for (int bidx = wave; bidx < total_blocks; bidx += 4) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int kj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (kj < hi) {
                const unsigned char* bp = k_arena + (long long)kj * row_bytes + (long long)kv_head * head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.k[c][blk * 32 + lane] = val;
        }
        __syncthreads();

        // 3. QK^T via WMMA + online softmax -> sP
        if (wave_q0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = wave_q0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;

                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;

                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * 16 + local_row][lane_r] = (_Float16)p0;
                sP[wave * 16 + local_row][16 + lane_r] = (_Float16)p1;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        // 4. Cooperative decode of Q8_1 V[j0..j0+BC] -> transposed F16 sKV.vt
        for (int bidx = wave; bidx < total_blocks; bidx += 4) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int vj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (vj < hi) {
                const unsigned char* bp = v_arena + (long long)vj * row_bytes + (long long)kv_head * head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.vt[blk * 32 + lane][c] = val;
        }
        __syncthreads();

        // 5. PV via WMMA
        if (wave_q0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * 16 + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize and store output
    if (wave_q0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = wave_q0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}
#endif

extern "C" __global__ void grim_qkv_attention_dev(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int batch,
    int arena_slot_stride,
    int kv_f16,
    int cap_rows,  // Phase 3 ring capacity in token rows; <= 0 means unlimited
    const float* __restrict__ out_gate,  // T2.3: optional sigmoid-gate source
    int fuse_gate,  // T2.3: 1 folds out *= sigmoid(gate) into the epilogue
    int triangle_sink,
    int triangle_window
) {
    // grid = (seq_len, num_heads, batch); block = (blockDim.x, 1, 1).
    // P3: blockIdx.z is the batch slot — every slot has its own arena region
    // (`slot * arena_slot_stride`) and its own position scalar (`total_dev[slot]`).
    const int slot = blockIdx.z;
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = slot * (seq_len * num_heads * head_dim)
        + (i * num_heads + h) * head_dim;
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;
    const int d = lane_id;
    const bool thread_active = d < head_dim;
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) out[q_offset + d] = nanf("");
        }
        return;
    }
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];
    // Device-driven KV length. `total_dev` holds the per-slot pre-step past
    // count (bumped by grim_bump_i32 AFTER this attention node), and `steps` is
    // the number of rows the preceding kv_append node appended IN EACH SLOT —
    // so the live KV length during this attention is `total_dev[slot] + steps`.
    // `steps` is a graph-safe constant (1 for decode), so replay N times
    // re-derives the right total from the live per-slot total_dev each time.
    int live_rows = total_dev[slot] + steps;
    // Phase 3: under the eviction ring the arena is a fixed capacity and the
    // live tokens are the contiguous prefix [0, min(live_rows, cap_rows)) —
    // sinks plus the newest tokens. Clamping here is the whole read-side
    // change; no gather is needed. cap_rows <= 0 means unlimited.
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    // Decode / multi-step verify: query `i` (`0..seq_len`) is at offset
    // `i - (seq_len - 1)` from the last live row `kv_seq_len - 1`, so causal
    // masking bounds each query `i` to `[0, kv_seq_len - seq_len + i]`.
    const int abs_i = kv_seq_len - seq_len + i;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    // A window lower bound computed from the ABSOLUTE position can exceed the
    // live range once tokens have been evicted; clamp so the range is never
    // inverted (hi < lo).
    const int lo = (window_lo < kv_seq_len) ? window_lo : kv_seq_len;
    const int range_len = hi - lo;
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);
    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;
    const unsigned short* k_head16 = (const unsigned short*)k_tensor;
    const unsigned short* v_head16 = (const unsigned short*)v_tensor;
    const float* __restrict__ k_head = &k_tensor[slot * arena_slot_stride + kv_head * head_dim];
    const float* __restrict__ v_head = &v_tensor[slot * arena_slot_stride + kv_head * head_dim];
    const int kv_stride = num_kv_heads * head_dim;
    float q_reg[8];
    if (thread_active) {
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
        }
    }
    const bool triangle_on = (triangle_sink > 0 || triangle_window > 0);
    const int triangle_lo = (triangle_window > 0) ? (abs_i - triangle_window + 1) : 0;
    for (int j = j_start; j < j_end; ++j) {
        const int kv_idx = lo + j;
        if (triangle_on && kv_idx >= triangle_sink && kv_idx < triangle_lo) continue;
        float score = 0.0f;
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            if (idx < head_dim) {
                float kvv = kv_f16
                    ? fp16_bits_to_float_device(k_head16[(long long)(slot * arena_slot_stride + kv_head * head_dim) + kv_idx * kv_stride + idx])
                    : k_head[kv_idx * kv_stride + idx];
                score += q_reg[c] * kvv;
            }
        }
        // Wave-uniform total score (every lane holds the sum).
        for (int off = wave_size / 2; off > 0; off >>= 1)
            score += __shfl_xor(score, off);
        score *= inv_sqrt_d;
        if (thread_active) {
            if (softcap > 0.0f) {
                score = softcap * tanhf(score / softcap);
            }
            if (has_alibi) score += alibi_slopes[h] * ((float)kv_idx - (float)abs_i);
            float mw = fmaxf(running_max, score);
            float scale_a = expf(running_max - mw);
            float scale_b = expf(score - mw);
            running_sum = running_sum * scale_a + scale_b;
            for (int c = 0; c < 8; ++c) {
                int idx = d + c * wave_size;
                if (idx < head_dim) {
                    float vv = kv_f16
                        ? fp16_bits_to_float_device(v_head16[(long long)(slot * arena_slot_stride + kv_head * head_dim) + kv_idx * kv_stride + idx])
                        : v_head[kv_idx * kv_stride + idx];
                    out_acc[c] = out_acc[c] * scale_a + scale_b * vv;
                }
            }
            running_max = mw;
        }
    }
    // Publish per-wavefront partials: max/sum are wave-uniform (lane 0 stores
    // the wave's scalars); acc is per-lane strided. Empty waves keep
    // running_max = -1e30 and are skipped by the merge (scale 0).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int c = 0; c < 8; ++c) {
        int idx = d + c * wave_size;
        if (idx < head_dim) {
            s_acc[wave_id][idx] = out_acc[c];
        } else if (idx < 256) {
            s_acc[wave_id][idx] = 0.0f;
        }
    }
    __syncthreads();
    if (wave_id != 0) return;

    // Wave-0 merge of per-wave scalars (same pattern as grim_qkv_attention).
    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        sum_final = sum_final * expf(m_final - m_new) + uw * expf(mw - m_new);
        m_final = m_new;
    }
    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    // Each lane reconstructs its strided slice of the normalized attention row.
    float attn_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        attn_reg[c] = 0.0f;
        int idx = d + c * wave_size;
        if (idx < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][idx] * expf(s_max[w] - m_final);
            }
            attn_reg[c] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            if (idx < head_dim) {
                float val = attn_reg[c];
                if (fuse_gate != 0) {
                    // T2.3: the attention-output gate, `out *= sigmoid(gate)`,
                    // folded here. The gate's flat layout equals the output's
                    // (both [batch, seq_len*num_heads, head_dim] flat).
                    val *= 1.0f / (1.0f + expf(-out_gate[q_offset + idx]));
                }
                out[q_offset + idx] = val;
            }
        }
    } else {
        // WI-F2 fused O-projection epilogue: each wave-0 lane owns a strided
        // slice of head_dim; per output column the lane partial is
        // butterfly-reduced and lane 0 atomically accumulates into the
        // (host-zeroed) fused output row. `out` here is [seq_len, o_dim].
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            for (int c = 0; c < 8; ++c) {
                int idx = d + c * wave_size;
                if (idx < head_dim) {
                    partial += attn_reg[c] * o_proj_w[(h * head_dim + idx) * o_dim + oc];
                }
            }
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[slot * (seq_len * o_dim) + i * o_dim + oc], partial);
            }
        }
    }
}


// int8-KV device-total variant of `grim_qkv_attention_dev` (Phase 2):
// identical math and capture semantics, K/V rows read as biased-u8
// codes with f32 per-(slot,row,kv_head) scales. No f16/f32 legs.
extern "C" __global__ void grim_qkv_attention_dev_i8(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int batch,
    int arena_slot_stride,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    int scale_slot_stride,
    int cap_rows   // Phase 3 ring capacity in token rows; <= 0 means unlimited
) {
    // grid = (seq_len, num_heads, batch); block = (blockDim.x, 1, 1).
    // P3: blockIdx.z is the batch slot — every slot has its own arena region
    // (`slot * arena_slot_stride`) and its own position scalar (`total_dev[slot]`).
    const int slot = blockIdx.z;
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = slot * (seq_len * num_heads * head_dim)
        + (i * num_heads + h) * head_dim;
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;
    const int d = lane_id;
    const bool thread_active = d < head_dim;
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) out[q_offset + d] = nanf("");
        }
        return;
    }
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];
    // Device-driven KV length. `total_dev` holds the per-slot pre-step past
    // count (bumped by grim_bump_i32 AFTER this attention node), and `steps` is
    // the number of rows the preceding kv_append node appended IN EACH SLOT —
    // so the live KV length during this attention is `total_dev[slot] + steps`.
    // `steps` is a graph-safe constant (1 for decode), so replay N times
    // re-derives the right total from the live per-slot total_dev each time.
    int live_rows = total_dev[slot] + steps;
    // Phase 3: under the eviction ring the arena is a fixed capacity and the
    // live tokens are the contiguous prefix [0, min(live_rows, cap_rows)) —
    // sinks plus the newest tokens. Clamping here is the whole read-side
    // change; no gather is needed. cap_rows <= 0 means unlimited.
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    // Decode / multi-step verify: query `i` (`0..seq_len`) is at offset
    // `i - (seq_len - 1)` from the last live row `kv_seq_len - 1`, so causal
    // masking bounds each query `i` to `[0, kv_seq_len - seq_len + i]`.
    const int abs_i = kv_seq_len - seq_len + i;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    // A window lower bound computed from the ABSOLUTE position can exceed the
    // live range once tokens have been evicted; clamp so the range is never
    // inverted (hi < lo).
    const int lo = (window_lo < kv_seq_len) ? window_lo : kv_seq_len;
    const int range_len = hi - lo;
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);
    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;
    // int8-KV variant (Phase 2): codes are biased-u8 (same element layout
    // as f32 rows, 1 B/elem); scales are f32 per (slot, row, kv_head).
    const unsigned char* __restrict__ k_u8 = (const unsigned char*)k_tensor;
    const unsigned char* __restrict__ v_u8 = (const unsigned char*)v_tensor;
    const int kv_stride = num_kv_heads * head_dim;
    float q_reg[8];
    if (thread_active) {
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
        }
    }
    for (int j = j_start; j < j_end; ++j) {
        const int kv_idx = lo + j;
        float score = 0.0f;
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            if (idx < head_dim) {
                float kvv = ((float)((int)k_u8[(long long)slot * arena_slot_stride + (long long)kv_idx * kv_stride + (long long)kv_head * head_dim + idx] - 128) / 127.0f)
                    * k_scales[(long long)slot * scale_slot_stride + (long long)kv_idx * num_kv_heads + kv_head];
                score += q_reg[c] * kvv;
            }
        }
        // Wave-uniform total score (every lane holds the sum).
        for (int off = wave_size / 2; off > 0; off >>= 1)
            score += __shfl_xor(score, off);
        score *= inv_sqrt_d;
        if (thread_active) {
            if (softcap > 0.0f) {
                score = softcap * tanhf(score / softcap);
            }
            if (has_alibi) score += alibi_slopes[h] * ((float)kv_idx - (float)abs_i);
            float mw = fmaxf(running_max, score);
            float scale_a = expf(running_max - mw);
            float scale_b = expf(score - mw);
            running_sum = running_sum * scale_a + scale_b;
            for (int c = 0; c < 8; ++c) {
                int idx = d + c * wave_size;
                if (idx < head_dim) {
                    float vv = ((float)((int)v_u8[(long long)slot * arena_slot_stride + (long long)kv_idx * kv_stride + (long long)kv_head * head_dim + idx] - 128) / 127.0f)
                        * v_scales[(long long)slot * scale_slot_stride + (long long)kv_idx * num_kv_heads + kv_head];
                    out_acc[c] = out_acc[c] * scale_a + scale_b * vv;
                }
            }
            running_max = mw;
        }
    }
    // Publish per-wavefront partials: max/sum are wave-uniform (lane 0 stores
    // the wave's scalars); acc is per-lane strided. Empty waves keep
    // running_max = -1e30 and are skipped by the merge (scale 0).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int c = 0; c < 8; ++c) {
        int idx = d + c * wave_size;
        if (idx < head_dim) {
            s_acc[wave_id][idx] = out_acc[c];
        } else if (idx < 256) {
            s_acc[wave_id][idx] = 0.0f;
        }
    }
    __syncthreads();
    if (wave_id != 0) return;

    // Wave-0 merge of per-wave scalars (same pattern as grim_qkv_attention).
    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        sum_final = sum_final * expf(m_final - m_new) + uw * expf(mw - m_new);
        m_final = m_new;
    }
    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    // Each lane reconstructs its strided slice of the normalized attention row.
    float attn_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        attn_reg[c] = 0.0f;
        int idx = d + c * wave_size;
        if (idx < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][idx] * expf(s_max[w] - m_final);
            }
            attn_reg[c] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            if (idx < head_dim) out[q_offset + idx] = attn_reg[c];
        }
    } else {
        // WI-F2 fused O-projection epilogue: each wave-0 lane owns a strided
        // slice of head_dim; per output column the lane partial is
        // butterfly-reduced and lane 0 atomically accumulates into the
        // (host-zeroed) fused output row. `out` here is [seq_len, o_dim].
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            for (int c = 0; c < 8; ++c) {
                int idx = d + c * wave_size;
                if (idx < head_dim) {
                    partial += attn_reg[c] * o_proj_w[(h * head_dim + idx) * o_dim + oc];
                }
            }
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[slot * (seq_len * o_dim) + i * o_dim + oc], partial);
            }
        }
    }
    // Publish the attention log-normalizer inputs for the tiered-cache merge.
    // Buffer layout is [batch, num_heads] (one row per decode step).
    if (out_max != nullptr) out_max[slot * num_heads + h] = m_final;
    if (out_sum != nullptr) out_sum[slot * num_heads + h] = sum_final;
}

// int4-KV device-total variant of `grim_qkv_attention_dev` (Phase 4):
// 2 codes/byte, biased +7, (code-7)/7*scale; half-width rows.
extern "C" __global__ void grim_qkv_attention_dev_i4(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int batch,
    int arena_slot_stride,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    int scale_slot_stride,
    int cap_rows   // Phase 3 ring capacity in token rows; <= 0 means unlimited
) {
    // grid = (seq_len, num_heads, batch); block = (blockDim.x, 1, 1).
    // P3: blockIdx.z is the batch slot — every slot has its own arena region
    // (`slot * arena_slot_stride`) and its own position scalar (`total_dev[slot]`).
    const int slot = blockIdx.z;
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = slot * (seq_len * num_heads * head_dim)
        + (i * num_heads + h) * head_dim;
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;
    const int d = lane_id;
    const bool thread_active = d < head_dim;
    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) out[q_offset + d] = nanf("");
        }
        return;
    }
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];
    // Device-driven KV length. `total_dev` holds the per-slot pre-step past
    // count (bumped by grim_bump_i32 AFTER this attention node), and `steps` is
    // the number of rows the preceding kv_append node appended IN EACH SLOT —
    // so the live KV length during this attention is `total_dev[slot] + steps`.
    // `steps` is a graph-safe constant (1 for decode), so replay N times
    // re-derives the right total from the live per-slot total_dev each time.
    int live_rows = total_dev[slot] + steps;
    // Phase 3: under the eviction ring the arena is a fixed capacity and the
    // live tokens are the contiguous prefix [0, min(live_rows, cap_rows)) —
    // sinks plus the newest tokens. Clamping here is the whole read-side
    // change; no gather is needed. cap_rows <= 0 means unlimited.
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    // Decode / multi-step verify: query `i` (`0..seq_len`) is at offset
    // `i - (seq_len - 1)` from the last live row `kv_seq_len - 1`, so causal
    // masking bounds each query `i` to `[0, kv_seq_len - seq_len + i]`.
    const int abs_i = kv_seq_len - seq_len + i;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    // A window lower bound computed from the ABSOLUTE position can exceed the
    // live range once tokens have been evicted; clamp so the range is never
    // inverted (hi < lo).
    const int lo = (window_lo < kv_seq_len) ? window_lo : kv_seq_len;
    const int range_len = hi - lo;
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);
    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;
    // int8-KV variant (Phase 2): codes are biased-u8 (same element layout
    // as f32 rows, 1 B/elem); scales are f32 per (slot, row, kv_head).
    const unsigned char* __restrict__ k_u8 = (const unsigned char*)k_tensor;
    const unsigned char* __restrict__ v_u8 = (const unsigned char*)v_tensor;
    const int kv_byte_stride = num_kv_heads * (head_dim / 2);
    float q_reg[8];
    if (thread_active) {
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
        }
    }
    for (int j = j_start; j < j_end; ++j) {
        const int kv_idx = lo + j;
        float score = 0.0f;
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            if (idx < head_dim) {
                unsigned char _kp = k_u8[(long long)slot * arena_slot_stride + (long long)kv_idx * kv_byte_stride + (long long)kv_head * (head_dim / 2) + (idx >> 1)];
                int _kc = (idx & 1) ? ((_kp >> 4) & 0x0f) : (_kp & 0x0f);
                float kvv = ((float)(_kc - 7) / 7.0f)
                    * k_scales[(long long)slot * scale_slot_stride + (long long)kv_idx * num_kv_heads + kv_head];
                score += q_reg[c] * kvv;
            }
        }
        // Wave-uniform total score (every lane holds the sum).
        for (int off = wave_size / 2; off > 0; off >>= 1)
            score += __shfl_xor(score, off);
        score *= inv_sqrt_d;
        if (thread_active) {
            if (softcap > 0.0f) {
                score = softcap * tanhf(score / softcap);
            }
            if (has_alibi) score += alibi_slopes[h] * ((float)kv_idx - (float)abs_i);
            float mw = fmaxf(running_max, score);
            float scale_a = expf(running_max - mw);
            float scale_b = expf(score - mw);
            running_sum = running_sum * scale_a + scale_b;
            for (int c = 0; c < 8; ++c) {
                int idx = d + c * wave_size;
                if (idx < head_dim) {
                    unsigned char _vp = v_u8[(long long)slot * arena_slot_stride + (long long)kv_idx * kv_byte_stride + (long long)kv_head * (head_dim / 2) + (idx >> 1)];
                    int _vc = (idx & 1) ? ((_vp >> 4) & 0x0f) : (_vp & 0x0f);
                    float vv = ((float)(_vc - 7) / 7.0f)
                        * v_scales[(long long)slot * scale_slot_stride + (long long)kv_idx * num_kv_heads + kv_head];
                    out_acc[c] = out_acc[c] * scale_a + scale_b * vv;
                }
            }
            running_max = mw;
        }
    }
    // Publish per-wavefront partials: max/sum are wave-uniform (lane 0 stores
    // the wave's scalars); acc is per-lane strided. Empty waves keep
    // running_max = -1e30 and are skipped by the merge (scale 0).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int c = 0; c < 8; ++c) {
        int idx = d + c * wave_size;
        if (idx < head_dim) {
            s_acc[wave_id][idx] = out_acc[c];
        } else if (idx < 256) {
            s_acc[wave_id][idx] = 0.0f;
        }
    }
    __syncthreads();
    if (wave_id != 0) return;

    // Wave-0 merge of per-wave scalars (same pattern as grim_qkv_attention).
    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        sum_final = sum_final * expf(m_final - m_new) + uw * expf(mw - m_new);
        m_final = m_new;
    }
    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    // Each lane reconstructs its strided slice of the normalized attention row.
    float attn_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        attn_reg[c] = 0.0f;
        int idx = d + c * wave_size;
        if (idx < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][idx] * expf(s_max[w] - m_final);
            }
            attn_reg[c] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int c = 0; c < 8; ++c) {
            int idx = d + c * wave_size;
            if (idx < head_dim) out[q_offset + idx] = attn_reg[c];
        }
    } else {
        // WI-F2 fused O-projection epilogue: each wave-0 lane owns a strided
        // slice of head_dim; per output column the lane partial is
        // butterfly-reduced and lane 0 atomically accumulates into the
        // (host-zeroed) fused output row. `out` here is [seq_len, o_dim].
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            for (int c = 0; c < 8; ++c) {
                int idx = d + c * wave_size;
                if (idx < head_dim) {
                    partial += attn_reg[c] * o_proj_w[(h * head_dim + idx) * o_dim + oc];
                }
            }
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[slot * (seq_len * o_dim) + i * o_dim + oc], partial);
            }
        }
    }
}

// ── WhiteCrow (u4 group-128) dequant helper ────────────────────────────────
//
// Shared by BOTH WhiteCrow kernels below (graph `..._dev_whitecrow` and
// eager `grim_qkv_attention_whitecrow`), so it MUST precede them in this
// single translation unit — a definition after the first caller compiles to
// "use of undeclared identifier" under hiprtc.
//
// Dequantize one value from a WhiteCrow head vector.
//   base: byte address of the (row, kv_head) head's FIRST block
//   gi:   group index within the head (0..head_dim/128)
//   pos:  value position within the group (0..127)
// Block layout (mirrors host `grim_quant::dequant_whitecrow`):
//   64 B LE u4 nibbles, 2 B LE bf16 scale, 1 B u8 zero.
//   dq = scale * (nibble - zero), bf16 widened to f32 by top-16-bits shift.
__device__ inline float grim_dequant_whitecrow(
    const unsigned char* __restrict__ base,
    int gi,
    int pos) {
    const unsigned char* blk = base + (long long)gi * 67;
    unsigned char packed = blk[pos >> 1];
    int nib = (pos & 1) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
    unsigned int lo = (unsigned int)blk[64];
    unsigned int hi = (unsigned int)blk[65];
    float sc = __uint_as_float((lo | (hi << 8)) << 16);
    float z = (float)blk[66];
    return sc * ((float)nib - z);
}

// ── WhiteCrow (u4 group-128) GRAPH-form attention ─────────────────────────
//
// Graph-capture sibling of `grim_qkv_attention_whitecrow`, structured like
// `grim_qkv_attention_dev_i4`: device-driven KV length (`total_dev[slot] +
// steps`), per-slot arenas (`slot * arena_slot_stride`, in BYTES), Phase-3
// eviction ring (`cap_rows`), and the decode single-query-at-last-live-row
// range. Differences vs the i4 graph kernel:
//   * K/V are interleaved 67-byte WhiteCrow blocks (64 B LE u4 nibbles +
//     2 B LE bf16 scale + 1 B u8 zero) — the scale is INLINE, so there are
//     NO k_scales/v_scales/scale_slot_stride parameters at all.
//   * decode via `grim_dequant_whitecrow` (same helper as the eager kernel,
//     so eager and graph forms of WhiteCrow decode IDENTICALLY).
//   * softcap uses tanhf (the eager family's correct Gemma-2 cap), not the
//     graph family's softplus — softplus is identity for positive logits and
//     caps nothing; keeping tanhf here means both WhiteCrow forms agree.
// head_dim must be a multiple of 128 (groups align to head vectors) and
// <= 256; anything else writes NaN (caught by the launcher check).
// SPEED-DOT4: Graph-capturable device Q8_1 KV attention kernel.
// Evaluates QK via cooperative dot4 (v_dot4_i32_iu8 / sudot4) directly against
// 36-byte Q8_1 blocks with ring eviction and slot stride support.
extern "C" __global__ void grim_qkv_attention_dev_q81(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int batch,
    int arena_slot_stride,
    int cap_rows
) {
    const int slot = blockIdx.z;
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = slot * (seq_len * num_heads * head_dim)
        + (i * num_heads + h) * head_dim;

    const int lane_id = threadIdx.x % 32;
    const int wave_id = threadIdx.x / 32;
    const int num_waves = blockDim.x / 32;

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int num_blocks = head_dim / 32;
    // Q stays in full f32 (the reference keeps Q in f16; the int8 arena
    // path — which matches the reference token-for-token — also keeps Q
    // in f32). Quantizing Q to int8 per block (the previous sudot4 form)
    // injected a per-block error the reference does not have and flipped
    // near-tie tokens (Gate D token 3, gap 0.59).
    float q_reg[8];
    if (lane_id < head_dim) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
        }
    }

    int live_rows = total_dev[slot] + steps;
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    const int abs_i = kv_seq_len - seq_len + i;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = (window_lo < kv_seq_len) ? window_lo : kv_seq_len;
    const int range_len = hi - lo;
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const int blk_stride = 36;
    const int row_stride = num_kv_heads * num_blocks * blk_stride;
    const long long slot_base = (long long)slot * arena_slot_stride;

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        // Bounds guard: abs_i has no lower clamp, so when kv_seq_len < seq_len
        // (or window/lo math goes negative) the split range can produce j
        // outside the arena. Skipping is correct: such rows are fully masked.
        if (j < 0 || j >= kv_seq_len) continue;
        float lane_contrib = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            if (idx < head_dim) {
                const unsigned char* k_blk = k_tensor + slot_base + (long long)j * row_stride
                    + ((long long)kv_head * num_blocks + (idx >> 5)) * blk_stride;
                __half khalf;
                __builtin_memcpy(&khalf, k_blk, sizeof(khalf));
                float kd = __half2float(khalf);
                signed char kcode = ((const signed char*)(k_blk + 4))[idx & 31];
                lane_contrib += q_reg[c] * ((float)kcode * kd);
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lane_contrib += __shfl_xor(lane_contrib, off);
        }
        float score = lane_contrib * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) score += alibi_slopes[h] * ((float)j - (float)abs_i);

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;

        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * 32;
            if (d < head_dim) {
                int blk = d / 32;
                int e = d % 32;
                const unsigned char* v_blk = v_tensor + slot_base + (long long)j * row_stride + ((long long)kv_head * num_blocks + blk) * blk_stride;
                __half vhalf;
                __builtin_memcpy(&vhalf, v_blk, sizeof(vhalf));
                float vd = __half2float(vhalf);
                signed char code = ((const signed char*)(v_blk + 4))[e];
                float v_val = (float)code * vd;

                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_val;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            float acc_final = 0.0f;
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            out[q_offset + d] = acc_final * inv_sum;
        }
    }

    if (lane_id == 0) {
        if (out_max != nullptr) out_max[slot * (seq_len * num_heads) + i * num_heads + h] = m_final;
        if (out_sum != nullptr) out_sum[slot * (seq_len * num_heads) + i * num_heads + h] = sum_final;
    }
}

// Dequantize a Q8_1 KV arena row into f16 [kv_seq_len, num_kv_heads, head_dim]
// so the query-tiled attention (which reads f16 K/V) can serve long-context
// Q8_1 KV without re-reading the arena once per query. Same 36-byte block
// layout as the GEMV: half d, half s, 32 int8 codes; the value is d * code.
extern "C" __global__ void __launch_bounds__(256) grim_q81_kv_dequant_f16(
    const unsigned char* __restrict__ src,
    __half* __restrict__ dst,
    int num_kv_heads,
    int head_dim,
    int kv_seq_len,
    int slot,
    int arena_slot_stride)
{
    const int h = blockIdx.x % num_kv_heads;
    const int j = blockIdx.x / num_kv_heads;
    if (j >= kv_seq_len) return;
    const int idx = threadIdx.x;
    if (idx >= head_dim) return;
    const int num_blocks = head_dim >> 5;
    const int row_stride = num_kv_heads * num_blocks * 36;
    const unsigned char* blk = src + (long long)slot * arena_slot_stride
        + (long long)j * row_stride
        + ((long long)h * num_blocks + (idx >> 5)) * 36;
    __half d;
    __builtin_memcpy(&d, blk, sizeof(d));
    const signed char c = ((const signed char*)(blk + 4))[idx & 31];
    dst[((long long)j * num_kv_heads + h) * head_dim + idx] = __float2half(__half2float(d) * (float)c);
}

extern "C" __global__ void grim_qkv_attention_dev_q81_splitk(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int arena_slot_stride,
    int cap_rows,
    int split_k
) {
    const int split_idx = blockIdx.x;
    const int h = blockIdx.y;
    const int row = blockIdx.z;
    const int seq_len = gridDim.z;
    if (split_idx >= split_k || h >= num_heads || row >= seq_len) return;
    const int total_h = seq_len * num_heads;
    const int flat_h = row * num_heads + h;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = flat_h * head_dim;

    const int lane_id = threadIdx.x % 32;
    const int wave_id = threadIdx.x / 32;
    const int num_waves = blockDim.x / 32;

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int num_blocks = head_dim / 32;
    float q_reg[8];
    if (lane_id < head_dim) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
        }
    }

    int live_rows = total_dev[0] + steps;
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    const int abs_i = kv_seq_len - seq_len + row;
    const int hi = (abs_i < 0) ? 0 : ((abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len);
    const int lo = (window_lo < 0) ? 0 : ((window_lo < kv_seq_len) ? window_lo : kv_seq_len);
    const int range_len = (hi > lo) ? (hi - lo) : 0;

    const int total_waves = split_k * num_waves;
    const int global_wave = split_idx * num_waves + wave_id;
    const int base = range_len / total_waves;
    const int rem  = range_len % total_waves;
    int j_start = global_wave * base + (global_wave < rem ? global_wave : rem);
    int j_end   = j_start + base + (global_wave < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const int blk_stride = 36;
    const int row_stride = num_kv_heads * num_blocks * blk_stride;

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        // Bounds guard: abs_i has no lower clamp, so when kv_seq_len < seq_len
        // (or window/lo math goes negative) the split range can produce j
        // outside the arena. Skipping is correct: such rows are fully masked.
        if (j < 0 || j >= kv_seq_len) continue;
        float lane_contrib = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            if (idx < head_dim) {
                const unsigned char* k_blk = k_tensor + (long long)j * row_stride
                    + ((long long)kv_head * num_blocks + (idx >> 5)) * blk_stride;
                __half khalf;
                __builtin_memcpy(&khalf, k_blk, sizeof(khalf));
                float kd = __half2float(khalf);
                signed char kcode = ((const signed char*)(k_blk + 4))[idx & 31];
                lane_contrib += q_reg[c] * ((float)kcode * kd);
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lane_contrib += __shfl_xor(lane_contrib, off);
        }
        float score = lane_contrib * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) score += alibi_slopes[h] * ((float)j - (float)abs_i);

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;

        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * 32;
            if (d < head_dim) {
                int blk = d / 32;
                int e = d % 32;
                const unsigned char* v_blk = v_tensor + (long long)j * row_stride + ((long long)kv_head * num_blocks + blk) * blk_stride;
                __half vhalf;
                __builtin_memcpy(&vhalf, v_blk, sizeof(vhalf));
                float vd = __half2float(vhalf);
                signed char code = ((const signed char*)(v_blk + 4))[e];
                float v_val = (float)code * vd;

                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_val;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const int p_idx = split_idx * total_h + flat_h;
    const int p_off = p_idx * head_dim;
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * 32;
        if (d < head_dim) {
            float acc_final = 0.0f;
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            partial_out[p_off + d] = acc_final;
        }
    }

    if (lane_id == 0) {
        partial_max[p_idx] = m_final;
        partial_sum[p_idx] = sum_final;
    }
}

extern "C" __global__ void grim_qkv_attention_splitk_combine(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int head_dim,
    int split_k
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= num_heads || d >= head_dim) return;

    float m_final = partial_max[h];
    float sum_final = partial_sum[h];
    for (int s = 1; s < split_k; ++s) {
        const float ms = partial_max[s * num_heads + h];
        const float us = partial_sum[s * num_heads + h];
        const float m_new = fmaxf(m_final, ms);
        sum_final = sum_final * expf(m_final - m_new) + us * expf(ms - m_new);
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
    float acc_final = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float ms = partial_max[s * num_heads + h];
        const float p_val = partial_out[(s * num_heads + h) * head_dim + d];
        acc_final += p_val * expf(ms - m_final);
    }
    out[h * head_dim + d] = acc_final * inv_sum;

    if (d == 0) {
        if (out_max != nullptr) out_max[h] = m_final;
        if (out_sum != nullptr) out_sum[h] = sum_final;
    }
}

// GQA-shared, many-split, uint4-vectorized F16 decode attention kernel (head_dim == 256).
// 1 WG per (split_id, kv_head) = 128 threads (4 Wave32 waves).
// Streams K and V ONCE from HBM into 4 KB LDS (4 tokens/tile via uint4 loads) and serves
// all q_per_kv (<= 6) query heads x seq_len (<= 3) MTP rows simultaneously.
extern "C" __global__ void grim_qkv_attention_dev_f16_gqa_splitk(
    const float* __restrict__ q,
    const __half* __restrict__ k_tensor,
    const __half* __restrict__ v_tensor,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int split_k
) {
    constexpr int HD = 256;
    constexpr int JT = 4;
    constexpr int MAX_Q_PER_WAVE = 3; // exact for q_per_kv=6, seq_len<=2 (12/4=3) -> 48 VGPRs, zero spill; raising to 5 regressed M=1/M=2 (measured 2026-12-08)

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const int total = *total_dev + steps;
    const int kv_stride = num_kv_heads * HD;
    const int total_h = seq_len * num_heads;

    const int base = total / split_k;
    const int rem = total % split_k;
    const int j_start = split_id * base + (split_id < rem ? split_id : rem);
    const int j_end = j_start + base + (split_id < rem ? 1 : 0);

    // Load this wave's assigned query rows into registers (compile-time unrolled so LLVM keeps 100% in VGPRs)
    float qreg[MAX_Q_PER_WAVE][8];
    float acc[MAX_Q_PER_WAVE][8];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int q_hi[MAX_Q_PER_WAVE];
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            q_hi[m] = total - (seq_len - 1 - qr);
            const float* q_row = q + ((long long)qr * num_heads + h) * HD;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                qreg[m][c] = q_row[lane + c * 32];
                acc[m][c] = 0.0f;
            }
        } else {
            q_hi[m] = -1;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                qreg[m][c] = 0.0f;
                acc[m][c] = 0.0f;
            }
        }
    }

    __shared__ __half sK[JT][HD];
    __shared__ __half sV[JT][HD];
    const int ld_t = tid >> 5;       // 0..3 token in tile
    const int ld_v = (tid & 31) * 8; // 0..248 half offset (uint4 = 8 halfs = 16 B)

    for (int j0 = j_start; j0 < j_end; j0 += JT) {
        const int j = j0 + ld_t;
        if (j < j_end) {
            const long long off = (long long)j * kv_stride + (long long)kv_head * HD + ld_v;
            *reinterpret_cast<uint4*>(&sK[ld_t][ld_v]) = *reinterpret_cast<const uint4*>(&k_tensor[off]);
            *reinterpret_cast<uint4*>(&sV[ld_t][ld_v]) = *reinterpret_cast<const uint4*>(&v_tensor[off]);
        }
        __syncthreads();

        const int jt_cnt = (j0 + JT <= j_end) ? JT : (j_end - j0);
        for (int t = 0; t < jt_cnt; ++t) {
            float kv_k[8], kv_v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                kv_k[c] = __half2float(sK[t][lane + c * 32]);
                kv_v[c] = __half2float(sV[t][lane + c * 32]);
            }
            const int cur_j = j0 + t;
            #pragma unroll
            for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                if (cur_j >= q_hi[m]) continue;
                float score = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) score += qreg[m][c] * kv_k[c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) score += __shfl_xor(score, off);
                score *= inv_sqrt_d;
                const float m_new = fmaxf(rmax[m], score);
                const float sa = expf(rmax[m] - m_new);
                const float sb = expf(score - m_new);
                rmax[m] = m_new;
                rsum[m] = rsum[m] * sa + sb;
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc[m][c] = acc[m][c] * sa + sb * kv_v[c];
            }
        }
        __syncthreads();
    }

    // Write partials in grim_qkv_attention_splitk_combine layout
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int out_h = qr * num_heads + h;
        const int p_idx = split_id * total_h + out_h;
        if (lane == 0) {
            partial_max[p_idx] = rmax[m];
            partial_sum[p_idx] = rsum[m];
        }
        float* po = partial_out + (long long)p_idx * HD;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            po[lane + c * 32] = acc[m][c];
        }
    }
}

// GQA-shared, many-split, uint4-vectorized Q8_1 decode attention kernel (head_dim == 256).
// Each Q8_1 block = 36 bytes [half d, half s, int8_t qs[32]]; 8 blocks = 288 B per head.
// 4 tokens = 1,152 B = 72 uint4 loads for K + 72 uint4 loads for V into 2.3 KB LDS.
extern "C" __global__ void grim_qkv_attention_dev_q81_gqa_splitk(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int split_k
) {
    constexpr int HD = 256;
    constexpr int HEAD_BYTES = 288; // (256 / 32) * 36
    constexpr int JT = 4;
    constexpr int MAX_Q_PER_WAVE = 3; // 24 slots over 8 waves: one CTA covers q_per_kv=6 up to seq_len=4. Raising to 5 regressed M=1/M=2 (measured 2026-12-08); the wave count does not change per-thread registers.

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const int total = *total_dev + steps;
    const long long row_bytes = (long long)num_kv_heads * HEAD_BYTES;
    const int total_h = seq_len * num_heads;


    float qreg[MAX_Q_PER_WAVE][8];
    float acc[MAX_Q_PER_WAVE][8];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int js[MAX_Q_PER_WAVE];
    int je[MAX_Q_PER_WAVE];
    int j_lo = total;
    int j_hi = 0;
    int q_hi[MAX_Q_PER_WAVE];
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (8 * MAX_Q_PER_WAVE) + wave + m * 8;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            q_hi[m] = total - (seq_len - 1 - qr);
            {
                const int b_r = q_hi[m] / split_k;
                const int r_r = q_hi[m] % split_k;
                js[m] = split_id * b_r + (split_id < r_r ? split_id : r_r);
                je[m] = js[m] + b_r + (split_id < r_r ? 1 : 0);
                if (js[m] < j_lo) j_lo = js[m];
                if (je[m] > j_hi) j_hi = je[m];
            }
            const float* q_row = q + ((long long)qr * num_heads + h) * HD;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                qreg[m][c] = q_row[c * 32 + lane];
                acc[m][c] = 0.0f;
            }
        } else {
            q_hi[m] = -1;
            js[m] = 0;
            je[m] = 0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                qreg[m][c] = 0.0f;
                acc[m][c] = 0.0f;
            }
        }
    }

    __shared__ alignas(16) unsigned char sK[JT][HEAD_BYTES];
    __shared__ alignas(16) unsigned char sV[JT][HEAD_BYTES];
    // 288 B = 18 uint4 per token; 4 tokens = 72 uint4 total
    const int ld_t = tid / 18;
    const int ld_b = (tid % 18) * 16;

    for (int j0 = j_lo; j0 < j_hi; j0 += JT) {
        if (tid < 72) {
            const int j = j0 + ld_t;
            if (j < j_hi) {
                const long long off = (long long)j * row_bytes + (long long)kv_head * HEAD_BYTES + ld_b;
                *reinterpret_cast<uint4*>(&sK[ld_t][ld_b]) = *reinterpret_cast<const uint4*>(&k_arena[off]);
                *reinterpret_cast<uint4*>(&sV[ld_t][ld_b]) = *reinterpret_cast<const uint4*>(&v_arena[off]);
            }
        }
        __syncthreads();

        const int jt_cnt = (j0 + JT <= j_hi) ? JT : (j_hi - j0);
        for (int t = 0; t < jt_cnt; ++t) {
            float kv_k[8], kv_v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const unsigned char* kb = &sK[t][c * 36];
                const unsigned char* vb = &sV[t][c * 36];
                const float dk = __half2float(*reinterpret_cast<const __half*>(kb));
                const float dv = __half2float(*reinterpret_cast<const __half*>(vb));
                kv_k[c] = dk * (float)(reinterpret_cast<const signed char*>(kb + 4)[lane]);
                kv_v[c] = dv * (float)(reinterpret_cast<const signed char*>(vb + 4)[lane]);
            }
            const int cur_j = j0 + t;
            #pragma unroll
            for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                if (cur_j < js[m] || cur_j >= je[m]) continue;
                float score = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) score += qreg[m][c] * kv_k[c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) score += __shfl_xor(score, off);
                score *= inv_sqrt_d;
                const float m_new = fmaxf(rmax[m], score);
                const float sa = expf(rmax[m] - m_new);
                const float sb = expf(score - m_new);
                rmax[m] = m_new;
                rsum[m] = rsum[m] * sa + sb;
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc[m][c] = acc[m][c] * sa + sb * kv_v[c];
            }
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (8 * MAX_Q_PER_WAVE) + wave + m * 8;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int out_h = qr * num_heads + h;
        const int p_idx = split_id * total_h + out_h;
        if (lane == 0) {
            partial_max[p_idx] = rmax[m];
            partial_sum[p_idx] = rsum[m];
        }
        float* po = partial_out + (long long)p_idx * HD;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            po[c * 32 + lane] = acc[m][c];
        }
    }
}

// T2.4: the split-K arrival counter. One i32 in device globals, zero at module
// load, so it needs no per-call allocation. Every split block increments it
// after publishing its partials; the block that sees the launch's last
// increment performs the deterministic combine and resets it to 0. Invariant
// at every launch boundary: the counter is 0 (asserted by the tests through
// the `diag` output). A dirty counter can only come from a launch that never
// completed; it is detected post-hoc (grim_splitk_desync) and can make one
// early combine, so it is cleared by the next clean launch, never silently
// ignored. The counter is per-module and assumes one split-K launch in flight
// (decode replays on one stream).
__device__ int grim_splitk_arrivals = 0;

// T2.4: post-hoc detections of a dirty arrival counter (a block saw more than
// one launch's worth of increments), reported through the `diag` output.
// Normal operation leaves it at 0 after every launch.
__device__ int grim_splitk_desync = 0;

extern "C" __global__ void grim_qkv_attention_dev_f16_splitk(
    const float* __restrict__ q,
    const __half* __restrict__ k_tensor,
    const __half* __restrict__ v_tensor,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int cap_rows,
    int split_k,
    int* __restrict__ diag   // nullable: winner publishes [arrivals after reset, desyncs]
) {
    const int split_idx = blockIdx.x;
    const int h = blockIdx.y;
    const int row = blockIdx.z;
    if (split_idx >= split_k || h >= num_heads || row >= seq_len) return;

    const int total_h = seq_len * num_heads;
    const int flat_h = row * num_heads + h;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = flat_h * head_dim;

    const int lane_id = threadIdx.x % 32;
    const int wave_id = threadIdx.x / 32;
    const int num_waves = blockDim.x / 32;

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    float q_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int idx = lane_id + c * 32;
        q_reg[c] = (idx < head_dim) ? q[q_offset + idx] : 0.0f;
    }

    int live_rows = total_dev[0] + steps;
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    const int abs_i = kv_seq_len - seq_len + row;
    const int hi = (abs_i < 0) ? 0 : ((abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len);
    const int lo = (window_lo < 0) ? 0 : ((window_lo < kv_seq_len) ? window_lo : kv_seq_len);
    const int range_len = (hi > lo) ? (hi - lo) : 0;

    const int total_waves = split_k * num_waves;
    const int global_wave = split_idx * num_waves + wave_id;
    const int base = range_len / total_waves;
    const int rem  = range_len % total_waves;
    const int j_start = lo + global_wave * base + (global_wave < rem ? global_wave : rem);
    const int j_end   = j_start + base + (global_wave < rem ? 1 : 0);

    float m_i = -1e30f;
    float sum_i = 0.0f;
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;

    const float alibi_slope = (has_alibi && alibi_slopes != nullptr) ? alibi_slopes[h] : 0.0f;

    for (int j = j_start; j < j_end; ++j) {
        const size_t kv_off = ((size_t)j * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;
        const __half* k_ptr = k_tensor + kv_off;
        const __half* v_ptr = v_tensor + kv_off;

        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            if (idx < head_dim) {
                dot += q_reg[c] * __half2float(k_ptr[idx]);
            }
        }
        dot += __shfl_xor(dot, 16, 32);
        dot += __shfl_xor(dot, 8, 32);
        dot += __shfl_xor(dot, 4, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 1, 32);

        float score = dot * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) {
            score += alibi_slope * (float)(j - abs_i);
        }

        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        sum_i = sum_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            if (idx < head_dim) {
                acc[c] = acc[c] * alpha + p * __half2float(v_ptr[idx]);
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = m_i;
        s_sum[wave_id] = sum_i;
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int idx = lane_id + c * 32;
        if (idx < head_dim) {
            s_acc[wave_id][idx] = acc[c];
        }
    }
    __syncthreads();

    if (wave_id == 0) {
        float m_final = s_max[0];
        float sum_final = s_sum[0];
        for (int w = 1; w < num_waves; ++w) {
            const float mw = s_max[w];
            const float sw = s_sum[w];
            const float m_new = fmaxf(m_final, mw);
            sum_final = sum_final * expf(m_final - m_new) + sw * expf(mw - m_new);
            m_final = m_new;
        }
        const int p_idx = split_idx * total_h + flat_h;
        if (lane_id == 0) {
            partial_max[p_idx] = m_final;
            partial_sum[p_idx] = sum_final;
        }
        float* out_dst = partial_out + (size_t)p_idx * (size_t)head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * 32;
            if (idx < head_dim) {
                float acc_final = 0.0f;
                for (int w = 0; w < num_waves; ++w) {
                    acc_final += s_acc[w][idx] * expf(s_max[w] - m_final);
                }
                out_dst[idx] = acc_final;
            }
        }
    }

    // T2.4: every block arrives once its partials are published; the last one
    // combines in ascending split order. `__threadfence` is the release, the
    // fence after the last-arriver test is the acquire.
    __syncthreads();
    __threadfence();
    __shared__ int s_last;
    __shared__ int s_old;
    if (threadIdx.x == 0) {
        const int total_blocks = split_k * num_heads * seq_len;
        const int old = atomicAdd(&grim_splitk_arrivals, 1);
        s_old = old;
        s_last = (old == total_blocks - 1) ? 1 : 0;
        // A dirty counter (a launch that never completed) desyncs the winner
        // test: record it instead of hiding it. The contract is that every
        // launch starts at 0 -- the winner's reset below maintains that.
        if (old > total_blocks - 1) atomicAdd(&grim_splitk_desync, 1);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // The deterministic combine, bit-identical to the separate combine kernel:
    // per (row, head) the running max/sum over s = 1..split_k-1, then the
    // weighted partial sum over s = 0..split_k-1, both in ascending order.
    // split_k <= 64 caches expf(ms - m_final) in LDS; above that the same
    // expression is recomputed inline (identical arithmetic).
    __shared__ float s_w[64];
    for (int fh = 0; fh < total_h; ++fh) {
        float m_final = partial_max[fh];
        float sum_final = partial_sum[fh];
        for (int s = 1; s < split_k; ++s) {
            const float ms = partial_max[s * total_h + fh];
            const float us = partial_sum[s * total_h + fh];
            const float m_new = fmaxf(m_final, ms);
            sum_final = sum_final * expf(m_final - m_new) + us * expf(ms - m_new);
            m_final = m_new;
        }
        const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
        const bool have_w = (split_k <= 64);
        if (have_w) {
            for (int s = threadIdx.x; s < split_k; s += blockDim.x) {
                s_w[s] = expf(partial_max[s * total_h + fh] - m_final);
            }
            __syncthreads();
        }
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float acc_final = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                const float p_val = partial_out[(size_t)(s * total_h + fh) * head_dim + d];
                acc_final += p_val
                    * (have_w ? s_w[s] : expf(partial_max[s * total_h + fh] - m_final));
            }
            out[fh * head_dim + d] = acc_final * inv_sum;
        }
        if (threadIdx.x == 0) {
            if (out_max != nullptr) out_max[fh] = m_final;
            if (out_sum != nullptr) out_sum[fh] = sum_final;
        }
        if (have_w) __syncthreads();
    }
    // Self-reset: the next launch starts at 0 again.
    __threadfence();
    if (threadIdx.x == 0) {
        grim_splitk_arrivals = 0;
        if (diag != nullptr) {
            diag[0] = s_old;                 // winner's observed base
            diag[1] = grim_splitk_desync;    // must be 0 across clean launches
            diag[2] = grim_splitk_arrivals;  // post-reset: must be 0
        }
    }
}

extern "C" __global__ void grim_qkv_attention_dev_whitecrow(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int batch,
    int arena_slot_stride,   // BYTES per slot arena region
    int cap_rows             // ring capacity in token rows; <= 0 = unlimited
) {
    // grid = (seq_len, num_heads, batch); block = (blockDim.x, 1, 1).
    const int slot = blockIdx.z;
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = slot * (seq_len * num_heads * head_dim)
        + (i * num_heads + h) * head_dim;
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    if (head_dim > 256 || head_dim % 128 != 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) out[q_offset + d] = nanf("");
        }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];
    // Device-driven KV length (see grim_qkv_attention_dev_i4): live rows are
    // `total_dev[slot] + steps`, clamped to the eviction ring's capacity —
    // the contiguous prefix [0, min(live, cap_rows)).
    int live_rows = total_dev[slot] + steps;
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    const int abs_i = kv_seq_len - seq_len + i;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = (window_lo < kv_seq_len) ? window_lo : kv_seq_len;
    const int range_len = hi - lo;
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);
    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // WhiteCrow geometry: each (row, kv_head) head vector owns
    // (head_dim/128)*67 bytes at block g = row*nkv*gph + kh*gph + gi.
    // Slot arenas are byte-addressed (`arena_slot_stride` in bytes).
    const int blocks_per_head = head_dim >> 7;
    const int kv_stride_bytes = num_kv_heads * blocks_per_head * 67;
    const long long slot_base = (long long)slot * arena_slot_stride;
    const long long head_off = (long long)kv_head * blocks_per_head * 67;

    // Q·K via the hardware u4 dot (same helper pair as the eager kernel, so
    // eager and graph WhiteCrow agree by construction).
    const GrimWcQLane qlane = grim_whitecrow_quant_q_lane(q, q_offset, head_dim, lane_id);

    for (int j = j_start; j < j_end; ++j) {
        const int kv_idx = lo + j;
        const long long row_base = slot_base + (long long)kv_idx * kv_stride_bytes + head_off;
        // Wave-uniform total score (every lane holds the sum).
        float score = grim_whitecrow_qk_dot(k_tensor + head_off, row_base - head_off,
                                            qlane, lane_id, wave_size)
            * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) score += alibi_slopes[h] * ((float)kv_idx - (float)abs_i);
        const float mw = fmaxf(running_max, score);
        const float scale_a = expf(running_max - mw);
        const float scale_b = expf(score - mw);
        running_sum = running_sum * scale_a + scale_b;
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * wave_size;
            if (idx < head_dim) {
                float vv = grim_dequant_whitecrow(v_tensor + row_base, idx >> 7, idx & 127);
                out_acc[c] = out_acc[c] * scale_a + scale_b * vv;
            }
        }
        running_max = mw;
    }
    // Publish per-wavefront partials (same protocol as dev_i4).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int c = 0; c < 8; ++c) {
        int idx = lane_id + c * wave_size;
        if (idx < head_dim) {
            s_acc[wave_id][idx] = out_acc[c];
        } else if (idx < 256) {
            s_acc[wave_id][idx] = 0.0f;
        }
    }
    __syncthreads();
    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        sum_final = sum_final * expf(m_final - m_new) + uw * expf(mw - m_new);
        m_final = m_new;
    }
    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    float attn_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        attn_reg[c] = 0.0f;
        int idx = lane_id + c * wave_size;
        if (idx < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][idx] * expf(s_max[w] - m_final);
            }
            attn_reg[c] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * wave_size;
            if (idx < head_dim) out[q_offset + idx] = attn_reg[c];
        }
    } else {
        // WI-F2 fused O-projection epilogue (identical to dev_i4).
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            for (int c = 0; c < 8; ++c) {
                int idx = lane_id + c * wave_size;
                if (idx < head_dim) {
                    partial += attn_reg[c] * o_proj_w[(h * head_dim + idx) * o_dim + oc];
                }
            }
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[slot * (seq_len * o_dim) + i * o_dim + oc], partial);
            }
        }
    }
}

// ── Token-parallel (flash-decoding) split of the GRAPH WhiteCrow kernel ────
//
// `grim_qkv_attention_dev_whitecrow` serial-loops the whole live KV range in
// one block per (query, head, slot) — the same bottleneck the paged split
// removed (measured 3-154x there). This pair is the graph-capturable split:
//
//   * FIXED grid (seq_len, num_heads, batch*max_chunks) — nothing shape-
//     dynamic is baked at capture except what the serial kernel already bakes.
//   * The live chunk count is DERIVED ON DEVICE from total_dev[slot]+steps
//     and the ring cap, so replays pick up growing contexts with no recapture.
//   * Blocks whose chunk is beyond the live range STILL write their partial
//     (l=0) — partials are never zeroed between replays, so every slot must
//     be rewritten every replay for the merge to see fresh state.
//
// Partials layout (f32 scratch, per (slot,chunk), sized max_chunks):
//   pm/pl: [slot*max_chunks+chunk][seq_len][num_heads]
//   po:    [slot*max_chunks+chunk][seq_len][num_heads][head_dim]
extern "C" __global__ void grim_qkv_attention_dev_whitecrow_split(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int batch,
    int arena_slot_stride,   // BYTES per slot arena region
    int cap_rows,            // ring capacity in token rows; <= 0 = unlimited
    int chunk_len,           // tokens per chunk (> 0)
    int max_chunks           // fixed grid z extent per slot
) {
    const int slot = blockIdx.z / max_chunks;
    const int chunk = blockIdx.z % max_chunks;
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = slot * (seq_len * num_heads * head_dim)
        + (i * num_heads + h) * head_dim;
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    if (head_dim > 256 || head_dim % 128 != 0) {
        // Mirror the serial kernel's fail-loud shape contract; the split
        // partials would be garbage, so poison them for the merge to see.
        const long long z = (long long)slot * max_chunks + chunk;
        float* pmz = partial_m + (z * seq_len + i) * num_heads + h;
        float* plz = partial_l + (z * seq_len + i) * num_heads + h;
        if (lane_id == 0) { *pmz = nanf(""); *plz = 0.0f; }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    int live_rows = total_dev[slot] + steps;
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    int n_live_chunks = (kv_seq_len + chunk_len - 1) / chunk_len;
    if (n_live_chunks < 1) n_live_chunks = 1;
    const int abs_i = kv_seq_len - seq_len + i;

    const long long z = (long long)slot * max_chunks + chunk;
    float* pmz = partial_m + (z * seq_len + i) * num_heads + h;
    float* plz = partial_l + (z * seq_len + i) * num_heads + h;
    float* poz = partial_o + ((z * seq_len + i) * num_heads + h) * head_dim;

    // Dead chunk (beyond the live range): publish an EMPTY partial. l=0 is
    // the merge's skip marker; po must still be rewritten because the buffer
    // carries the previous replay's values.
    if (chunk >= n_live_chunks) {
        if (lane_id == 0) { *pmz = -1e30f; *plz = 0.0f; }
        for (int c = 0; c < 8; ++c) {
            int d = lane_id + c * wave_size;
            if (d < head_dim) poz[d] = 0.0f;
        }
        return;
    }

    // This chunk's token range [c_lo, c_hi), clipped to the causal window.
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = (window_lo < kv_seq_len) ? window_lo : kv_seq_len;
    int c_lo = chunk * chunk_len;
    int c_hi = c_lo + chunk_len;
    if (c_lo < lo) c_lo = lo;
    if (c_hi > hi) c_hi = hi;
    const int range_len = c_hi > c_lo ? c_hi - c_lo : 0;

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = c_lo + wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const int blocks_per_head = head_dim >> 7;
    const int kv_stride_bytes = num_kv_heads * blocks_per_head * 67;
    const long long slot_base = (long long)slot * arena_slot_stride;
    const long long head_off = (long long)kv_head * blocks_per_head * 67;

    const GrimWcQLane qlane = grim_whitecrow_quant_q_lane(q, q_offset, head_dim, lane_id);

    for (int j = j_start; j < j_end; ++j) {
        const int kv_idx = j;
        const long long row_base = slot_base + (long long)kv_idx * kv_stride_bytes + head_off;
        float score = grim_whitecrow_qk_dot(k_tensor + head_off, row_base - head_off,
                                            qlane, lane_id, wave_size)
            * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) score += alibi_slopes[h] * ((float)kv_idx - (float)abs_i);
        const float mw = fmaxf(running_max, score);
        const float scale_a = expf(running_max - mw);
        const float scale_b = expf(score - mw);
        running_sum = running_sum * scale_a + scale_b;
        for (int c = 0; c < 8; ++c) {
            int idx = lane_id + c * wave_size;
            if (idx < head_dim) {
                float vv = grim_dequant_whitecrow(v_tensor + row_base, idx >> 7, idx & 127);
                out_acc[c] = out_acc[c] * scale_a + scale_b * vv;
            }
        }
        running_max = mw;
    }

    // Cross-wave merge within the block (same protocol as the serial kernel).
    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int c = 0; c < 8; ++c) {
        int idx = lane_id + c * wave_size;
        if (idx < head_dim) {
            s_acc[wave_id][idx] = out_acc[c];
        } else if (idx < 256) {
            s_acc[wave_id][idx] = 0.0f;
        }
    }
    __syncthreads();
    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        sum_final = sum_final * expf(m_final - m_new) + uw * expf(mw - m_new);
        m_final = m_new;
    }

    // Reconstruct the UNNORMALIZED wave-0 accumulator, then absorb the other
    // waves with their LSE scales (identical algebra to the serial kernel's
    // attn_reg reconstruction, minus the final normalization — the merge
    // kernel owns that).
    float part[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        part[c] = 0.0f;
        int idx = lane_id + c * wave_size;
        if (idx < head_dim) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                part[c] += s_acc[w][idx] * expf(s_max[w] - m_final);
            }
        }
    }
    if (lane_id == 0) { *pmz = m_final; *plz = sum_final; }
    for (int c = 0; c < 8; ++c) {
        int idx = lane_id + c * wave_size;
        if (idx < head_dim) {
            poz[idx] = part[c];
        }
    }
}

// LSE merge of the split partials: grid (seq_len, num_heads, batch). The
// live chunk count is derived on device from total_dev[slot]+steps and the
// ring cap, exactly as in the split kernel, so the pair stays consistent
// across replays with no host involvement. The tail (out, fuse_o epilogue)
// mirrors `grim_qkv_attention_dev_whitecrow` exactly — including its
// behavior of NEVER writing out_max/out_sum (those params are dropped here;
// the buffers they name are sized [num_heads] and the serial kernel leaves
// them untouched too).
extern "C" __global__ void grim_qkv_attention_dev_whitecrow_merge(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    float* __restrict__ out,
    int num_heads,
    int head_dim,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    int batch,
    int cap_rows,
    int chunk_len,
    int max_chunks
) {
    const int slot = blockIdx.z;
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;
    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int lane_id = tid % wave_size;

    int live_rows = total_dev[slot] + steps;
    const int kv_seq_len = (cap_rows > 0 && live_rows > cap_rows) ? cap_rows : live_rows;
    int n_live_chunks = (kv_seq_len + chunk_len - 1) / chunk_len;
    if (n_live_chunks < 1) n_live_chunks = 1;

    const int q_offset = slot * (seq_len * num_heads * head_dim)
        + (i * num_heads + h) * head_dim;

    float m_final = -1e30f;
    for (int c = 0; c < n_live_chunks; ++c) {
        const long long z = (long long)slot * max_chunks + c;
        const float* pmc = partial_m + (z * seq_len + i) * num_heads + h;
        const float* plc = partial_l + (z * seq_len + i) * num_heads + h;
        if (*plc > 0.0f && *pmc > m_final) m_final = *pmc;
    }
    float sum_final = 0.0f;
    float part[8];
    #pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) part[c8] = 0.0f;
    for (int c = 0; c < n_live_chunks; ++c) {
        const long long z = (long long)slot * max_chunks + c;
        const float* pmc = partial_m + (z * seq_len + i) * num_heads + h;
        const float* plc = partial_l + (z * seq_len + i) * num_heads + h;
        const float m = *pmc;
        const float l = *plc;
        if (l <= 0.0f) continue;
        const float scale = expf(m - m_final);
        sum_final += l * scale;
        const float* poc = partial_o + ((z * seq_len + i) * num_heads + h) * head_dim;
        #pragma unroll
        for (int c8 = 0; c8 < 8; ++c8) {
            int d = lane_id + c8 * wave_size;
            if (d < head_dim) {
                part[c8] += poc[d] * scale;
            }
        }
    }
    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    float attn_reg[8];
    #pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) attn_reg[c8] = part[c8] * inv_sum;

    if (fuse_o == 0) {
        for (int c8 = 0; c8 < 8; ++c8) {
            int d = lane_id + c8 * wave_size;
            if (d < head_dim) out[q_offset + d] = attn_reg[c8];
        }
    } else {
        // WI-F2 fused O-projection epilogue (identical to the serial kernel).
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            for (int c8 = 0; c8 < 8; ++c8) {
                int d = lane_id + c8 * wave_size;
                if (d < head_dim) {
                    partial += attn_reg[c8] * o_proj_w[(h * head_dim + d) * o_dim + oc];
                }
            }
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[slot * (seq_len * o_dim) + i * o_dim + oc], partial);
            }
        }
    }
}

// D1: clamp a per-layer KV total to the eviction ring's capacity. The eager
// path resets `current_pos` to the retained count at the boundary (the host
// CurDKV pass), which keeps the ring's absolute row sequence at
// 0,1,..,cap-1,cap,cap,.. — the graph reproduces that with this node right
// after the bump. `cap <= 0` (no ring) is the identity.
extern "C" __global__ void grim_kv_clamp_total(
    int* __restrict__ total_dev,
    int cap
) {
    if (cap <= 0) return;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (total_dev[slot] > cap) total_dev[slot] = cap;
}

// P3: per-slot position bump. Grid (batch,1,1)/(1,1,1) — thread b bumps
// `past_dev[b] += steps`. batch=1 callers launch grid (1,1,1): slot 0.
extern "C" __global__ void grim_bump_i32(
    int* __restrict__ past_dev,
    int steps
) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    past_dev[slot] += steps;
}

// T2.1: one node for the decode position advance. Per batch slot it bumps the
// shared rope position, bumps this layer's KV total, and clamps the total to
// the eviction ring's capacity — the exact work of the former
// bump/bump/clamp triple, which cost three launches (two when the ring is
// unlimited). `cap <= 0` (no ring) leaves the total unclamped.
extern "C" __global__ void grim_advance_pos_kv(
    int* __restrict__ pos_dev,
    int* __restrict__ total_dev,
    int steps,
    int cap
) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    pos_dev[slot] += steps;
    int t = total_dev[slot] + steps;
    if (cap > 0 && t > cap) t = cap;
    total_dev[slot] = t;
}

// T2.2: Q8_0 x Q8_1 dot4 GEMV whose epilogue scatters the fused
// Q|gate|K|V projection row into its four destination buffers. The dot
// product is the v2 GEMV's, unchanged (same 4-column batches, same 32-lane
// reduction tree), so every element is bit-identical to the staged path's.

#define GRIM_QKV_Q8_BLOCK   32
#define GRIM_QKV_Q8_0_BYTES 34
#define GRIM_QKV_Q8_1_BYTES 36

__device__ __forceinline__ int grim_qkv_sdot4(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return (int)((char)(a & 0xff)) * ((int)(char)(b & 0xff))
         + (int)((char)((a >> 8) & 0xff)) * ((int)(char)((b >> 8) & 0xff))
         + (int)((char)((a >> 16) & 0xff)) * ((int)(char)((b >> 16) & 0xff))
         + (int)((char)((a >> 24) & 0xff)) * ((int)(char)((b >> 24) & 0xff))
         + c;
#endif
}

typedef int __attribute__((aligned(2))) grim_qkv_i32_a2;

// One output row `row` of the fused projection: columns [0, n_q) are the
// Q|gate projection (Q in the first half, gate in the second), then n_k K
// columns, then the V columns. Each column goes straight to its buffer at
// row (dst_row + row) -- no staging row, no slice copies, no Q|gate split.
extern "C" __global__ void __launch_bounds__(32) grim_dot4_q80_q81_gemv_qkv4(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q80,
    float* __restrict__ C_q,
    float* __restrict__ C_gate,
    float* __restrict__ C_k,
    float* __restrict__ C_v,
    int M, int N, int K, int n_q, int n_k, int dst_row)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= M || col_base >= N) return;

    const int n_q_blocks = K / GRIM_QKV_Q8_BLOCK;
    const unsigned char* a_row = A_q81 + (long long)row * n_q_blocks * GRIM_QKV_Q8_1_BYTES;
    const long long col_stride = (long long)n_q_blocks * GRIM_QKV_Q8_0_BYTES;
    const unsigned char* b0 = B_q80 + (long long)col_base * col_stride;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_q_blocks; blk += 32) {
        const unsigned char* a_blk = a_row + (long long)blk * GRIM_QKV_Q8_1_BYTES;
        const float d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
        int a4_reg[8];
        __builtin_memcpy(a4_reg, a_blk + 4, 32);

        unsigned short db_v[4];
        int b_v[4][8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * GRIM_QKV_Q8_0_BYTES;
                db_v[j] = ((const unsigned short*)b_blk)[0];
                const grim_qkv_i32_a2* bw = (const grim_qkv_i32_a2*)(b_blk + 2);
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = bw[p];
                }
            } else {
                db_v[j] = 0u;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    b_v[j][p] = 0;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d_b = fp16_to_float_device(db_v[j]);
            int iacc = 0;
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                iacc = grim_qkv_sdot4(a4_reg[p], b_v[j][p], iacc);
            }
            facc[j] += d_a * (d_b * (float)iacc);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }

    if (lane == 0) {
        const int half = n_q >> 1;
        const int n_v = N - n_q - n_k;
        const long long dst = (long long)(dst_row + row);
        #pragma unroll
        for (int j = 0; j < active_cols; j++) {
            const int c = col_base + j;
            const float val = facc[j];
            if (c < half) {
                C_q[dst * half + c] = val;
            } else if (c < n_q) {
                C_gate[dst * half + (c - half)] = val;
            } else if (c < n_q + n_k) {
                C_k[dst * n_k + (c - n_q)] = val;
            } else {
                C_v[dst * n_v + (c - n_q - n_k)] = val;
            }
        }
    }
}

// ScytheRing: write one 64-byte task descriptor into ring slot `slot_idx`
// entirely on-device. Replaces host-pack + H2D so the enqueue is HIP-graph
// capturable. Thread 0 writes the packed fields; the slot array is pre-zeroed
// at alloc so status=PENDING and trailing bytes need no explicit clear.
// Layout (native-endian, matches pack_gemm_descriptor):
//   [0..4)  opcode  [4..8)  m  [8..12)  n  [12..16)  k
//   [16..24) input_ptr  [24..32) weight_ptr  [32..40) output_ptr  [40..48) peer_ptr
extern "C" __global__ void grim_scythe_write_slot(
    unsigned char* __restrict__ slots_base,
    unsigned int slot_idx,
    unsigned int opcode,
    unsigned int m,
    unsigned int n,
    unsigned int k,
    unsigned long long input_ptr,
    unsigned long long weight_ptr,
    unsigned long long output_ptr,
    unsigned long long peer_ptr
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned char* slot = slots_base + (unsigned long long)slot_idx * 64ull;
        *(unsigned int*)(slot + 0)  = opcode;
        *(unsigned int*)(slot + 4)  = m;
        *(unsigned int*)(slot + 8)  = n;
        *(unsigned int*)(slot + 12) = k;
        *(unsigned long long*)(slot + 16) = input_ptr;
        *(unsigned long long*)(slot + 24) = weight_ptr;
        *(unsigned long long*)(slot + 32) = output_ptr;
        *(unsigned long long*)(slot + 40) = peer_ptr;
        *(unsigned int*)(slot + 48) = 0u; // ST_PENDING
        __threadfence();
    }
}

// Event-Tensor on-device successor enqueue (Task M5 Step 3):
// Dynamically binds a device-resident MoETaskDescriptor with computed routing pointers
// and writes the ScytheRing slot and advances head on-device without host round-trip.
extern "C" __global__ void grim_scythe_enqueue_dynamic_moe(
    unsigned char* __restrict__ slots_base,
    unsigned int capacity,
    unsigned int* __restrict__ head_dev,
    unsigned char* __restrict__ desc_staging, // device memory holding MoETaskDescriptor
    unsigned int hidden,
    unsigned int inter,
    unsigned int num_tokens,
    unsigned int block_size,
    unsigned int num_experts,
    unsigned int top_k,
    unsigned int quant_mode,
    float routed_scaling_factor,
    unsigned long long gate_w_ptr,
    unsigned long long up_w_ptr,
    unsigned long long down_w_ptr,
    unsigned long long token_ids_ptr,
    unsigned long long expert_ids_ptr,
    unsigned long long weights_ptr,
    unsigned long long input_ptr,
    unsigned long long output_ptr
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        // 1. Fill the device-side MoETaskDescriptor (96 bytes)
        *(unsigned int*)(desc_staging + 0)  = hidden;
        *(unsigned int*)(desc_staging + 4)  = inter;
        *(unsigned int*)(desc_staging + 8)  = num_tokens;
        *(unsigned int*)(desc_staging + 12) = block_size;
        *(unsigned int*)(desc_staging + 16) = num_experts;
        *(unsigned int*)(desc_staging + 20) = top_k;
        *(unsigned int*)(desc_staging + 24) = quant_mode;
        *(float*)(desc_staging + 28)        = routed_scaling_factor;
        *(unsigned long long*)(desc_staging + 32) = gate_w_ptr;
        *(unsigned long long*)(desc_staging + 40) = up_w_ptr;
        *(unsigned long long*)(desc_staging + 48) = down_w_ptr;
        *(unsigned long long*)(desc_staging + 56) = token_ids_ptr;
        *(unsigned long long*)(desc_staging + 64) = expert_ids_ptr;
        *(unsigned long long*)(desc_staging + 72) = weights_ptr;

        // 2. Atomically claim slot via head_dev
        unsigned int head = atomicAdd(head_dev, 1u);
        unsigned int slot_idx = head & (capacity - 1u);

        // 3. Write task descriptor into ring slot
        unsigned char* slot = slots_base + (unsigned long long)slot_idx * 64ull;
        *(unsigned int*)(slot + 0)  = 6u; // OP_MOE
        *(unsigned int*)(slot + 4)  = num_tokens;
        *(unsigned int*)(slot + 8)  = num_experts;
        *(unsigned int*)(slot + 12) = top_k;
        *(unsigned long long*)(slot + 16) = input_ptr;
        *(unsigned long long*)(slot + 24) = (unsigned long long)desc_staging;
        *(unsigned long long*)(slot + 32) = output_ptr;
        *(unsigned long long*)(slot + 40) = 0ull;
        *(unsigned int*)(slot + 48) = 0u; // ST_PENDING
        __threadfence();
    }
}

// ScytheRing: publish the head counter on-device. Writes a single u32 to
// head_dev so the persistent dispatch wave sees the new task count. On-device
// (graph-capturable) instead of the legacy pinned-staging + H2D publish.
extern "C" __global__ void grim_scythe_publish_head(
    unsigned int* __restrict__ head_dev,
    unsigned int head_value
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *head_dev = head_value;
        // FENCE, and it is load-bearing.
        //
        // The head counter is read by the ring's wave, which runs on ANOTHER
        // stream — often another CU. A global store without a fence can stay in
        // the publisher's L1, and the wave's read (a device-scope atomic, which
        // bypasses L1) then sees the OLD head and finds no work: the node is
        // silently never drained.
        //
        // The host-side synchronisation that used to follow this launch was
        // masking it (a stream sync flushes the publisher's caches). With the
        // publish no longer synchronised, the fence IS the ordering.
        __threadfence();
    }
}

// Phase 2 (eager int8 append): quantize explicit f32 rows to biased-u8 codes
// + f32 per-head scales at explicit destination offsets (host-computed, like
// `copy_slice_range`). One block per (row, kv_head) head-vector; block 256.
extern "C" __global__ void grim_kv_quantize_rows_i8(
    const float* __restrict__ src,
    int src_off,
    unsigned char* __restrict__ codes,
    int codes_off,
    float* __restrict__ scales,
    int scales_off,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim) {
    const int vec = blockIdx.x;  // one head-vector per block
    const int tid = threadIdx.x;
    const int vecs = n_rows * nkv_heads;
    if (vec >= vecs) return;
    const int row = vec / nkv_heads;
    const int kh = vec - row * nkv_heads;
    const long long src_base = (long long)src_off + (long long)row * kv_stride + (long long)kh * head_dim;
    const long long dst_base = (long long)codes_off + (long long)row * kv_stride + (long long)kh * head_dim;
    const long long sc_idx = (long long)scales_off + (long long)row * nkv_heads + kh;
    const int wave_size = warpSize;
    const int num_waves = blockDim.x / wave_size;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    float v = (tid < head_dim) ? src[src_base + tid] : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = wave_size >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, off));
    __shared__ float s_max[8];
    __shared__ float s_scale;
    if (lane_id == 0) s_max[wave_id] = amax;
    __syncthreads();
    float mx = (tid < num_waves) ? s_max[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off));
    float scale = 1.0f;
    if (tid == 0) {
        // Legacy int8 convention (matches `grim_kv_dequant_attention`): the
        // stored scale is the vector maxabs and codes are fractions of it,
        // dequant = (code-128)/127*scale. NOT the step size.
        scale = (mx > 1e-30f) ? mx : 1.0f;
        scales[sc_idx] = scale;
        s_scale = scale;
    }
    __syncthreads();
    scale = s_scale;
    if (tid < head_dim) {
        // Reciprocal of the BROADCAST winning scale (not the thread's
        // partial mx): every code in the vector shares one denominator.
        // Codes are fractions of maxabs: q = round(v/scale*127).
        float inv = (scale > 1e-30f) ? (127.0f / scale) : 0.0f;
        int q = (int)__builtin_roundf(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        codes[dst_base + tid] = (unsigned char)(q + 128);
    }
}

// SPEED-DOT4: Q8_1 KV row quantizer. Packs 32-value chunks into 36-byte Q8_1 blocks [d fp16][sum fp16][32 x int8].
extern "C" __global__ void grim_kv_quantize_rows_q81(
    const float* __restrict__ src,
    int src_off,
    unsigned char* __restrict__ dst,
    int dst_off,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim) {
    const int vec = blockIdx.x;
    const int tid = threadIdx.x;
    const int vecs = n_rows * nkv_heads;
    if (vec >= vecs) return;
    const int row = vec / nkv_heads;
    const int kh = vec - row * nkv_heads;

    const int num_blocks = head_dim / 32;
    const int row_bytes = nkv_heads * num_blocks * 36;
    const long long src_base = (long long)src_off + (long long)row * kv_stride + (long long)kh * head_dim;
    const long long dst_base = (long long)dst_off + (long long)row * row_bytes + (long long)kh * num_blocks * 36;

    // Each block of 32 elements is handled by one warp or sub-warp
    // tid in [0..head_dim-1]
    const int blk = tid / 32;
    const int e = tid % 32;
    if (blk >= num_blocks) return;

    float v = src[src_base + blk * 32 + e];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor(amax, off);
        if (other > amax) amax = other;
    }
    float d = (amax / 127.0f > 1e-30f) ? (amax / 127.0f) : 1e-30f;
    unsigned char* out_blk = dst + dst_base + blk * 36;
    if (e == 0) {
        __half dhalf = __float2half(d);
        __builtin_memcpy(out_blk, &dhalf, sizeof(dhalf));
        __half zero = __float2half(0.0f);
        __builtin_memcpy(out_blk + 2, &zero, sizeof(zero));
    }
    int q = __float2int_rn(v / d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    out_blk[4 + e] = (unsigned char)((signed char)q);
}

// Capture-safe Q8_1 K row quantizer: the destination row comes from DEVICE
// scalars (`scalars[1]` = cache_offset), because a captured kernel's arguments
// are frozen at capture time. Same 36-byte block encode as the eager kernel.
extern "C" __global__ void grim_kv_quantize_rows_q81_devidx(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    const int* __restrict__ scalars,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim) {
    const int vec = blockIdx.x;
    const int tid = threadIdx.x;
    const int vecs = n_rows * nkv_heads;
    if (vec >= vecs) return;
    const int row = vec / nkv_heads;
    const int kh = vec - row * nkv_heads;
    const int num_blocks = head_dim / 32;
    const int row_bytes = nkv_heads * num_blocks * 36;
    const int dst_row = scalars[1];
    const long long src_base = (long long)row * kv_stride + (long long)kh * head_dim;
    const long long dst_base = (long long)(dst_row + row) * row_bytes
                             + (long long)kh * num_blocks * 36;

    const int blk = tid / 32;
    const int e = tid % 32;
    if (blk >= num_blocks) return;

    float v = src[src_base + blk * 32 + e];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor(amax, off);
        if (other > amax) amax = other;
    }
    float d = (amax / 127.0f > 1e-30f) ? (amax / 127.0f) : 1e-30f;
    unsigned char* out_blk = dst + dst_base + blk * 36;
    if (e == 0) {
        __half dhalf = __float2half(d);
        __builtin_memcpy(out_blk, &dhalf, sizeof(dhalf));
        __half zero = __float2half(0.0f);
        __builtin_memcpy(out_blk + 2, &zero, sizeof(zero));
    }
    int q = __float2int_rn(v / d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    out_blk[4 + e] = (unsigned char)((signed char)q);
}
// and 6-byte-span packing as grim_kv_append_k6, one warp per 32 values.
extern "C" __global__ void grim_kv_quantize_rows_k6(
    const float* __restrict__ src,
    int src_off,
    unsigned char* __restrict__ dst,
    int dst_off,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim) {
    const int vec = blockIdx.x;
    const int tid = threadIdx.x;
    const int vecs = n_rows * nkv_heads;
    if (vec >= vecs) return;
    const int row = vec / nkv_heads;
    const int kh = vec - row * nkv_heads;

    const int num_blocks = head_dim / 32;
    const int row_bytes = nkv_heads * num_blocks * 28;
    const long long src_base = (long long)src_off + (long long)row * kv_stride + (long long)kh * head_dim;
    const long long dst_base = (long long)dst_off + (long long)row * row_bytes + (long long)kh * num_blocks * 28;

    const int blk = tid / 32;
    const int e = tid % 32;
    if (blk >= num_blocks) return;

    float v = src[src_base + blk * 32 + e];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor(amax, off);
        if (other > amax) amax = other;
    }
    float d = (amax / 32.0f > 1e-30f) ? (amax / 32.0f) : 1e-30f;
    unsigned char* out_blk = dst + dst_base + blk * 28;
    if (e == 0) {
        __half dhalf = __float2half(d);
        __builtin_memcpy(out_blk, &dhalf, sizeof(dhalf));
        __half zero = __float2half(0.0f);
        __builtin_memcpy(out_blk + 2, &zero, sizeof(zero));
    }
    int q = __float2int_rn(v / d);
    q = q < -32 ? -32 : (q > 31 ? 31 : q);
    unsigned long long acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned int c = (unsigned int)__shfl(q, 8 * (e & 3) + i) & 0x3Fu;
        if (e < 4) acc |= ((unsigned long long)c) << (6 * i);
    }
    if (e < 4) {
        unsigned char* o6 = out_blk + 4 + 6 * e;
        #pragma unroll
        for (int i = 0; i < 6; ++i) o6[i] = (unsigned char)((acc >> (8 * i)) & 0xFFu);
    }
}

// Phase 3 (eager int4 append): quantize explicit f32 rows to packed u4 nibbles
// (2 values per byte, low nibble first, biased by +7) + f32 per-head scales.
// One block per (row, kv_head) head-vector; block 256.
extern "C" __global__ void grim_kv_quantize_rows_i4(
    const float* __restrict__ src,
    int src_off,
    unsigned char* __restrict__ codes,
    int codes_off,
    float* __restrict__ scales,
    int scales_off,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim) {
    const int vec = blockIdx.x;
    const int tid = threadIdx.x;
    const int vecs = n_rows * nkv_heads;
    if (vec >= vecs) return;
    const int row = vec / nkv_heads;
    const int kh = vec - row * nkv_heads;
    const long long src_base = (long long)src_off + (long long)row * kv_stride + (long long)kh * head_dim;
    // codes row stride in bytes is kv_stride / 2. Head offset is kh * head_dim / 2.
    const long long dst_base = (long long)codes_off + (long long)row * (kv_stride / 2) + (long long)kh * (head_dim / 2);
    const long long sc_idx = (long long)scales_off + (long long)row * nkv_heads + kh;
    const int wave_size = warpSize;
    const int num_waves = blockDim.x / wave_size;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;

    float v = (tid < head_dim) ? src[src_base + tid] : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = wave_size >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, off));
    __shared__ float s_max[8];
    __shared__ float s_scale;
    if (lane_id == 0) s_max[wave_id] = amax;
    __syncthreads();
    float mx = (tid < num_waves) ? s_max[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off));
    float scale = 1.0f;
    if (tid == 0) {
        scale = (mx > 1e-30f) ? mx : 1.0f;
        scales[sc_idx] = scale;
        s_scale = scale;
    }
    __syncthreads();
    scale = s_scale;

    // Quantize to [-7, +7] -> [0, 14]
    int q = 7;
    if (tid < head_dim) {
        float inv = (scale > 1e-30f) ? (7.0f / scale) : 0.0f;
        int val = (int)__builtin_roundf(v * inv);
        val = val < -7 ? -7 : (val > 7 ? 7 : val);
        q = val + 7;
    }

    // Pack adjacent pairs (even/odd lane) into single bytes
    // Only even lanes write to codes buffer
    int q_odd = __shfl_xor_sync(0xffffffffffffffffULL, q, 1);
    if ((tid & 1) == 0 && tid < head_dim) {
        unsigned char packed = (unsigned char)((q & 0x0f) | ((q_odd & 0x0f) << 4));
        codes[dst_base + (tid >> 1)] = packed;
    }
}

// ── WhiteCrow (u4 group-128 OSTQuant) dense-arena quantizer ────────────────
//
// Mirrors `grim_quant::quant_whitecrow` EXACTLY (including its truncating
// bf16 conversion) so the device bytes are bit-identical to the host encoder:
// one 67-byte block per 128-value group of a head vector — 64 B u4 nibbles
// (low nibble first) + 2 B little-endian bf16 scale + 1 B u8 zero — decoded as
// `scale * (nibble - zero)`. Requires `head_dim % 128 == 0` so groups align to
// head-vector starts (the production Qwen head_dim = 128 case: one group per
// head). No f32 scale sidecar: the scale/zero ride inline.
extern "C" __global__ void grim_kv_quantize_rows_whitecrow(
    const float* __restrict__ src,
    int src_off,
    unsigned char* __restrict__ dst,   // interleaved 67-byte blocks
    int dst_off,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim) {
    const int g = blockIdx.x;                 // group index over the appended block
    const int groups_per_head = head_dim >> 7; // head_dim / 128
    if (groups_per_head <= 0) return;
    const int total_groups = n_rows * nkv_heads * groups_per_head;
    if (g >= total_groups) return;
    const int vec = g / groups_per_head;       // (row, kv_head) head vector
    const int gi  = g - vec * groups_per_head; // which group within the head
    const int row = vec / nkv_heads;
    const int kh  = vec - row * nkv_heads;
    const long long src_base = (long long)src_off + (long long)row * kv_stride
                             + (long long)kh * head_dim + (long long)gi * 128;
    const long long dst_base = (long long)dst_off + (long long)g * 67;
    const int tid = threadIdx.x;               // 0..127, one per value

    float v = src[src_base + tid];

    // Block-wide min/max reduction over the 128 values.
    __shared__ float s_min[128];
    __shared__ float s_max[128];
    s_min[tid] = v;
    s_max[tid] = v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + off]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        }
        __syncthreads();
    }
    float mn = s_min[0];
    float mx = s_max[0];

    // Affine grid: scale = (max-min)/15 (bf16-rounded, truncating to match the
    // host `to_bf16`), zero = round(-min/scale) clamped to [0,15].
    float d = fmaxf((mx - mn) / 15.0f, 1e-30f);
    unsigned int dbits = __float_as_uint(d);
    unsigned short sc16 = (unsigned short)(dbits >> 16);
    float d_bf16 = __uint_as_float(((unsigned int)sc16) << 16);
    float zero_f = __builtin_roundf(-mn / d_bf16);
    zero_f = fminf(fmaxf(zero_f, 0.0f), 15.0f);
    unsigned char zero = (unsigned char)zero_f;

    // Each value -> a nibble in [0,15].
    int nib = (int)__builtin_roundf(v / d_bf16) + (int)zero;
    nib = nib < 0 ? 0 : (nib > 15 ? 15 : nib);

    // Pack adjacent even/odd lanes into one byte (low nibble first), staged in
    // shared memory so the writer can be ordered before the OR.
    __shared__ unsigned char s_codes[64];
    if ((tid & 1) == 0) {
        s_codes[tid >> 1] = (unsigned char)(nib & 0x0F);
    }
    __syncthreads();
    if ((tid & 1) == 1) {
        s_codes[tid >> 1] |= (unsigned char)((nib & 0x0F) << 4);
    }
    __syncthreads();

    // Emit 64 code bytes + 2 scale bytes (LE bf16) + 1 zero byte.
    if (tid < 64) {
        dst[dst_base + tid] = s_codes[tid];
    } else if (tid == 64) {
        dst[dst_base + 64] = (unsigned char)(sc16 & 0xFF);
        dst[dst_base + 65] = (unsigned char)(sc16 >> 8);
        dst[dst_base + 66] = zero;
    }
}

// ── WhiteCrow (u4 group-128) dense-arena attention ─────────────────────────
//
// Eager sibling of `grim_qkv_attention_i4kv`: same wave-parallel softmax and
// the same tanhf softcap, but the K/V sides decode INTERLEAVED 67-byte
// WhiteCrow blocks inline — 64 B LE u4 nibbles + 2 B LE bf16 scale + 1 B u8
// zero point (see `grim_kv_quantize_rows_whitecrow` above) — so there is no
// scale sidecar and no separate codes buffer. Value decode mirrors the host
// `grim_quant::dequant_whitecrow` via `grim_dequant_whitecrow` (defined
// above the graph kernel, which is the first WhiteCrow kernel in this
// translation unit that calls it).
// head_dim must be a multiple of 128 (groups align to head vectors) and
// <= 256; anything else writes NaN and returns (caught by the launcher check
// and visible in any output rather than silently misreading bytes).

extern "C" __global__ void grim_qkv_attention_whitecrow(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;
    const int abs_i = cache_offset + i;

    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    if (head_dim > 256 || head_dim % 128 != 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;
    const int range_len = hi - lo;

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // WhiteCrow row stride: every (row, kv_head) head vector owns
    // (head_dim/128) * 67 bytes, interleaved head-major (block
    // g = row*nkv*gph + kh*gph + gi at byte g*67).
    const int blocks_per_head = head_dim >> 7;
    const long long kv_stride_bytes = (long long)num_kv_heads * blocks_per_head * 67;
    const long long head_bytes = (long long)kv_head * blocks_per_head * 67;
    const unsigned char* __restrict__ k_head = k_tensor + head_bytes;
    const unsigned char* __restrict__ v_head = v_tensor + head_bytes;

    // Q·K via the hardware u4 dot: quantize Q once per (i,h) block, then each
    // token costs one sudot8 per word instead of a per-value dequant FMA.
    const GrimWcQLane qlane = grim_whitecrow_quant_q_lane(q, q_offset, head_dim, lane_id);

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        const long long row_base = (long long)j * kv_stride_bytes;
        float score = grim_whitecrow_qk_dot(k_head, row_base, qlane, lane_id, wave_size)
            * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) {
            score += alibi_slopes[h] * (float)(j - abs_i);
        }

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                float v_dq = grim_dequant_whitecrow(v_head + row_base, d >> 7, d & 127);
                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_dq;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    float attn_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        attn_reg[chunk] = 0.0f;
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            attn_reg[chunk] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = attn_reg[chunk];
            }
        }
    } else {
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            #pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                int d = lane_id + chunk * wave_size;
                if (d < head_dim) {
                    partial += attn_reg[chunk] * o_proj_w[(h * head_dim + d) * o_dim + oc];
                }
            }
            #pragma unroll
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[i * o_dim + oc], partial);
            }
        }
    }

    if (tid == 0) {
        if (out_max != nullptr) {
            out_max[i * num_heads + h] = m_final;
        }
        if (out_sum != nullptr) {
            out_sum[i * num_heads + h] = sum_final;
        }
    }
}

// ── WS-3A (K2V4): asymmetric 2-bit KEY / 4-bit VALUE dense arena ──────────
//
// The int4 kernels hardcode 2 codes/byte and `(code - 7) / 7`. K2V4 needs a
// different width on each side, so the width is a RUNTIME parameter here and
// the packing stride follows from it. `k_bits`/`v_bits` are uniform across the
// launch, so the branches below are not divergence.

// Dequantize one element of a packed signed code row.
//   bits == 2 -> 4 codes/byte, levels [-1, +1] stored biased +1
//   bits == 4 -> 2 codes/byte, levels [-7, +7] stored biased +7
__device__ inline float grim_dequant_iN(
    const unsigned char* __restrict__ base,
    long long row_bytes,
    int d,
    int bits,
    float sc) {
    if (bits == 2) {
        unsigned char packed = base[row_bytes + (d >> 2)];
        int code = (packed >> ((d & 3) * 2)) & 0x03;
        return ((float)(code - 1)) * sc;
    }
    unsigned char packed = base[row_bytes + (d >> 1)];
    int code = (d & 1) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
    return ((float)(code - 7) / 7.0f) * sc;
}

// Bytes per element for a packed signed code of `bits` width.
__device__ inline int grim_bytes_per_elem_iN(int bits) { return bits / 8; }

// WS-3A: 2-bit KEY quantizer. Same per-(row, kv_head) amax scheme as the i4
// quantizer, but 3 used levels (signed [-1, +1], biased +1) packed FOUR codes
// per byte, lowest 2 bits first. head_dim must be a multiple of 4.
extern "C" __global__ void grim_kv_quantize_rows_i2(
    const float* __restrict__ src,
    int src_off,
    unsigned char* __restrict__ codes,
    int codes_off,
    float* __restrict__ scales,
    int scales_off,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim) {
    const int vec = blockIdx.x;
    const int tid = threadIdx.x;
    const int vecs = n_rows * nkv_heads;
    if (vec >= vecs) return;
    const int row = vec / nkv_heads;
    const int kh = vec - row * nkv_heads;
    const long long src_base = (long long)src_off + (long long)row * kv_stride + (long long)kh * head_dim;
    // 2-bit codes: row stride is kv_stride / 4 bytes, head offset kh * head_dim / 4.
    const long long dst_base = (long long)codes_off + (long long)row * (kv_stride / 4) + (long long)kh * (head_dim / 4);
    const long long sc_idx = (long long)scales_off + (long long)row * nkv_heads + kh;
    const int wave_size = warpSize;
    const int num_waves = blockDim.x / wave_size;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;

    float v = (tid < head_dim) ? src[src_base + tid] : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = wave_size >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, off));
    __shared__ float s_max2[8];
    __shared__ float s_scale2;
    if (lane_id == 0) s_max2[wave_id] = amax;
    __syncthreads();
    float mx = (tid < num_waves) ? s_max2[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off));
    float scale = 1.0f;
    if (tid == 0) {
        scale = (mx > 1e-30f) ? mx : 1.0f;
        scales[sc_idx] = scale;
        s_scale2 = scale;
    }
    __syncthreads();
    scale = s_scale2;

    // Quantize to [-1, +1] -> [0, 2]; stored biased +1 so the reader is a plain
    // (code - 1) * scale, the 2-bit analogue of the i4 convention.
    int q = 1;
    if (tid < head_dim) {
        float inv = (scale > 1e-30f) ? (1.0f / scale) : 0.0f;
        int val = (int)__builtin_roundf(v * inv);
        val = val < -1 ? -1 : (val > 1 ? 1 : val);
        q = val + 1;
    }

    // Pack FOUR adjacent lanes into one byte, lowest 2 bits first.
    const unsigned long long m = 0xffffffffffffffffULL;
    int q1 = __shfl_xor_sync(m, q, 1);
    int q2 = __shfl_xor_sync(m, q, 2);
    int q3 = __shfl_xor_sync(m, q1, 2);
    if ((tid & 3) == 0 && tid < head_dim) {
        unsigned char packed = (unsigned char)((q & 0x03) | ((q1 & 0x03) << 2) | ((q2 & 0x03) << 4) | ((q3 & 0x03) << 6));
        codes[dst_base + (tid >> 2)] = packed;
    }
}

// WS-3A: dense-arena attention over a MIXED-WIDTH packed KV row. Same body as
// `grim_qkv_attention_i4kv` with the K side generalized to `k_bits`; with
// k_bits == v_bits == 4 it must reproduce that kernel bit for bit, which is
// what the parity gate pins.
extern "C" __global__ void grim_qkv_attention_ixkv(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_tensor,
    const unsigned char* __restrict__ v_tensor,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    float softcap,
    const float* __restrict__ o_proj_w,
    int o_dim,
    int fuse_o,
    const float* __restrict__ alibi_slopes,
    int has_alibi,
    int k_bits,
    int v_bits
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;
    const int abs_i = cache_offset + i;

    const int tid = threadIdx.x;
    const int wave_size = warpSize;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;
    const int range_len = hi - lo;

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    // Packed storage: the K and V sides may use DIFFERENT widths, so each side
    // carries its own row stride and head offset.
    const int k_elems_per_byte = (k_bits == 2) ? 4 : 2;
    const int v_elems_per_byte = (v_bits == 2) ? 4 : 2;
    const int k_stride_bytes = (num_kv_heads * head_dim) / k_elems_per_byte;
    const int v_stride_bytes = (num_kv_heads * head_dim) / v_elems_per_byte;
    const int k_head_bytes = (kv_head * head_dim) / k_elems_per_byte;
    const int v_head_bytes = (kv_head * head_dim) / v_elems_per_byte;
    const unsigned char* __restrict__ k_bytes = k_tensor + k_head_bytes;
    const unsigned char* __restrict__ v_bytes = v_tensor + v_head_bytes;

    float q_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        int dd = lane_id + chunk * wave_size;
        q_reg[chunk] = (dd < head_dim) ? q[q_offset + dd] : 0.0f;
    }

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        float partial = 0.0f;
        const long long k_row_bytes = (long long)j * k_stride_bytes;
        const float k_sc = k_scales[(long long)j * num_kv_heads + kv_head];
        #pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            int dd = lane_id + chunk * wave_size;
            if (dd < head_dim) {
                float k_dq = grim_dequant_iN(k_bytes, k_row_bytes, dd, k_bits, k_sc);
                partial += q_reg[chunk] * k_dq;
            }
        }
        const unsigned long long shfl_mask = 0xffffffffffffffffULL;
        #pragma unroll
        for (int off = wave_size >> 1; off > 0; off >>= 1) {
            partial += __shfl_xor_sync(shfl_mask, partial, off);
        }
        float score = partial * inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi) {
            score += alibi_slopes[h] * (float)(j - abs_i);
        }

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;
        const float v_sc = v_scales[(long long)j * num_kv_heads + kv_head];
        const long long v_row_bytes = (long long)j * v_stride_bytes;
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                float v_dq = grim_dequant_iN(v_bytes, v_row_bytes, d, v_bits, v_sc);
                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_dq;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    float m_final = s_max[0];
    float sum_final = s_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        m_final = m_new;
    }

    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;

    float attn_reg[8];
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        attn_reg[chunk] = 0.0f;
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float acc_final = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w >= num_waves) break;
                acc_final += s_acc[w][d] * expf(s_max[w] - m_final);
            }
            attn_reg[chunk] = acc_final * inv_sum;
        }
    }

    if (fuse_o == 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = attn_reg[chunk];
            }
        }
    } else {
        for (int oc = 0; oc < o_dim; ++oc) {
            float partial = 0.0f;
            #pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                int d = lane_id + chunk * wave_size;
                if (d < head_dim) {
                    partial += attn_reg[chunk] * o_proj_w[(h * head_dim + d) * o_dim + oc];
                }
            }
            #pragma unroll
            for (int off = wave_size >> 1; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, off);
            }
            if (lane_id == 0 && partial != 0.0f) {
                atomicAdd(&out[i * o_dim + oc], partial);
            }
        }
    }

    if (tid == 0) {
        if (out_max != nullptr) {
            out_max[i * num_heads + h] = m_final;
        }
        if (out_sum != nullptr) {
            out_sum[i * num_heads + h] = sum_final;
        }
    }
}

// QSA dequant-on-gather (plans/PLAN-qsa-dequant-on-gather.md, strata
// kv_gather_q8_step transfer): read SELECTED rows of a quantized KV arena
// and write them dequantized into a compact fp16 scratch, so the sparse
// attention runs the proven fp16 path over only the selected cells instead
// of the whole arena with a mask. One thread per output element.
extern "C" __global__ void grim_kv_gather_q81(
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    const int* __restrict__ row_ids,
    int n_ids,
    int num_kv_heads,
    int head_dim,
    long long arena_slot_stride,
    __half* __restrict__ k_dst,
    __half* __restrict__ v_dst,
    int dst_stride                 // elements per gathered row (num_kv_heads*head_dim)
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_ids * num_kv_heads * head_dim;
    if (i >= total) return;
    const int row = i / (num_kv_heads * head_dim);
    const int rem = i % (num_kv_heads * head_dim);
    const int kh = rem / head_dim;
    const int d = rem % head_dim;
    const int arena_row = row_ids[row];
    const int num_blocks = head_dim / 32;
    const int blk_stride = 36;
    const long long row_bytes = (long long)num_kv_heads * num_blocks * blk_stride;
    const unsigned char* k_blk = k_arena + (long long)arena_row * row_bytes
        + ((long long)kh * num_blocks + (d >> 5)) * blk_stride;
    const unsigned char* v_blk = v_arena + (long long)arena_row * row_bytes
        + ((long long)kh * num_blocks + (d >> 5)) * blk_stride;
    __half kd, vd;
    __builtin_memcpy(&kd, k_blk, sizeof(kd));
    __builtin_memcpy(&vd, v_blk, sizeof(vd));
    const signed char kcode = ((const signed char*)(k_blk + 4))[d & 31];
    const signed char vcode = ((const signed char*)(v_blk + 4))[d & 31];
    k_dst[(long long)row * dst_stride + rem] = __float2half((float)kcode * __half2float(kd));
    v_dst[(long long)row * dst_stride + rem] = __float2half((float)vcode * __half2float(vd));
}

// QSA device indexer score (plans/PLAN-qsa-dequant-on-gather.md):
//   score[cell] = sum_h relu( q_h . k_cell )
// per-head rectification BEFORE the sum (upstream qwen4exp.cpp
// build_qsa_top_k semantics). One block per cell; each warp computes the
// per-head dot with a shuffle reduction, lane 0 accumulates the rectified
// sum. QSA keys/q are pooled+normed+roped upstream (host or device).
extern "C" __global__ void grim_qsa_index_score(
    const float* __restrict__ keys,   // [n_cells, idx_dim]
    const float* __restrict__ q,      // [n_idx_h, idx_dim]
    float* __restrict__ scores,       // [n_cells]
    int n_cells,
    int idx_dim,
    int n_idx_h
) {
    const int cell = blockIdx.x;
    if (cell >= n_cells) return;
    const int lane = threadIdx.x % 32;
    const float* k = keys + (long long)cell * idx_dim;

    float acc = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = q + (long long)h * idx_dim;
        float part = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            part += qh[d] * k[d];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor(part, off);
        }
        if (lane == 0) {
            acc += fmaxf(part, 0.0f);
        }
    }
    if (lane == 0) {
        scores[cell] = acc;
    }
}


// Batched form of grim_qsa_index_score: one block per (query row, cell), so
// the whole [n_tps, n_cells] score matrix is produced by ONE launch instead of
// n_tps host calls of O(n_cells * idx_dim * n_idx_h) scalar work each (that
// host loop was ~17 s of an 8.6k-token prefill). Same per-(cell) arithmetic as
// the single-row kernel.
extern "C" __global__ void grim_qsa_index_score_rows(
    const float* __restrict__ keys,     // [n_cells, idx_dim]
    const float* __restrict__ q_rows,   // [n_tps, n_idx_h, idx_dim]
    float* __restrict__ scores,         // [n_tps, n_cells]
    int n_cells,
    int idx_dim,
    int n_idx_h,
    const int* __restrict__ limit      // [n_tps] blocks to score per row, or null
) {
    const int cell = blockIdx.x;
    const int t = blockIdx.y;
    if (cell >= n_cells) return;
    if (limit && cell >= limit[t]) return;
    const int lane = threadIdx.x % 32;
    const float* k = keys + (long long)cell * idx_dim;
    const float* q = q_rows + (long long)t * n_idx_h * idx_dim;

    float acc = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = q + (long long)h * idx_dim;
        float part = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            part += qh[d] * k[d];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor(part, off);
        }
        if (lane == 0) {
            acc += fmaxf(part, 0.0f);
        }
    }
    if (lane == 0) {
        scores[(long long)t * n_cells + cell] = acc;
    }
}

// QSA f32 row gather (plans/PLAN-qsa-dequant-on-gather.md): copy the
// SELECTED rows of a window's f32 K/V into a compact scratch so the sparse
// attention runs dense over only the selected cells. The flash_next (QSA)
// path computes its K/V window in f32 on device; the q8_1 arena path uses
// grim_kv_gather_q81 (dequantizing). One CTA per gathered row: row_ids[row]
// is read once (uniform), threads walk that row as float4 chunks, so the
// per-element integer division and the per-thread row-id reload are gone.
// Rows are 16 B aligned whenever stride and dst_stride are multiples of 4
// (the KV arena stride is num_kv_heads * head_dim, always a multiple of 4);
// otherwise a scalar path handles the row.
extern "C" __global__ void grim_kv_gather_f32(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const int* __restrict__ row_ids,
    int n_ids,
    int stride,                  // elements per row (num_kv_heads * head_dim)
    float* __restrict__ k_dst,
    float* __restrict__ v_dst,
    int dst_stride
) {
    const int row = blockIdx.x;
    if (row >= n_ids) return;
    const int src_row = row_ids[row];
    const float* __restrict__ ks = k_src + (long long)src_row * stride;
    const float* __restrict__ vs = v_src + (long long)src_row * stride;
    float* __restrict__ kd = k_dst + (long long)row * dst_stride;
    float* __restrict__ vd = v_dst + (long long)row * dst_stride;
    if (((stride | dst_stride) & 3) == 0) {
        const int n4 = stride >> 2;
        const float4* __restrict__ ks4 = reinterpret_cast<const float4*>(ks);
        const float4* __restrict__ vs4 = reinterpret_cast<const float4*>(vs);
        float4* __restrict__ kd4 = reinterpret_cast<float4*>(kd);
        float4* __restrict__ vd4 = reinterpret_cast<float4*>(vd);
        for (int j = threadIdx.x; j < n4; j += blockDim.x) {
            const float4 kk = ks4[j];
            const float4 vv = vs4[j];
            kd4[j] = kk;
            vd4[j] = vv;
        }
    } else {
        for (int j = threadIdx.x; j < stride; j += blockDim.x) {
            kd[j] = ks[j];
            vd[j] = vs[j];
        }
    }
}

// QSA K8V4 row gather: grim_kv_gather_f32 over the quantized arena. Decodes
// the same blocks grim_kv_append_q81 / grim_kv_append_q41 wrote:
//   K: 36 B / 32 elems - fp16 d at [0], int8 code per elem at [4 + e].
//   V: 20 B / 32 elems - fp16 d at [0], fp16 min at [2], byte [4 + (e & 15)]
//      holds elem e in the low nibble (e < 16) or elem e in the high nibble.
// One thread per output element; row ids are logical rows (ring 0 convention
// shared with the f32 gather and the splitk attention).
extern "C" __global__ void grim_kv_gather_k8v4(
    const unsigned char* __restrict__ k_src,
    const unsigned char* __restrict__ v_src,
    const int* __restrict__ row_ids,
    int n_ids,
    int nkv_heads,
    int head_dim,
    int k_row_bytes,
    int v_row_bytes,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst,
    int dst_stride
) {
    const int stride = nkv_heads * head_dim;
    const int total = n_ids * stride;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = i / stride;
    const int rem = i - row * stride;
    const int src_row = row_ids[row];
    const int kh = rem / head_dim;
    const int dim = rem - kh * head_dim;
    const int blk = dim >> 5;
    const int e = dim & 31;
    const int nblk = head_dim / 32;
    const unsigned char* kbp = k_src + (long long)src_row * k_row_bytes
                             + (long long)kh * nblk * 36 + (long long)blk * 36;
    const float dk = __half2float(*reinterpret_cast<const __half*>(kbp));
    const float kq = (float)(*reinterpret_cast<const signed char*>(kbp + 4 + e));
    k_dst[(long long)row * dst_stride + rem] = dk * kq;
    const unsigned char* vbp = v_src + (long long)src_row * v_row_bytes
                             + (long long)kh * nblk * 20 + (long long)blk * 20;
    const float dv = __half2float(*reinterpret_cast<const __half*>(vbp));
    const float mv = __half2float(*reinterpret_cast<const __half*>(vbp + 2));
    const unsigned char packed = vbp[4 + (e & 15)];
    const int nib = (e < 16) ? (int)(packed & 0x0F) : (int)((packed >> 4) & 0x0F);
    v_dst[(long long)row * dst_stride + rem] = dv * (float)nib + mv;
}

// QSA LDS XOR swizzle for a 256-float row: element d lives at
// 4 * (u ^ ((u >> 3) & 7)) + (d & 3) with u = d >> 2. The naive layout collides
// 8-way on the bank of lane*8+e (8*lane mod 32 spans only 4 values); XOR-ing
// the float4-group index into the low bits of u keeps every float4 group
// intact (16 B aligned, so LDS.128 stays legal) while spreading a warp's
// strided lane*2 accesses across all 8 bank groups. Pure permutation: every
// lane still reads its own 8 elements in the same order -> bit-exact sums.
__device__ __forceinline__ int qsa_lds_swz4(int u) { return u ^ ((u >> 3) & 7); }

// QSA batched per-row gather-and-attend for PREFILL: one CTA per
// (query row, KV head). The CTA gathers its row's selected cells into LDS in
// tiles and runs an online-softmax GQA attention over them, so no
// [rows x top_k x head_dim] materialized gather buffer is ever allocated.
// HD is fixed at 256; one warp per query head (q_per_kv <= 8 required).
extern "C" __global__ void grim_qsa_prefill_gather_attend(
    const float* __restrict__ q,       // [seq_len, n_heads*256]
    const float* __restrict__ k_src,   // [cap, n_kv_heads*256] (f32 mirror)
    const float* __restrict__ v_src,
    const int* __restrict__ sel,       // [seq_len, max_sel], -1 = pad
    const int* __restrict__ sel_n,     // [seq_len]
    float* __restrict__ out,           // [seq_len, n_heads*256]
    int n_heads,
    int n_kv_heads,
    int max_sel,
    float inv_sqrt_d
) {
    constexpr int HD = 256;
    constexpr int TT = 8;
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int q_per_kv = n_heads / n_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool active = warp < q_per_kv;
    const int h = kvh * q_per_kv + warp;
    const long long kv_stride = (long long)n_kv_heads * HD;
    const long long q_stride = (long long)n_heads * HD;

    float qv[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        qv[e] = active ? q[(long long)row * q_stride + (long long)h * HD + lane * 8 + e] : 0.0f;
    }

    __shared__ __attribute__((aligned(16))) float sK[TT][HD];
    __shared__ __attribute__((aligned(16))) float sV[TT][HD];

    float acc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    float m = -1e30f;
    float l = 0.0f;

    const int n = sel_n[row];
    const int* my_sel = sel + (long long)row * max_sel;
    for (int t0 = 0; t0 < n; t0 += TT) {
        __syncthreads();
        const int tv = (t0 + TT <= n) ? TT : (n - t0);
        // Gather only the tv live rows (not all TT) as float4, with this
        // tile's ids hoisted into two registers: 256 threads x float4 cover
        // TT*HD/4 in 2 passes, thread tid always taking rows tid>>6 and
        // (tid>>6)+4 at float4 column tid&63.
        const int r0 = threadIdx.x >> 6;
        const int cid0 = (r0 < tv) ? my_sel[t0 + r0] : -1;
        const int cid1 = (r0 + 4 < tv) ? my_sel[t0 + r0 + 4] : -1;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int t = r0 + it * 4;
            if (t >= tv) break;
            const int cell = (it == 0) ? cid0 : cid1;
            const int d4 = threadIdx.x & 63;
            float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (cell >= 0) {
                kv4 = *reinterpret_cast<const float4*>(k_src + (long long)cell * kv_stride + kvh * HD + 4 * d4);
                vv4 = *reinterpret_cast<const float4*>(v_src + (long long)cell * kv_stride + kvh * HD + 4 * d4);
            }
            *reinterpret_cast<float4*>(&sK[t][4 * qsa_lds_swz4(d4)]) = kv4;
            *reinterpret_cast<float4*>(&sV[t][4 * qsa_lds_swz4(d4)]) = vv4;
        }
        __syncthreads();
        if (!active) continue;
        for (int t = 0; t < tv; ++t) {
            float dot = 0.0f;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float4 k4 = *reinterpret_cast<const float4*>(&sK[t][4 * qsa_lds_swz4(2 * lane + g)]);
                dot = __fmaf_rn(qv[4 * g + 0], k4.x, dot);
                dot = __fmaf_rn(qv[4 * g + 1], k4.y, dot);
                dot = __fmaf_rn(qv[4 * g + 2], k4.z, dot);
                dot = __fmaf_rn(qv[4 * g + 3], k4.w, dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
            dot *= inv_sqrt_d;
            const float m_new = fmaxf(m, dot);
            const float alpha = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = l * alpha + p;
            m = m_new;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float4 v4 = *reinterpret_cast<const float4*>(&sV[t][4 * qsa_lds_swz4(2 * lane + g)]);
                acc[4 * g + 0] = __fmaf_rn(acc[4 * g + 0], alpha, p * v4.x);
                acc[4 * g + 1] = __fmaf_rn(acc[4 * g + 1], alpha, p * v4.y);
                acc[4 * g + 2] = __fmaf_rn(acc[4 * g + 2], alpha, p * v4.z);
                acc[4 * g + 3] = __fmaf_rn(acc[4 * g + 3], alpha, p * v4.w);
            }
        }
    }
    if (!active) return;
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        out[(long long)row * q_stride + (long long)h * HD + lane * 8 + e] = acc[e] * inv_l;
    }
}

// Quantized-source form of grim_qsa_prefill_gather_attend: gathers K/V
// straight from the K8V4 arena instead of an f32 mirror, so the caller needs no
// host staging (which lagged the arena and read out of bounds at the MTP
// window). K = Q8_1 blocks [fp16 d][32 int8], V = Q4_1 blocks
// [fp16 d][fp16 min][16 B nibbles]. The dequantized values are exactly what the
// append kernels stored, and the attention math keeps the f32 kernel's order.
extern "C" __global__ void grim_qsa_prefill_gather_attend_k8v4(
    const float* __restrict__ q,          // [seq_len, n_heads*256]
    const unsigned char* __restrict__ k_src, // [cap, n_kv_heads*(256/32)*36]
    const unsigned char* __restrict__ v_src, // [cap, n_kv_heads*(256/32)*20]
    const int* __restrict__ sel,          // [seq_len, max_sel], -1 = pad
    const int* __restrict__ sel_n,        // [seq_len]
    float* __restrict__ out,              // [seq_len, n_heads*256]
    int n_heads,
    int n_kv_heads,
    int max_sel,
    float inv_sqrt_d
) {
    constexpr int HD = 256;
    constexpr int TT = 8;
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int q_per_kv = n_heads / n_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool active = warp < q_per_kv;
    const int h = kvh * q_per_kv + warp;
    const int nblk = HD / 32;
    const long long k_row_bytes = (long long)n_kv_heads * nblk * 36;
    const long long v_row_bytes = (long long)n_kv_heads * nblk * 20;
    const long long q_stride = (long long)n_heads * HD;

    float qv[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        qv[e] = active ? q[(long long)row * q_stride + (long long)h * HD + lane * 8 + e] : 0.0f;
    }

    __shared__ float sK[TT][HD];
    __shared__ float sV[TT][HD];

    float acc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    float m = -1e30f;
    float l = 0.0f;

    const int n = sel_n[row];
    const int* my_sel = sel + (long long)row * max_sel;
    for (int t0 = 0; t0 < n; t0 += TT) {
        __syncthreads();
        const int tv = (t0 + TT <= n) ? TT : (n - t0);
        for (int idx = threadIdx.x; idx < TT * HD; idx += blockDim.x) {
            const int t = idx / HD;
            const int d = idx - t * HD;
            float kv = 0.0f;
            float vv = 0.0f;
            if (t < tv) {
                const int cell = my_sel[t0 + t];
                if (cell >= 0) {
                    const int blk = d >> 5;
                    const int e = d & 31;
                    const unsigned char* kb = k_src + (long long)cell * k_row_bytes
                                            + (long long)kvh * nblk * 36 + blk * 36;
                    const float kd = __half2float(*reinterpret_cast<const __half*>(kb));
                    kv = kd * (float)((signed char)kb[4 + e]);
                    const unsigned char* vb = v_src + (long long)cell * v_row_bytes
                                            + (long long)kvh * nblk * 20 + blk * 20;
                    const float vd = __half2float(*reinterpret_cast<const __half*>(vb));
                    const float vm = __half2float(*reinterpret_cast<const __half*>(vb + 2));
                    const int nib = (e < 16) ? (vb[4 + e] & 0xF) : (vb[4 + (e - 16)] >> 4);
                    vv = vd * (float)nib + vm;
                }
            }
            sK[t][d] = kv;
            sV[t][d] = vv;
        }
        __syncthreads();
        if (!active) continue;
        for (int t = 0; t < tv; ++t) {
            float dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) dot += qv[e] * sK[t][lane * 8 + e];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
            dot *= inv_sqrt_d;
            const float m_new = fmaxf(m, dot);
            const float alpha = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = l * alpha + p;
            m = m_new;
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = acc[e] * alpha + p * sV[t][lane * 8 + e];
        }
    }
    if (!active) return;
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        out[(long long)row * q_stride + (long long)h * HD + lane * 8 + e] = acc[e] * inv_l;
    }
}

// K8V4 gather-attend with a packed-int8 Q x K dot (v_dot4_i32_iu8) - the same
// dot technique as the Inkling-2 K8V4 attention. Q is quantized once per
// 32-element block (4 lanes share a block, amax reduced over xor 1,2), K is
// staged as raw int8 words, and each lane's 8-element partial is ONE pair of
// sudot4 ops instead of eight scalar FMAs. Same contract as
// grim_qsa_prefill_gather_attend_k8v4; V staging and the V update are
// unchanged. Select with GRIM_QSA_K8V4_DOT4=1.
extern "C" __global__ void grim_qsa_prefill_gather_attend_k8v4_dot4(
    const float* __restrict__ q,          // [seq_len, n_heads*256]
    const unsigned char* __restrict__ k_src, // [cap, n_kv_heads*(256/32)*36]
    const unsigned char* __restrict__ v_src, // [cap, n_kv_heads*(256/32)*20]
    const int* __restrict__ sel,          // [seq_len, max_sel], -1 = pad
    const int* __restrict__ sel_n,        // [seq_len]
    float* __restrict__ out,              // [seq_len, n_heads*256]
    int n_heads,
    int n_kv_heads,
    int max_sel,
    float inv_sqrt_d
) {
    constexpr int HD = 256;
    constexpr int TT = 8;
    constexpr int NB = HD / 32;
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int q_per_kv = n_heads / n_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool active = warp < q_per_kv;
    const int h = kvh * q_per_kv + warp;
    const int blk = lane >> 2;        // this lane's 8 elements live in one 32-block
    const int sub = (lane & 3) * 8;   // 0, 8, 16, 24 inside the block
    const long long k_row_bytes = (long long)n_kv_heads * NB * 36;
    const long long v_row_bytes = (long long)n_kv_heads * NB * 20;
    const long long q_stride = (long long)n_heads * HD;

    // Pack Q once: 8 elements -> two int8 words plus the block scale.
    int qp0 = 0;
    int qp1 = 0;
    float qd = 0.0f;
    {
        float qv[8];
        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            qv[e] = active ? q[(long long)row * q_stride + (long long)h * HD + blk * 32 + sub + e] : 0.0f;
            amax = fmaxf(amax, fabsf(qv[e]));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 1));
        amax = fmaxf(amax, __shfl_xor(amax, 2));
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qd = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        unsigned int p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int a = __float2int_rn(qv[e] * inv_d);
            a = a < -127 ? -127 : (a > 127 ? 127 : a);
            p0 |= ((unsigned int)(a & 0xFF)) << (e * 8);
            int b = __float2int_rn(qv[e + 4] * inv_d);
            b = b < -127 ? -127 : (b > 127 ? 127 : b);
            p1 |= ((unsigned int)(b & 0xFF)) << (e * 8);
        }
        qp0 = (int)p0;
        qp1 = (int)p1;
    }

    __shared__ int sKq[TT][HD / 4];   // raw Q8_1 int8 words
    __shared__ float sKd[TT][NB];     // per-32-block K scale
    __shared__ float sV[TT][HD];

    float acc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    float m = -1e30f;
    float l = 0.0f;

    const int n = sel_n[row];
    const int* my_sel = sel + (long long)row * max_sel;
    for (int t0 = 0; t0 < n; t0 += TT) {
        __syncthreads();
        const int tv = (t0 + TT <= n) ? TT : (n - t0);
        // K: copy raw int8 words (4 bytes at a time) + the block scales.
        for (int i = threadIdx.x; i < TT * (HD / 4); i += blockDim.x) {
            const int t = i / (HD / 4);
            const int w = i - t * (HD / 4);
            int word = 0;
            if (t < tv) {
                const int cell = my_sel[t0 + t];
                if (cell >= 0) {
                    const int wb = w >> 3;          // 32-block
                    const int within = w & 7;       // word inside the block
                    word = *reinterpret_cast<const int*>(
                        k_src + (long long)cell * k_row_bytes
                        + (long long)kvh * NB * 36 + wb * 36 + 4 + within * 4);
                }
            }
            sKq[t][w] = word;
        }
        for (int i = threadIdx.x; i < TT * NB; i += blockDim.x) {
            const int t = i / NB;
            const int b = i - t * NB;
            float kd = 0.0f;
            if (t < tv) {
                const int cell = my_sel[t0 + t];
                if (cell >= 0) {
                    const unsigned char* kb = k_src + (long long)cell * k_row_bytes
                                            + (long long)kvh * NB * 36 + b * 36;
                    kd = __half2float(*reinterpret_cast<const __half*>(kb));
                }
            }
            sKd[t][b] = kd;
        }
        for (int idx = threadIdx.x; idx < TT * HD; idx += blockDim.x) {
            const int t = idx / HD;
            const int d = idx - t * HD;
            float vv = 0.0f;
            if (t < tv) {
                const int cell = my_sel[t0 + t];
                if (cell >= 0) {
                    const int b = d >> 5;
                    const int e = d & 31;
                    const unsigned char* vb = v_src + (long long)cell * v_row_bytes
                                            + (long long)kvh * NB * 20 + b * 20;
                    const float vd = __half2float(*reinterpret_cast<const __half*>(vb));
                    const float vm = __half2float(*reinterpret_cast<const __half*>(vb + 2));
                    const int nib = (e < 16) ? (vb[4 + e] & 0xF) : (vb[4 + (e - 16)] >> 4);
                    vv = vd * (float)nib + vm;
                }
            }
            sV[t][d] = vv;
        }
        __syncthreads();
        if (!active) continue;
        for (int t = 0; t < tv; ++t) {
            const int w0 = sKq[t][lane * 2];
            const int w1 = sKq[t][lane * 2 + 1];
            // Independent accumulators: chaining the two sudot4 ops through
            // one register serializes them on the dot unit's latency.
            const int d0 = __builtin_amdgcn_sudot4(true, qp0, true, w0, 0, false);
            const int d1 = __builtin_amdgcn_sudot4(true, qp1, true, w1, 0, false);
            float dot = (float)(d0 + d1) * (qd * sKd[t][blk]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
            dot *= inv_sqrt_d;
            const float m_new = fmaxf(m, dot);
            const float alpha = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = l * alpha + p;
            m = m_new;
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = acc[e] * alpha + p * sV[t][lane * 8 + e];
        }
    }
    if (!active) return;
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        out[(long long)row * q_stride + (long long)h * HD + lane * 8 + e] = acc[e] * inv_l;
    }
}

// QSA D2D KV append: copy one token's f32 K and V rows into device-resident
// arenas at `pos`, avoiding per-token D2H.
extern "C" __global__ void grim_qsa_kv_append(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    float* __restrict__ k_arena,
    float* __restrict__ v_arena,
    int pos,
    int stride
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    const long long dst_off = (long long)pos * stride + i;
    k_arena[dst_off] = k_src[i];
    v_arena[dst_off] = v_src[i];
}

// QSA D2D indexer key append + block-completion pool + RMSNorm + partial NeoX RoPE.
// Single block of 256 threads; supports idx_dim <= 256 (Qwen4 uses idx_dim = 128).
// Pooled keys are rotated at their block's first token position `block_id * r` (HF `cos_groups[:, :, 0]`).
extern "C" __global__ void grim_qsa_indexer_append_pool(
    const float* __restrict__ k_new,    // [idx_dim]
    float* __restrict__ k_tail,         // [r, idx_dim]
    float* __restrict__ k_pooled,       // [max_blocks, idx_dim]
    const float* __restrict__ k_norm_w, // [idx_dim] or nullptr
    int pos,
    int r,
    int idx_dim,
    int rotary_dim,
    float rms_eps,
    float rope_theta
) {
    const int tid = threadIdx.x;
    const int slot = pos % r;
    if (tid < idx_dim) {
        k_tail[(long long)slot * idx_dim + tid] = k_new[tid];
    }
    __syncthreads();
    if ((pos + 1) % r != 0) return;

    __shared__ float s_vec[256];
    __shared__ float s_sq[256];
    float val = 0.0f;
    if (tid < idx_dim) {
        for (int t = 0; t < r; ++t) {
            val += k_tail[(long long)t * idx_dim + tid];
        }
        val /= (float)r;
        s_vec[tid] = val;
        s_sq[tid] = val * val;
    } else {
        s_sq[tid] = 0.0f;
    }
    __syncthreads();

    if (k_norm_w != nullptr) {
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_sq[tid] += s_sq[tid + off];
            __syncthreads();
        }
        float inv_rms = rsqrtf(s_sq[0] / (float)idx_dim + rms_eps);
        if (tid < idx_dim) {
            s_vec[tid] = s_vec[tid] * inv_rms * k_norm_w[tid];
        }
        __syncthreads();
    }

    const int block_id = pos / r;
    const float blk_pos = (float)(block_id * r);
    const int half = rotary_dim / 2;
    if (tid < half) {
        float freq = powf(rope_theta, -2.0f * (float)tid / (float)rotary_dim);
        float angle = blk_pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = s_vec[tid];
        float x1 = s_vec[tid + half];
        s_vec[tid] = x0 * c - x1 * s;
        s_vec[tid + half] = x1 * c + x0 * s;
    }
    __syncthreads();
    if (tid < idx_dim) {
        k_pooled[(long long)block_id * idx_dim + tid] = s_vec[tid];
    }
}

// QSA D2D block-level top-k matching HF `select_compression_indices`:
//   - Only complete blocks `0..complete` compete for `block_budget = top_k / r`.
//   - Deterministic tie-breaking: higher score first, lower block_id first.
//   - Unconditional tail `[complete * r ..= q_pos]` (clamped `< n_kv`) appended.
//   - Output `out_cells[0..n_sel]` sorted ascending; `out_count[0] = n_sel`.
// Single block of 256 threads; uses 2 KiB LDS bitset (up to 16384 blocks = 64K ctx at r=4).
extern "C" __global__ void grim_qsa_block_topk(
    const float* __restrict__ scores,
    int complete,
    int block_budget,
    int q_pos,
    int n_kv,
    int r,
    int* __restrict__ out_cells,
    int* __restrict__ out_count
) {
    const int tid = threadIdx.x;
    const int n_blocks = (complete > 16384) ? 16384 : complete;
    const int k_sel = (block_budget < n_blocks) ? block_budget : n_blocks;
    __shared__ unsigned int picked[512]; // 512 * 32 = 16384 block bits
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ int s_sel_blocks[512];    // up to 512 selected blocks

    for (int i = tid; i < 512; i += 256) {
        picked[i] = 0u;
    }
    __syncthreads();

    const int k_cap = (k_sel > 512) ? 512 : k_sel;
    int actual_blocks = 0;
    for (int step = 0; step < k_cap; ++step) {
        float best_v = -3.402823466e+38f;
        int best_i = 0x7fffffff;
        bool has_any = false;
        for (int b = tid; b < n_blocks; b += 256) {
            if ((picked[b >> 5] >> (b & 31)) & 1u) continue;
            float v = scores[b];
            if (!isfinite(v)) continue;
            if (!has_any || v > best_v || (v == best_v && b < best_i)) {
                best_v = v;
                best_i = b;
                has_any = true;
            }
        }
        s_val[tid] = has_any ? best_v : -3.402823466e+38f;
        s_idx[tid] = has_any ? best_i : 0x7fffffff;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                int oi = s_idx[tid + off];
                if (oi != 0x7fffffff) {
                    float ov = s_val[tid + off];
                    int ci = s_idx[tid];
                    float cv = s_val[tid];
                    if (ci == 0x7fffffff || ov > cv || (ov == cv && oi < ci)) {
                        s_val[tid] = ov;
                        s_idx[tid] = oi;
                    }
                }
            }
            __syncthreads();
        }
        int winner = s_idx[0];
        if (winner == 0x7fffffff) break;
        if (tid == 0) {
            picked[winner >> 5] |= (1u << (winner & 31));
            s_sel_blocks[actual_blocks] = winner;
        }
        actual_blocks += 1;
        __syncthreads();
    }

    // Sort selected block ids ascending (insertion sort on <= 512 ints by thread 0).
    if (tid == 0) {
        for (int i = 1; i < actual_blocks; ++i) {
            int key = s_sel_blocks[i];
            int j = i - 1;
            while (j >= 0 && s_sel_blocks[j] > key) {
                s_sel_blocks[j + 1] = s_sel_blocks[j];
                --j;
            }
            s_sel_blocks[j + 1] = key;
        }
        int n_out = 0;
        for (int i = 0; i < actual_blocks; ++i) {
            int base = s_sel_blocks[i] * r;
            for (int j = 0; j < r; ++j) {
                int c = base + j;
                if (c < n_kv) out_cells[n_out++] = c;
            }
        }
        int tail_start = complete * r;
        int tail_end = (q_pos + 1 < n_kv) ? (q_pos + 1) : n_kv;
        for (int c = tail_start; c < tail_end; ++c) {
            out_cells[n_out++] = c;
        }
        out_count[0] = n_out;
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
// Phase 1A: GQA-shared WMMA prefill attention (F16 KV).
// 1 workgroup per (16 Q-rows, kv_head) with `q_per_kv` waves (2 <= q_per_kv <= 8).
// All `q_per_kv` Q-heads share a single cooperative K/V tile load in LDS,
// eliminating the 6x K/V HBM re-read on Qwen3.8-27B (24 Q / 4 KV).
extern "C" __global__ void grim_qkv_attention_wmma_f16_v3(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    constexpr int BR = 16;
    constexpr int BC = 32;
    const int kv_head = blockIdx.y;
    const int i0 = blockIdx.x * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int h = kv_head * q_per_kv + wave;
    const int n_threads = q_per_kv * 32;
    const int d_tiles = head_dim >> 4;
    const int vec8_per_row = head_dim >> 3; // 32 for hd=256
    const int total_vec8 = BC * vec8_per_row; // 1024 for BC=32, hd=256

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[8 * BR][36];

    // 1. Load Q into VGPRs once (each wave owns its Q-head h for rows i0..i0+15)
    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int wave_max_abs_i = cache_offset + i0 + 15;
    const long long kv_row_stride = (long long)num_kv_heads * head_dim;

    for (int j0 = 0; j0 < hi; j0 += BC) {
        // 2. Cooperative uint4 load of F16 K[j0..j0+BC] -> sKV.k (shared across all q_per_kv waves)
        for (int idx = tid; idx < total_vec8; idx += n_threads) {
            const int c = idx / vec8_per_row;
            const int d8 = (idx % vec8_per_row) * 8;
            const int kj = j0 + c;
            uint4 v = {0u, 0u, 0u, 0u};
            if (kj < hi) {
                const __half* kp = k_cache + (long long)kj * kv_row_stride + (long long)kv_head * head_dim + d8;
                v = *reinterpret_cast<const uint4*>(kp);
            }
            *reinterpret_cast<uint4*>(&sKV.k[c][d8]) = v;
        }
        __syncthreads();

        // 3. QK^T via WMMA + online softmax -> sP[wave * 16 + ..]
        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = i0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;

                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;

                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * BR + local_row][lane_r] = (_Float16)p0;
                sP[wave * BR + local_row][16 + lane_r] = (_Float16)p1;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        // 4. Cooperative uint4 load of F16 V[j0..j0+BC] -> transposed sKV.vt
        for (int idx = tid; idx < total_vec8; idx += n_threads) {
            const int c = idx / vec8_per_row;
            const int d8 = (idx % vec8_per_row) * 8;
            const int vj = j0 + c;
            grim_attn_half8 vv = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
            if (vj < hi) {
                const __half* vp = v_cache + (long long)vj * kv_row_stride + (long long)kv_head * head_dim + d8;
                vv = *reinterpret_cast<const grim_attn_half8*>(vp);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sKV.vt[d8 + k][c] = vv[k];
            }
        }
        __syncthreads();

        // 5. PV via WMMA
        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * BR + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize and store output
    if (i0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = i0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}

// Phase 1A: GQA-shared WMMA prefill attention (Q8_1 KV).
// Shares Q8_1 block decode across all `q_per_kv` Q-heads in one workgroup,
// cutting Q8_1 HBM reads and int8->f16 decodes by 6x on Qwen3.8-27B.
extern "C" __global__ void grim_qkv_attention_wmma_q81_v2(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    constexpr int BR = 16;
    constexpr int BC = 32;
    const int kv_head = blockIdx.y;
    const int i0 = blockIdx.x * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int h = kv_head * q_per_kv + wave;
    const int n_q8_blocks = head_dim >> 5;
    const int head_bytes = n_q8_blocks * 36;
    const long long row_bytes = (long long)num_kv_heads * head_bytes;
    const int d_tiles = head_dim >> 4;

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[8 * BR][36];

    // 1. Load Q into VGPRs once
    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int total_blocks = BC * n_q8_blocks; // 32 * 8 = 256
    const int wave_max_abs_i = cache_offset + i0 + 15;

    for (int j0 = 0; j0 < hi; j0 += BC) {
        // 2. Cooperative decode of Q8_1 K[j0..j0+BC] -> F16 sKV.k across all q_per_kv waves
        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int kj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (kj < hi) {
                const unsigned char* bp = k_arena + (long long)kj * row_bytes + (long long)kv_head * head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.k[c][blk * 32 + lane] = val;
        }
        __syncthreads();

        // 3. QK^T via WMMA + online softmax -> sP[wave * 16 + ..]
        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = i0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;

                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;

                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * BR + local_row][lane_r] = (_Float16)p0;
                sP[wave * BR + local_row][16 + lane_r] = (_Float16)p1;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        // 4. Cooperative decode of Q8_1 V[j0..j0+BC] -> transposed F16 sKV.vt
        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int vj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (vj < hi) {
                const unsigned char* bp = v_arena + (long long)vj * row_bytes + (long long)kv_head * head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.vt[blk * 32 + lane][c] = val;
        }
        __syncthreads();

        // 5. PV via WMMA
        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * BR + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize and store output
    if (i0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = i0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}

// Phase 1A+res12: BC=64 GQA-shared WMMA prefill attention (F16 KV).
// Halves workgroup barriers and online-softmax rescales vs BC=32 v3 (2x WMMA work per barrier).
extern "C" __global__ void grim_qkv_attention_wmma_f16_v4_bc64(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    constexpr int BR = 16;
    constexpr int BC = 64;
    const int kv_head = blockIdx.y;
    const int i0 = blockIdx.x * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int h = kv_head * q_per_kv + wave;
    const int n_threads = q_per_kv * 32;
    const int d_tiles = head_dim >> 4;
    const int vec8_per_row = head_dim >> 3;
    const int total_vec8 = BC * vec8_per_row; // 2048 for BC=64, hd=256

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][68];
    } sKV;
    __shared__ _Float16 sP[8 * BR][68];

    // 1. Load Q into VGPRs once
    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int wave_max_abs_i = cache_offset + i0 + 15;
    const long long kv_row_stride = (long long)num_kv_heads * head_dim;

    for (int j0 = 0; j0 < hi; j0 += BC) {
        // 2. Cooperative uint4 load of 64 F16 K rows -> sKV.k
        for (int idx = tid; idx < total_vec8; idx += n_threads) {
            const int c = idx / vec8_per_row;
            const int d8 = (idx % vec8_per_row) * 8;
            const int kj = j0 + c;
            uint4 v = {0u, 0u, 0u, 0u};
            if (kj < hi) {
                const __half* kp = k_cache + (long long)kj * kv_row_stride + (long long)kv_head * head_dim + d8;
                v = *reinterpret_cast<const uint4*>(kp);
            }
            *reinterpret_cast<uint4*>(&sKV.k[c][d8]) = v;
        }
        __syncthreads();

        // 3. QK^T (16x64 = 4 WMMA tiles) + online softmax -> sP
        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                grim_attn_half8 vb2 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[32 + lane_r][doff]);
                grim_attn_half8 vb3 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[48 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
                s2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb2, s2);
                s3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb3, s3);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            const int col2 = j0 + 32 + lane_r;
            const int col3 = j0 + 48 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = i0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const bool v2 = (qi < seq_len) && (col2 < hi) && (col2 <= abs_i);
                const bool v3 = (qi < seq_len) && (col3 < hi) && (col3 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;
                const float sc2 = v2 ? (s2[r] * inv_sqrt_d) : -1e30f;
                const float sc3 = v3 ? (s3[r] * inv_sqrt_d) : -1e30f;

                float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;
                const float p2 = v2 ? expf(sc2 - m_new) : 0.0f;
                const float p3 = v3 ? expf(sc3 - m_new) : 0.0f;

                float tsum = (p0 + p1) + (p2 + p3);
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * BR + local_row][lane_r]      = (_Float16)p0;
                sP[wave * BR + local_row][16 + lane_r] = (_Float16)p1;
                sP[wave * BR + local_row][32 + lane_r] = (_Float16)p2;
                sP[wave * BR + local_row][48 + lane_r] = (_Float16)p3;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        // 4. Cooperative uint4 load of 64 F16 V rows -> transposed sKV.vt
        for (int idx = tid; idx < total_vec8; idx += n_threads) {
            const int c = idx / vec8_per_row;
            const int d8 = (idx % vec8_per_row) * 8;
            const int vj = j0 + c;
            grim_attn_half8 vv = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
            if (vj < hi) {
                const __half* vp = v_cache + (long long)vj * kv_row_stride + (long long)kv_head * head_dim + d8;
                vv = *reinterpret_cast<const grim_attn_half8*>(vp);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sKV.vt[d8 + k][c] = vv[k];
            }
        }
        __syncthreads();

        // 5. PV via WMMA (4 k-tiles of 16 = 64)
        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * BR + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            grim_attn_half8 vp2 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][32 + lane_h * 8]);
            grim_attn_half8 vp3 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][48 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                grim_attn_half8 vv2 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][32 + lane_h * 8]);
                grim_attn_half8 vv3 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][48 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp2, vv2, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp3, vv3, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize and store output
    if (i0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = i0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Env-gated (GRIM_SPARSE_PREFILL_PCT) BC=32 GQA-grouped Quest-MinMax sparse
// prefill kernels: (1) k_block_minmax, (2) score_qtile_minmax, (3) q81_v2_sparse.
// ---------------------------------------------------------------------------
extern "C" __global__ void grim_q81_k_block_minmax_bc32(
    const unsigned char* __restrict__ k_arena,
    float* __restrict__ k_min_out, // [n_blocks, n_kv, head_dim]
    float* __restrict__ k_max_out, // [n_blocks, n_kv, head_dim]
    int kv_seq_len, int num_kv_heads, int head_dim
) {
    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int d = threadIdx.x; // 0..head_dim-1 (256)
    if (d >= head_dim) return;
    const int n_q8_blocks = head_dim >> 5;
    const int head_bytes = n_q8_blocks * 36;
    const long long row_bytes = (long long)num_kv_heads * head_bytes;
    const int q8b = d >> 5;
    const int q8l = d & 31;
    const int j0 = b * 32;
    float mn = 1e30f;
    float mx = -1e30f;
    for (int c = 0; c < 32; ++c) {
        const int kj = j0 + c;
        if (kj >= kv_seq_len) break;
        const unsigned char* bp = k_arena + (long long)kj * row_bytes + (long long)kvh * head_bytes + q8b * 36;
        const float sc = __half2float(*reinterpret_cast<const __half*>(bp));
        const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[q8l];
        const float v = sc * (float)qv;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const long long oidx = ((long long)b * num_kv_heads + kvh) * head_dim + d;
    k_min_out[oidx] = (mn < 1e20f) ? mn : 0.0f;
    k_max_out[oidx] = (mx > -1e20f) ? mx : 0.0f;
}

extern "C" __global__ void grim_q81_score_qtile_minmax_bc32(
    const float* __restrict__ q,       // [seq_len, num_heads, head_dim]
    const float* __restrict__ k_min,   // [n_blocks, num_kv_heads, head_dim]
    const float* __restrict__ k_max,   // [n_blocks, num_kv_heads, head_dim]
    float* __restrict__ scores,        // [n_q_tiles, num_kv_heads, n_blocks]
    int seq_len, int num_heads, int num_kv_heads, int head_dim, int n_blocks
) {
    const int b = blockIdx.x;
    const int qt = blockIdx.y;
    const int kvh = blockIdx.z;
    const int tid = threadIdx.x; // 0..255
    if (b >= n_blocks) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int i0 = qt * 16;
    const float km = k_min[((long long)b * num_kv_heads + kvh) * head_dim + tid];
    const float kx = k_max[((long long)b * num_kv_heads + kvh) * head_dim + tid];

    // Representative Q for this BR=16 tile: mean of first & last valid row in tile
    const int r0 = i0;
    const int r1 = (i0 + 15 < seq_len) ? (i0 + 15) : (seq_len - 1);
    float best = -1e30f;
    __shared__ float s_red[256];
    for (int g = 0; g < q_per_kv; ++g) {
        const int h = kvh * q_per_kv + g;
        const float q0 = q[((long long)r0 * num_heads + h) * head_dim + tid];
        const float q1 = q[((long long)r1 * num_heads + h) * head_dim + tid];
        const float qv = 0.5f * (q0 + q1);
        s_red[tid] = fmaxf(qv * km, qv * kx);
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        if (tid == 0) best = fmaxf(best, s_red[0]);
        __syncthreads();
    }
    if (tid == 0) {
        scores[((long long)qt * num_kv_heads + kvh) * n_blocks + b] = best;
    }
}

// 100% device-resident top-k block selector (zero host sync / D2H / H2D).
// Grid: (n_q_tiles, num_kv_heads, 1), Block: (256, 1, 1).
// Pins sink block 0 and a 64-block (2048-token) recent tail, clamped to the
// k_keep budget most-recent-first, then uses 16-step parallel binary search on
// threshold over [1 .. tail_emit_start) to fill the remaining budget.
// Boundary halo: every threshold-selected block b also emits its successor
// b+1 when sc[b+1] <= thresh (b+1 straddles the selected-region boundary and
// would otherwise be dropped — the needle-tail clipping failure mode); the
// == thresh fill pass skips b when sc[b-1] > thresh because b is already that
// block's halo. Halos are emitted lazily and every write is capped by
// pos < k_keep, so emissions can never exceed the cap_keep-sized block_ids
// pool (see attention_ops.rs) — a halo under budget pressure is skipped.
extern "C" __global__ void grim_q81_topk_blocks_bc32(
    const float* __restrict__ scores, // [n_q_tiles, num_kv_heads, n_blocks]
    int* __restrict__ block_ids,      // [n_q_tiles, num_kv_heads, k_keep]
    int num_kv_heads, int n_blocks, int kv_seq_len, int cache_offset, int k_keep
) {
    const int qt = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int abs_end = (cache_offset + qt * 16 + 16 < kv_seq_len)
        ? (cache_offset + qt * 16 + 16) : kv_seq_len;
    int max_b = (abs_end + 31) >> 5;
    if (max_b > n_blocks) max_b = n_blocks;

    const float* sc = scores + ((long long)qt * num_kv_heads + kvh) * n_blocks;
    int* out = block_ids + ((long long)qt * num_kv_heads + kvh) * k_keep;

    if (max_b <= k_keep) {
        for (int i = tid; i < k_keep; i += 256) {
            out[i] = (i < max_b) ? i : -1;
        }
        return;
    }

    const int tail_start = (max_b - 64 > 1) ? (max_b - 64) : 1;
    // Clamp the pinned tail to the budget, keeping the MOST RECENT blocks
    // (dropping the newest tail blocks would be the worst possible loss).
    const int tail_emit_start = (max_b - tail_start > k_keep - 1)
        ? (max_b - (k_keep - 1)) : tail_start;
    const int n_pinned = 1 + (max_b - tail_emit_start);
    // Boundary halos are emitted LAZILY: they only take leftover budget slots
    // (each write is capped by pos < k_keep), so the full mid budget stays
    // available for scored selection — scored blocks are never sacrificed for
    // halos. Overflow-safe invariant: the block_ids pool is cap_keep-sized and
    // every atomicAdd write is guarded by pos < k_keep; a halo whose slot is
    // exhausted is simply skipped (graceful degradation to the dense tail).
    const int need_sel = (k_keep > n_pinned) ? (k_keep - n_pinned) : 0;

    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ int   s_cnt[256];
    __shared__ int   s_emit;

    float lmin = 1e30f;
    float lmax = -1e30f;
    for (int b = 1 + tid; b < tail_emit_start; b += 256) {
        float v = sc[b];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + off]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        }
        __syncthreads();
    }
    float lo = s_min[0];
    float hi = s_max[0];

    // 16-step parallel binary search for threshold where count(v > thresh) <= need_sel
    for (int it = 0; it < 16; ++it) {
        float mid = 0.5f * (lo + hi);
        int c = 0;
        for (int b = 1 + tid; b < tail_emit_start; b += 256) {
            if (sc[b] > mid) ++c;
        }
        s_cnt[tid] = c;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_cnt[tid] += s_cnt[tid + off];
            __syncthreads();
        }
        if (s_cnt[0] > need_sel) {
            lo = mid;
        } else {
            hi = mid;
        }
        __syncthreads();
    }
    const float thresh = hi;

    if (tid == 0) {
        out[0] = 0; // sink block 0
        s_emit = 1;
    }
    __syncthreads();

    // Emit pinned recent tail [tail_emit_start .. max_b)
    for (int b = tail_emit_start + tid; b < max_b; b += 256) {
        int pos = atomicAdd(&s_emit, 1);
        if (pos < k_keep) out[pos] = b;
    }
    __syncthreads();

    // Pass 1: emit strictly > thresh, plus the boundary-halo successor.
    // b+1 is emitted ONLY when it was not itself selected (sc[b+1] <= thresh);
    // combined with the pass-2 skip rule below this yields zero duplicates.
    for (int b = 1 + tid; b < tail_emit_start; b += 256) {
        if (sc[b] > thresh) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < k_keep) out[pos] = b;
            if (b + 1 < tail_emit_start && sc[b + 1] <= thresh) {
                int hpos = atomicAdd(&s_emit, 1);
                if (hpos < k_keep) out[hpos] = b + 1;
            }
        }
    }
    __syncthreads();

    // Pass 2: fill any remaining slots with == thresh (or >= lo), skipping
    // blocks that are already the halo successor of a pass-1 selection
    // (sc[b-1] > thresh) so no block is ever written twice.
    if (s_emit < k_keep) {
        for (int b = 1 + tid; b < tail_emit_start; b += 256) {
            float v = sc[b];
            if (v <= thresh && v >= lo && !(b > 1 && sc[b - 1] > thresh)) {
                int pos = atomicAdd(&s_emit, 1);
                if (pos < k_keep) out[pos] = b;
            }
        }
    }
    __syncthreads();

    // Pad any unfilled tail with -1
    int final_n = s_emit;
    for (int i = final_n + tid; i < k_keep; i += 256) {
        out[i] = -1;
    }
}

// ---------------------------------------------------------------------------
// K8V4: Q4_1 Value append (20 bytes per 32 values: [d: fp16][m: fp16][16 B u4])
// ---------------------------------------------------------------------------
extern "C" __global__ void grim_kv_append_q41(
    const float* __restrict__ v_in,
    const int* __restrict__ past_dev,
    unsigned char* __restrict__ dst,
    int kv_stride,
    int nkv_heads,
    int head_dim,
    int steps,
    int batch,
    int arena_slot_stride,
    int cap_rows,
    int sink_rows
) {
    const int g = blockIdx.x;
    const int num_blocks = head_dim / 32;
    if (num_blocks <= 0) return;
    const int per_slot = steps * nkv_heads * num_blocks;
    const int total = batch * per_slot;
    if (g >= total) return;
    const int slot = g / per_slot;
    const int r = g - slot * per_slot;
    const int step = r / (nkv_heads * num_blocks);
    const int rem = r - step * nkv_heads * num_blocks;
    const int kh = rem / num_blocks;
    const int blk = rem - kh * num_blocks;
    const int past = past_dev[slot];

    const int abs_row = grim_kv_ring_row(past + step, cap_rows, sink_rows);
    bool _keep = true;
    for (int _j = step + 1; _j < steps; ++_j) {
        if (grim_kv_ring_row(past + _j, cap_rows, sink_rows) == abs_row) { _keep = false; break; }
    }
    if (!_keep) return;

    const long long src_base = ((long long)slot * steps + step) * kv_stride
                             + (long long)kh * head_dim + (long long)blk * 32;
    const long long row_bytes = (long long)nkv_heads * num_blocks * 20;
    const long long dst_base = (long long)slot * arena_slot_stride
                             + (long long)abs_row * row_bytes
                             + (long long)kh * num_blocks * 20
                             + (long long)blk * 20;
    const int e = threadIdx.x; // 0..31

    float val = v_in[src_base + e];
    float vmin = val;
    float vmax = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor(vmin, off));
        vmax = fmaxf(vmax, __shfl_xor(vmax, off));
    }
    float d = (vmax - vmin) / 15.0f;
    float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn((val - vmin) * inv_d);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    int q_hi = __shfl_down(q, 16);

    unsigned char* out_blk = dst + dst_base;
    if (e == 0) {
        __half dh = __float2half(d);
        __half mh = __float2half(vmin);
        __builtin_memcpy(out_blk, &dh, 2);
        __builtin_memcpy(out_blk + 2, &mh, 2);
    }
    if (e < 16) {
        out_blk[4 + e] = (unsigned char)((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
}

// K8V4 sparse/dense prefill: identical to grim_qkv_attention_wmma_q81_v2_sparse
// except V is decoded from Q4_1 (20 B/32 elems). When block_ids == nullptr, runs dense!
extern "C" __global__ void grim_qkv_attention_wmma_k8v4_v2(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    const int* __restrict__ block_ids, // nullptr => dense, else [n_q_tiles, num_kv_heads, k_keep]
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d, int k_keep,
    const float* __restrict__ v_sink0 // optional pinned F32 V[0] ([num_kv_heads, head_dim])
) {
    constexpr int BR = 16;
    constexpr int BC = 32;
    const int kv_head = blockIdx.y;
    const int qt = blockIdx.x;
    const int i0 = qt * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int h = kv_head * q_per_kv + wave;
    const int n_q8_blocks = head_dim >> 5;
    const int k_head_bytes = n_q8_blocks * 36;
    const int v_head_bytes = n_q8_blocks * 20;
    const long long k_row_bytes = (long long)num_kv_heads * k_head_bytes;
    const long long v_row_bytes = (long long)num_kv_heads * v_head_bytes;
    const int d_tiles = head_dim >> 4;

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[8 * BR][36];

    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float rmax[8], rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { rmax[r] = -1e30f; rsum[r] = 0.0f; }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int total_blocks = BC * n_q8_blocks;
    const int wave_max_abs_i = cache_offset + i0 + 15;
    const int n_iters = (block_ids != nullptr) ? k_keep : ((hi + BC - 1) / BC);
    const int* my_blks = (block_ids != nullptr) ? (block_ids + ((long long)qt * num_kv_heads + kv_head) * k_keep) : nullptr;

    for (int bi = 0; bi < n_iters; ++bi) {
        const int blk_id = (my_blks != nullptr) ? my_blks[bi] : bi;
        if (blk_id < 0) continue;
        const int j0 = blk_id * BC;
        if (j0 >= hi) continue;

        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int kj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (kj < hi) {
                const unsigned char* bp = k_arena + (long long)kj * k_row_bytes + (long long)kv_head * k_head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.k[c][blk * 32 + lane] = val;
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
            }
            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = i0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;
                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;
                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);
                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;
                sP[wave * BR + local_row][lane_r] = (_Float16)p0;
                sP[wave * BR + local_row][16 + lane_r] = (_Float16)p1;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        // Decode Q4_1 V (20 B/32 elems: [d: fp16][m: fp16][16 B u4])
        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int vj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (vj < hi) {
                if (vj == 0 && v_sink0 != nullptr) {
                    val = (_Float16)v_sink0[(long long)kv_head * head_dim + blk * 32 + lane];
                } else {
                    const unsigned char* bp = v_arena + (long long)vj * v_row_bytes + (long long)kv_head * v_head_bytes + blk * 20;
                    const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                    const float m_off = __half2float(*reinterpret_cast<const __half*>(bp + 2));
                    const unsigned char packed = bp[4 + (lane & 15)];
                    const int nib = (lane < 16) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
                    val = (_Float16)(d_scale * (float)nib + m_off);
                }
            }
            sKV.vt[blk * 32 + lane][c] = val;
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * BR + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if (i0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = i0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}

// K8V4 eager decode (seq_len == 1..2): 1 WG (256 threads) per Q head, Q8_1 K + Q4_1 V
extern "C" __global__ void grim_qkv_attention_k8v4_decode(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    const int qi = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (head_dim)
    if (qi >= seq_len || h >= num_heads || tid >= head_dim) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kvh = h / q_per_kv;
    const int n_q8 = head_dim >> 5;
    const int k_hb = n_q8 * 36;
    const int v_hb = n_q8 * 20;
    const long long k_rb = (long long)num_kv_heads * k_hb;
    const long long v_rb = (long long)num_kv_heads * v_hb;
    const int blk = tid >> 5;
    const int lane = tid & 31;
    const int hi = (cache_offset + qi + 1 < kv_seq_len) ? (cache_offset + qi + 1) : kv_seq_len;

    const float qv = q[((long long)qi * num_heads + h) * head_dim + tid];
    __shared__ float s_dot[256];
    float rmax = -1e30f;
    float rsum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < hi; ++t) {
        const unsigned char* kbp = k_arena + (long long)t * k_rb + (long long)kvh * k_hb + blk * 36;
        const float kd = __half2float(*reinterpret_cast<const __half*>(kbp));
        const float kv = kd * (float)reinterpret_cast<const signed char*>(kbp + 4)[lane];
        s_dot[tid] = qv * kv;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_dot[tid] += s_dot[tid + off];
            __syncthreads();
        }
        const float sc = s_dot[0] * inv_sqrt_d;
        const float m_new = fmaxf(rmax, sc);
        const float alpha = (rmax > -1e20f) ? expf(rmax - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        rmax = m_new;
        rsum = rsum * alpha + p;

        const unsigned char* vbp = v_arena + (long long)t * v_rb + (long long)kvh * v_hb + blk * 20;
        const float vd = __half2float(*reinterpret_cast<const __half*>(vbp));
        const float vm = __half2float(*reinterpret_cast<const __half*>(vbp + 2));
        const unsigned char vp = vbp[4 + (lane & 15)];
        const int nib = (lane < 16) ? (vp & 0x0F) : ((vp >> 4) & 0x0F);
        const float vv = vd * (float)nib + vm;
        acc = acc * alpha + p * vv;
        __syncthreads();
    }
    const float inv_s = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
    out[((long long)qi * num_heads + h) * head_dim + tid] = acc * inv_s;
}

// K8V4 eager row quantizer for V: Q4_1 (20 bytes per 32 values: [d: fp16][m: fp16][16 B u4])
extern "C" __global__ void grim_kv_quantize_rows_q41(
    const float* __restrict__ src,
    long long src_off,
    unsigned char* __restrict__ dst,
    long long dst_off,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim
) {
    const int g = blockIdx.x;
    const int num_blocks = head_dim >> 5;
    const int total = n_rows * nkv_heads * num_blocks;
    if (g >= total) return;
    const int row = g / (nkv_heads * num_blocks);
    const int rem = g - row * (nkv_heads * num_blocks);
    const int kh = rem / num_blocks;
    const int blk = rem - kh * num_blocks;
    const int e = threadIdx.x; // 0..31

    const long long s_idx = src_off + (long long)row * kv_stride + (long long)kh * head_dim + (long long)blk * 32 + e;
    const float val = src[s_idx];
    float vmin = val;
    float vmax = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor(vmin, off));
        vmax = fmaxf(vmax, __shfl_xor(vmax, off));
    }
    const float d = (vmax - vmin) / 15.0f;
    const float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn((val - vmin) * inv_d);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    const int q_hi = __shfl_down(q, 16);

    const long long row_bytes = (long long)nkv_heads * num_blocks * 20;
    unsigned char* out_blk = dst + dst_off + (long long)row * row_bytes + ((long long)kh * num_blocks + blk) * 20;
    if (e == 0) {
        __half dh = __float2half(d);
        __half mh = __float2half(vmin);
        __builtin_memcpy(out_blk, &dh, 2);
        __builtin_memcpy(out_blk + 2, &mh, 2);
    }
    if (e < 16) {
        out_blk[4 + e] = (unsigned char)((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
}

// Capture-safe Q4_1 V row quantizer: destination row from DEVICE scalars
// (`scalars[1]` = cache_offset). Same 20-byte block encode as the eager kernel.
extern "C" __global__ void grim_kv_quantize_rows_q41_devidx(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    const int* __restrict__ scalars,
    int n_rows,
    int kv_stride,
    int nkv_heads,
    int head_dim
) {
    const int g = blockIdx.x;
    const int num_blocks = head_dim >> 5;
    const int total = n_rows * nkv_heads * num_blocks;
    if (g >= total) return;
    const int row = g / (nkv_heads * num_blocks);
    const int rem = g - row * (nkv_heads * num_blocks);
    const int kh = rem / num_blocks;
    const int blk = rem - kh * num_blocks;
    const int e = threadIdx.x; // 0..31
    const int dst_row = scalars[1];

    const long long s_idx = (long long)row * kv_stride + (long long)kh * head_dim
                          + (long long)blk * 32 + e;
    const float val = src[s_idx];
    float vmin = val;
    float vmax = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor(vmin, off));
        vmax = fmaxf(vmax, __shfl_xor(vmax, off));
    }
    const float d = (vmax - vmin) / 15.0f;
    const float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn((val - vmin) * inv_d);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    const int q_hi = __shfl_down(q, 16);

    const long long row_bytes = (long long)nkv_heads * num_blocks * 20;
    unsigned char* out_blk = dst + (long long)(dst_row + row) * row_bytes
                           + ((long long)kh * num_blocks + blk) * 20;
    if (e == 0) {
        __half dh = __float2half(d);
        __half mh = __float2half(vmin);
        __builtin_memcpy(out_blk, &dh, 2);
        __builtin_memcpy(out_blk + 2, &mh, 2);
    }
    if (e < 16) {
        out_blk[4 + e] = (unsigned char)((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
}
// Q8_1 K (288 B/head = 18 uint4) + Q4_1 V (160 B/head), 6:1 GQA shared in LDS.
// Uses Q8_1 Q quantization + __builtin_amdgcn_sdot4 for Q*K and Lazy-V (skips V
// global load + Q4_1 unpack whenever max_m(score[m] - rmax[m]) <= -12.0f).
extern "C" __global__ void grim_qkv_attention_dev_k8v4_gqa_splitk(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int split_k,
    int triangle_sink,
    int triangle_window
) {
    constexpr int HD = 256;
    constexpr int K_HEAD_BYTES = 288; // (256 / 32) * 36
    constexpr int V_HEAD_BYTES = 160; // (256 / 32) * 20
    constexpr int JT = 8;
    constexpr int MAX_Q_PER_WAVE = 3;

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;        // 0..7 (8 blocks of 32)
    const int sub = (lane & 3) * 8;   // 0, 8, 16, 24 (8 elems per lane)

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const int total = *total_dev + steps;
    const long long k_row_bytes = (long long)num_kv_heads * K_HEAD_BYTES;
    const long long v_row_bytes = (long long)num_kv_heads * V_HEAD_BYTES;
    const int total_h = seq_len * num_heads;

    int qpack0[MAX_Q_PER_WAVE];
    int qpack1[MAX_Q_PER_WAVE];
    float qd[MAX_Q_PER_WAVE];
    float acc[MAX_Q_PER_WAVE][8];
    // Folded V offset (Q4_1 min): mv is one value per 32-element block and
    // this lane owns 8 elements of a single block, so sum_j p_j*mv is ONE
    // scalar per row instead of 8 per-key adds. Added into the partial at
    // the end; algebra: V = dv*q + mv  =>  sum p*V = sum p*dv*q + sum p*mv.
    float acc_off[MAX_Q_PER_WAVE];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int q_hi[MAX_Q_PER_WAVE];
    // Per-row KV bounds. Row qr is causally at kv_len = q_hi[m], so its split
    // partition is derived from ITS OWN length: the partial-softmax triple this
    // row produces in split s is then exactly the one an M=1 launch at
    // q_hi[m] produces in split s, and the combine reproduces the M=1 row
    // bitwise. A partition shared over `total` (the LAST row's length) shifts
    // every earlier row's split boundaries, so only row M-1 matched M=1.
    int js[MAX_Q_PER_WAVE];
    int je[MAX_Q_PER_WAVE];
    int j_lo = total;
    int j_hi = 0;

    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        acc_off[m] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[m][e] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            q_hi[m] = total - (seq_len - 1 - qr);
            {
                const int b_r = q_hi[m] / split_k;
                const int r_r = q_hi[m] % split_k;
                js[m] = split_id * b_r + (split_id < r_r ? split_id : r_r);
                je[m] = js[m] + b_r + (split_id < r_r ? 1 : 0);
                if (js[m] < j_lo) j_lo = js[m];
                if (je[m] > j_hi) j_hi = je[m];
            }
            const float* q_row = q + ((long long)qr * num_heads + h) * HD + blk * 32 + sub;
            float qv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                qv[e] = q_row[e];
                amax = fmaxf(amax, fabsf(qv[e]));
            }
            // Reduce amax across the 4 lanes owning this 32-element block.
            amax = fmaxf(amax, __shfl_xor(amax, 1));
            amax = fmaxf(amax, __shfl_xor(amax, 2));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qd[m] = d * inv_sqrt_d; // K scale fold: per-row constant, applied once here
            unsigned int p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int q0 = __float2int_rn(qv[e] * inv_d);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                p0 |= ((unsigned int)(q0 & 0xFF)) << (e * 8);
                int q1 = __float2int_rn(qv[e + 4] * inv_d);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                p1 |= ((unsigned int)(q1 & 0xFF)) << (e * 8);
            }
            qpack0[m] = (int)p0;
            qpack1[m] = (int)p1;
        } else {
            q_hi[m] = -1;
            js[m] = 0;
            je[m] = 0;
            qpack0[m] = 0;
            qpack1[m] = 0;
            qd[m] = 0.0f;
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }

    // K rows are read straight from the arena: LDS staging (both uint4 and
    // 32-bit word stores) was measured reading bytes that did not match what
    // it had staged - a fixed (split, row) slot produced different scores
    // across identical launches even under __syncthreads - so the shared
    // memory hop is removed rather than debugged around.
    for (int j0 = j_lo; j0 < j_hi; j0 += JT) {
        const int jt_cnt = (j0 + JT <= j_hi) ? JT : (j_hi - j0);
        for (int t = 0; t < jt_cnt; ++t) {
            const int cur_j = j0 + t;
            const unsigned char* kb = k_arena
                + (long long)cur_j * k_row_bytes
                + (long long)kv_head * K_HEAD_BYTES
                + blk * 36;
            const float dk = __half2float(*reinterpret_cast<const __half*>(kb));
            const int k0 = *reinterpret_cast<const int*>(kb + 4 + sub);
            const int k1 = *reinterpret_cast<const int*>(kb + 8 + sub);

            float scores[MAX_Q_PER_WAVE];
            bool wave_need_v = false;
            #pragma unroll
            for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                if (cur_j < js[m] || cur_j >= je[m]) {
                    scores[m] = -1e30f;
                    continue;
                }
                if ((triangle_sink > 0 || triangle_window > 0)
                    && cur_j >= triangle_sink
                    && cur_j < (q_hi[m] - 1) - triangle_window + 1) {
                    scores[m] = -1e30f;
                    continue;
                }
                int idot = __builtin_amdgcn_sudot4(true, qpack0[m], true, k0, 0, false);
                idot = __builtin_amdgcn_sudot4(true, qpack1[m], true, k1, idot, false);
                float partial = (float)idot * (qd[m] * dk);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) partial += __shfl_xor(partial, off);
                const float sc = partial; // inv_sqrt_d folded into qd[m]
                scores[m] = sc;
                if (sc - rmax[m] > -12.0f) wave_need_v = true;
            }

            if (wave_need_v) {
                const unsigned char* vb = v_arena + (long long)cur_j * v_row_bytes
                                        + (long long)kv_head * V_HEAD_BYTES + blk * 20;
                const float dv = __half2float(*reinterpret_cast<const __half*>(vb));
                const float mv = __half2float(*reinterpret_cast<const __half*>(vb + 2));
                const int byte_off = sub & 15;
                const int sh = (sub >= 16) ? 4 : 0;
                const unsigned int w0 = *reinterpret_cast<const unsigned int*>(vb + 4 + byte_off);
                const unsigned int w1 = *reinterpret_cast<const unsigned int*>(vb + 8 + byte_off);
                float vq[8];
                vq[0] = (float)((w0 >> (0 + sh)) & 0xFu);
                vq[1] = (float)((w0 >> (8 + sh)) & 0xFu);
                vq[2] = (float)((w0 >> (16 + sh)) & 0xFu);
                vq[3] = (float)((w0 >> (24 + sh)) & 0xFu);
                vq[4] = (float)((w1 >> (0 + sh)) & 0xFu);
                vq[5] = (float)((w1 >> (8 + sh)) & 0xFu);
                vq[6] = (float)((w1 >> (16 + sh)) & 0xFu);
                vq[7] = (float)((w1 >> (24 + sh)) & 0xFu);
                #pragma unroll
                for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                    if (cur_j < js[m] || cur_j >= je[m]) continue;
                    const float sc = scores[m];
                    if (sc - rmax[m] <= -12.0f) continue;
                    // Monotone max: one of the two exponentials is expf(0)=1 exactly,
                    // and sc/rmax are wave-uniform, so the branch is uniform too.
                    // Bit-identical to the unconditional form.
                    float sa, sb;
                    if (sc > rmax[m]) {
                        sb = 1.0f;
                        sa = expf(rmax[m] - sc);
                        rmax[m] = sc;
                    } else {
                        sa = 1.0f;
                        sb = expf(sc - rmax[m]);
                    }
                    rsum[m] = rsum[m] * sa + sb;
                    const float w = sb * dv;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[m][e] = acc[m][e] * sa + w * vq[e];
                    acc_off[m] = acc_off[m] * sa + sb * mv;
                }
            }
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int g_h = qr * num_heads + h;
        const int slot_idx = split_id * total_h + g_h;
        float* po = partial_out + (long long)slot_idx * HD + blk * 32 + sub;
        #pragma unroll
        for (int e = 0; e < 8; ++e) po[e] = acc[m][e] + acc_off[m];
        if (lane == 0) {
            partial_max[slot_idx] = rmax[m];
            partial_sum[slot_idx] = rsum[m];
        }
    }
}

// Phase 3: Build per-page (BC=32) int8 K min/max + f16 page scale from Q8_1 k_arena once at adoption.
// Halves Quest decode metadata VRAM (16 MiB/layer vs 32 MiB/layer, -128 MiB/card at 262k).
// Grid: (n_blocks, num_kv_heads, 1), Block: (256, 1, 1).
extern "C" __global__ void grim_qkv_attention_dev_k6v4_gqa_splitk_hd64(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int split_k,
    int triangle_sink,
    int triangle_window
) {
    constexpr int HD = 64;
    constexpr int K_HEAD_BYTES = 56; // (64 / 32) * 28 (K6V4)
    constexpr int V_HEAD_BYTES = 40; // (64 / 32) * 20
    constexpr int JT = 8;
    constexpr int MAX_Q_PER_WAVE = 3;

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;        // 0..7 (8 blocks of 32)
    // head_dim < 256 leaves lanes past the last 32-block idle: they must
    // contribute zero and never address (or store) past the head.
    const bool blk_live = blk < (HD / 32);
    const int blk_c = blk_live ? blk : 0;
    const int sub = (lane & 3) * 8;   // 0, 8, 16, 24 (8 elems per lane)

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const int total = *total_dev + steps;
    const long long k_row_bytes = (long long)num_kv_heads * K_HEAD_BYTES;
    const long long v_row_bytes = (long long)num_kv_heads * V_HEAD_BYTES;
    const int total_h = seq_len * num_heads;

    int qpack0[MAX_Q_PER_WAVE];
    int qpack1[MAX_Q_PER_WAVE];
    float qd[MAX_Q_PER_WAVE];
    float acc[MAX_Q_PER_WAVE][8];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int q_hi[MAX_Q_PER_WAVE];
    // Per-row KV bounds. Row qr is causally at kv_len = q_hi[m], so its split
    // partition is derived from ITS OWN length: the partial-softmax triple this
    // row produces in split s is then exactly the one an M=1 launch at
    // q_hi[m] produces in split s, and the combine reproduces the M=1 row
    // bitwise. A partition shared over `total` (the LAST row's length) shifts
    // every earlier row's split boundaries, so only row M-1 matched M=1.
    int js[MAX_Q_PER_WAVE];
    int je[MAX_Q_PER_WAVE];
    int j_lo = total;
    int j_hi = 0;

    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[m][e] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            q_hi[m] = total - (seq_len - 1 - qr);
            {
                const int b_r = q_hi[m] / split_k;
                const int r_r = q_hi[m] % split_k;
                js[m] = split_id * b_r + (split_id < r_r ? split_id : r_r);
                je[m] = js[m] + b_r + (split_id < r_r ? 1 : 0);
                if (js[m] < j_lo) j_lo = js[m];
                if (je[m] > j_hi) j_hi = je[m];
            }
            const float* q_row = q + ((long long)qr * num_heads + h) * HD + blk_c * 32 + sub;
            float qv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                qv[e] = q_row[e];
                amax = fmaxf(amax, fabsf(qv[e]));
            }
            // Reduce amax across the 4 lanes owning this 32-element block.
            amax = fmaxf(amax, __shfl_xor(amax, 1));
            amax = fmaxf(amax, __shfl_xor(amax, 2));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qd[m] = d;
            if (!blk_live) { qpack0[m] = 0; qpack1[m] = 0; qd[m] = 0.0f; }
            unsigned int p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int q0 = __float2int_rn(qv[e] * inv_d);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                p0 |= ((unsigned int)(q0 & 0xFF)) << (e * 8);
                int q1 = __float2int_rn(qv[e + 4] * inv_d);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                p1 |= ((unsigned int)(q1 & 0xFF)) << (e * 8);
            }
            qpack0[m] = (int)p0;
            qpack1[m] = (int)p1;
        } else {
            q_hi[m] = -1;
            js[m] = 0;
            je[m] = 0;
            qpack0[m] = 0;
            qpack1[m] = 0;
            qd[m] = 0.0f;
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }

    // K rows are read straight from the arena: LDS staging (both uint4 and
    // 32-bit word stores) was measured reading bytes that did not match what
    // it had staged - a fixed (split, row) slot produced different scores
    // across identical launches even under __syncthreads - so the shared
    // memory hop is removed rather than debugged around.
    for (int j0 = j_lo; j0 < j_hi; j0 += JT) {
        const int jt_cnt = (j0 + JT <= j_hi) ? JT : (j_hi - j0);
        for (int t = 0; t < jt_cnt; ++t) {
            const int cur_j = j0 + t;
            const unsigned char* kb = k_arena
                + (long long)cur_j * k_row_bytes
                + (long long)kv_head * K_HEAD_BYTES
                + blk_c * 28;
            float dk = __half2float(*reinterpret_cast<const __half*>(kb));
            // K6V4: lane's 8 codes are 6 bytes at +4+6*(sub/8); expand to the
            // two int8 words the sudot4 sequence below consumes.
            const unsigned char* cp = kb + 4 + 6 * (sub >> 3);
            unsigned int w0 = 0u, w1 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int bit = 6 * i;
                const int bi = bit >> 3;
                const int sh = bit & 7;
                unsigned int raw = ((unsigned int)cp[bi]) >> sh;
                if (sh > 2) raw |= ((unsigned int)cp[bi + 1]) << (8 - sh);
                const int c6 = (int)(raw & 0x3Fu);
                const int c = (c6 >= 32) ? (c6 - 64) : c6;
                if (i < 4) w0 |= ((unsigned int)(unsigned char)(signed char)c) << (8 * i);
                else       w1 |= ((unsigned int)(unsigned char)(signed char)c) << (8 * (i - 4));
            }
            int k0 = (int)w0;
            int k1 = (int)w1;
            if (!blk_live) { dk = 0.0f; k0 = 0; k1 = 0; }

            float scores[MAX_Q_PER_WAVE];
            bool wave_need_v = false;
            #pragma unroll
            for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                if (cur_j < js[m] || cur_j >= je[m]) {
                    scores[m] = -1e30f;
                    continue;
                }
                if ((triangle_sink > 0 || triangle_window > 0)
                    && cur_j >= triangle_sink
                    && cur_j < (q_hi[m] - 1) - triangle_window + 1) {
                    scores[m] = -1e30f;
                    continue;
                }
                int idot = __builtin_amdgcn_sudot4(true, qpack0[m], true, k0, 0, false);
                idot = __builtin_amdgcn_sudot4(true, qpack1[m], true, k1, idot, false);
                float partial = (float)idot * (qd[m] * dk);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) partial += __shfl_xor(partial, off);
                const float sc = partial * inv_sqrt_d;
                scores[m] = sc;
                if (sc - rmax[m] > -12.0f) wave_need_v = true;
            }

            if (wave_need_v) {
                const unsigned char* vb = v_arena + (long long)cur_j * v_row_bytes
                                        + (long long)kv_head * V_HEAD_BYTES + blk_c * 20;
                const float dv = __half2float(*reinterpret_cast<const __half*>(vb));
                const float mv = __half2float(*reinterpret_cast<const __half*>(vb + 2));
                const int byte_off = sub & 15;
                const int sh = (sub >= 16) ? 4 : 0;
                const unsigned int w0 = *reinterpret_cast<const unsigned int*>(vb + 4 + byte_off);
                const unsigned int w1 = *reinterpret_cast<const unsigned int*>(vb + 8 + byte_off);
                float vv[8];
                vv[0] = dv * (float)((w0 >> (0 + sh)) & 0xFu) + mv;
                vv[1] = dv * (float)((w0 >> (8 + sh)) & 0xFu) + mv;
                vv[2] = dv * (float)((w0 >> (16 + sh)) & 0xFu) + mv;
                vv[3] = dv * (float)((w0 >> (24 + sh)) & 0xFu) + mv;
                vv[4] = dv * (float)((w1 >> (0 + sh)) & 0xFu) + mv;
                vv[5] = dv * (float)((w1 >> (8 + sh)) & 0xFu) + mv;
                vv[6] = dv * (float)((w1 >> (16 + sh)) & 0xFu) + mv;
                vv[7] = dv * (float)((w1 >> (24 + sh)) & 0xFu) + mv;
                if (!blk_live) { for (int e = 0; e < 8; ++e) vv[e] = 0.0f; }

                #pragma unroll
                for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                    if (cur_j < js[m] || cur_j >= je[m]) continue;
                    const float sc = scores[m];
                    if (sc - rmax[m] <= -12.0f) continue;
                    const float m_new = fmaxf(rmax[m], sc);
                    const float sa = expf(rmax[m] - m_new);
                    const float sb = expf(sc - m_new);
                    rmax[m] = m_new;
                    rsum[m] = rsum[m] * sa + sb;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[m][e] = acc[m][e] * sa + sb * vv[e];
                }
            }
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int g_h = qr * num_heads + h;
        const int slot_idx = split_id * total_h + g_h;
        float* po = partial_out + (long long)slot_idx * HD + blk_c * 32 + sub;
        if (blk_live) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) po[e] = acc[m][e];
        }
        if (lane == 0) {
            partial_max[slot_idx] = rmax[m];
            partial_sum[slot_idx] = rsum[m];
        }
    }
}

// Phase 3: Build per-page (BC=32) int8 K min/max + f16 page scale from Q8_1 k_arena once at adoption.
// Halves Quest decode metadata VRAM (16 MiB/layer vs 32 MiB/layer, -128 MiB/card at 262k).
// Grid: (n_blocks, num_kv_heads, 1), Block: (256, 1, 1).

extern "C" __global__ void grim_qkv_attention_dev_k6v4_gqa_splitk_hd128(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int split_k,
    int triangle_sink,
    int triangle_window
) {
    constexpr int HD = 128;
    constexpr int K_HEAD_BYTES = 112; // (128 / 32) * 28 (K6V4)
    constexpr int V_HEAD_BYTES = 80; // (128 / 32) * 20
    constexpr int JT = 8;
    constexpr int MAX_Q_PER_WAVE = 3;

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;        // 0..7 (8 blocks of 32)
    // head_dim < 256 leaves lanes past the last 32-block idle: they must
    // contribute zero and never address (or store) past the head.
    const bool blk_live = blk < (HD / 32);
    const int blk_c = blk_live ? blk : 0;
    const int sub = (lane & 3) * 8;   // 0, 8, 16, 24 (8 elems per lane)

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const int total = *total_dev + steps;
    const long long k_row_bytes = (long long)num_kv_heads * K_HEAD_BYTES;
    const long long v_row_bytes = (long long)num_kv_heads * V_HEAD_BYTES;
    const int total_h = seq_len * num_heads;

    int qpack0[MAX_Q_PER_WAVE];
    int qpack1[MAX_Q_PER_WAVE];
    float qd[MAX_Q_PER_WAVE];
    float acc[MAX_Q_PER_WAVE][8];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int q_hi[MAX_Q_PER_WAVE];
    // Per-row KV bounds. Row qr is causally at kv_len = q_hi[m], so its split
    // partition is derived from ITS OWN length: the partial-softmax triple this
    // row produces in split s is then exactly the one an M=1 launch at
    // q_hi[m] produces in split s, and the combine reproduces the M=1 row
    // bitwise. A partition shared over `total` (the LAST row's length) shifts
    // every earlier row's split boundaries, so only row M-1 matched M=1.
    int js[MAX_Q_PER_WAVE];
    int je[MAX_Q_PER_WAVE];
    int j_lo = total;
    int j_hi = 0;

    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[m][e] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            q_hi[m] = total - (seq_len - 1 - qr);
            {
                const int b_r = q_hi[m] / split_k;
                const int r_r = q_hi[m] % split_k;
                js[m] = split_id * b_r + (split_id < r_r ? split_id : r_r);
                je[m] = js[m] + b_r + (split_id < r_r ? 1 : 0);
                if (js[m] < j_lo) j_lo = js[m];
                if (je[m] > j_hi) j_hi = je[m];
            }
            const float* q_row = q + ((long long)qr * num_heads + h) * HD + blk_c * 32 + sub;
            float qv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                qv[e] = q_row[e];
                amax = fmaxf(amax, fabsf(qv[e]));
            }
            // Reduce amax across the 4 lanes owning this 32-element block.
            amax = fmaxf(amax, __shfl_xor(amax, 1));
            amax = fmaxf(amax, __shfl_xor(amax, 2));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qd[m] = d;
            if (!blk_live) { qpack0[m] = 0; qpack1[m] = 0; qd[m] = 0.0f; }
            unsigned int p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int q0 = __float2int_rn(qv[e] * inv_d);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                p0 |= ((unsigned int)(q0 & 0xFF)) << (e * 8);
                int q1 = __float2int_rn(qv[e + 4] * inv_d);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                p1 |= ((unsigned int)(q1 & 0xFF)) << (e * 8);
            }
            qpack0[m] = (int)p0;
            qpack1[m] = (int)p1;
        } else {
            q_hi[m] = -1;
            js[m] = 0;
            je[m] = 0;
            qpack0[m] = 0;
            qpack1[m] = 0;
            qd[m] = 0.0f;
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }

    // K rows are read straight from the arena: LDS staging (both uint4 and
    // 32-bit word stores) was measured reading bytes that did not match what
    // it had staged - a fixed (split, row) slot produced different scores
    // across identical launches even under __syncthreads - so the shared
    // memory hop is removed rather than debugged around.
    for (int j0 = j_lo; j0 < j_hi; j0 += JT) {
        const int jt_cnt = (j0 + JT <= j_hi) ? JT : (j_hi - j0);
        for (int t = 0; t < jt_cnt; ++t) {
            const int cur_j = j0 + t;
            const unsigned char* kb = k_arena
                + (long long)cur_j * k_row_bytes
                + (long long)kv_head * K_HEAD_BYTES
                + blk_c * 28;
            float dk = __half2float(*reinterpret_cast<const __half*>(kb));
            // K6V4: lane's 8 codes are 6 bytes at +4+6*(sub/8); expand to the
            // two int8 words the sudot4 sequence below consumes.
            const unsigned char* cp = kb + 4 + 6 * (sub >> 3);
            unsigned int w0 = 0u, w1 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int bit = 6 * i;
                const int bi = bit >> 3;
                const int sh = bit & 7;
                unsigned int raw = ((unsigned int)cp[bi]) >> sh;
                if (sh > 2) raw |= ((unsigned int)cp[bi + 1]) << (8 - sh);
                const int c6 = (int)(raw & 0x3Fu);
                const int c = (c6 >= 32) ? (c6 - 64) : c6;
                if (i < 4) w0 |= ((unsigned int)(unsigned char)(signed char)c) << (8 * i);
                else       w1 |= ((unsigned int)(unsigned char)(signed char)c) << (8 * (i - 4));
            }
            int k0 = (int)w0;
            int k1 = (int)w1;
            if (!blk_live) { dk = 0.0f; k0 = 0; k1 = 0; }

            float scores[MAX_Q_PER_WAVE];
            bool wave_need_v = false;
            #pragma unroll
            for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                if (cur_j < js[m] || cur_j >= je[m]) {
                    scores[m] = -1e30f;
                    continue;
                }
                if ((triangle_sink > 0 || triangle_window > 0)
                    && cur_j >= triangle_sink
                    && cur_j < (q_hi[m] - 1) - triangle_window + 1) {
                    scores[m] = -1e30f;
                    continue;
                }
                int idot = __builtin_amdgcn_sudot4(true, qpack0[m], true, k0, 0, false);
                idot = __builtin_amdgcn_sudot4(true, qpack1[m], true, k1, idot, false);
                float partial = (float)idot * (qd[m] * dk);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) partial += __shfl_xor(partial, off);
                const float sc = partial * inv_sqrt_d;
                scores[m] = sc;
                if (sc - rmax[m] > -12.0f) wave_need_v = true;
            }

            if (wave_need_v) {
                const unsigned char* vb = v_arena + (long long)cur_j * v_row_bytes
                                        + (long long)kv_head * V_HEAD_BYTES + blk_c * 20;
                const float dv = __half2float(*reinterpret_cast<const __half*>(vb));
                const float mv = __half2float(*reinterpret_cast<const __half*>(vb + 2));
                const int byte_off = sub & 15;
                const int sh = (sub >= 16) ? 4 : 0;
                const unsigned int w0 = *reinterpret_cast<const unsigned int*>(vb + 4 + byte_off);
                const unsigned int w1 = *reinterpret_cast<const unsigned int*>(vb + 8 + byte_off);
                float vv[8];
                vv[0] = dv * (float)((w0 >> (0 + sh)) & 0xFu) + mv;
                vv[1] = dv * (float)((w0 >> (8 + sh)) & 0xFu) + mv;
                vv[2] = dv * (float)((w0 >> (16 + sh)) & 0xFu) + mv;
                vv[3] = dv * (float)((w0 >> (24 + sh)) & 0xFu) + mv;
                vv[4] = dv * (float)((w1 >> (0 + sh)) & 0xFu) + mv;
                vv[5] = dv * (float)((w1 >> (8 + sh)) & 0xFu) + mv;
                vv[6] = dv * (float)((w1 >> (16 + sh)) & 0xFu) + mv;
                vv[7] = dv * (float)((w1 >> (24 + sh)) & 0xFu) + mv;
                if (!blk_live) { for (int e = 0; e < 8; ++e) vv[e] = 0.0f; }

                #pragma unroll
                for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                    if (cur_j < js[m] || cur_j >= je[m]) continue;
                    const float sc = scores[m];
                    if (sc - rmax[m] <= -12.0f) continue;
                    const float m_new = fmaxf(rmax[m], sc);
                    const float sa = expf(rmax[m] - m_new);
                    const float sb = expf(sc - m_new);
                    rmax[m] = m_new;
                    rsum[m] = rsum[m] * sa + sb;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[m][e] = acc[m][e] * sa + sb * vv[e];
                }
            }
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int g_h = qr * num_heads + h;
        const int slot_idx = split_id * total_h + g_h;
        float* po = partial_out + (long long)slot_idx * HD + blk_c * 32 + sub;
        if (blk_live) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) po[e] = acc[m][e];
        }
        if (lane == 0) {
            partial_max[slot_idx] = rmax[m];
            partial_sum[slot_idx] = rsum[m];
        }
    }
}

// Phase 3: Build per-page (BC=32) int8 K min/max + f16 page scale from Q8_1 k_arena once at adoption.
// Halves Quest decode metadata VRAM (16 MiB/layer vs 32 MiB/layer, -128 MiB/card at 262k).
// Grid: (n_blocks, num_kv_heads, 1), Block: (256, 1, 1).

extern "C" __global__ void grim_qkv_attention_dev_k6v4_gqa_splitk_hd256(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int split_k,
    int triangle_sink,
    int triangle_window
) {
    constexpr int HD = 256;
    constexpr int K_HEAD_BYTES = 224; // (256 / 32) * 28 (K6V4)
    constexpr int V_HEAD_BYTES = 160; // (256 / 32) * 20
    constexpr int JT = 8;
    constexpr int MAX_Q_PER_WAVE = 3;

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;        // 0..7 (8 blocks of 32)
    // head_dim < 256 leaves lanes past the last 32-block idle: they must
    // contribute zero and never address (or store) past the head.
    const bool blk_live = blk < (HD / 32);
    const int blk_c = blk_live ? blk : 0;
    const int sub = (lane & 3) * 8;   // 0, 8, 16, 24 (8 elems per lane)

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const int total = *total_dev + steps;
    const long long k_row_bytes = (long long)num_kv_heads * K_HEAD_BYTES;
    const long long v_row_bytes = (long long)num_kv_heads * V_HEAD_BYTES;
    const int total_h = seq_len * num_heads;

    int qpack0[MAX_Q_PER_WAVE];
    int qpack1[MAX_Q_PER_WAVE];
    float qd[MAX_Q_PER_WAVE];
    float acc[MAX_Q_PER_WAVE][8];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int q_hi[MAX_Q_PER_WAVE];
    // Per-row KV bounds. Row qr is causally at kv_len = q_hi[m], so its split
    // partition is derived from ITS OWN length: the partial-softmax triple this
    // row produces in split s is then exactly the one an M=1 launch at
    // q_hi[m] produces in split s, and the combine reproduces the M=1 row
    // bitwise. A partition shared over `total` (the LAST row's length) shifts
    // every earlier row's split boundaries, so only row M-1 matched M=1.
    int js[MAX_Q_PER_WAVE];
    int je[MAX_Q_PER_WAVE];
    int j_lo = total;
    int j_hi = 0;

    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[m][e] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            q_hi[m] = total - (seq_len - 1 - qr);
            {
                const int b_r = q_hi[m] / split_k;
                const int r_r = q_hi[m] % split_k;
                js[m] = split_id * b_r + (split_id < r_r ? split_id : r_r);
                je[m] = js[m] + b_r + (split_id < r_r ? 1 : 0);
                if (js[m] < j_lo) j_lo = js[m];
                if (je[m] > j_hi) j_hi = je[m];
            }
            const float* q_row = q + ((long long)qr * num_heads + h) * HD + blk_c * 32 + sub;
            float qv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                qv[e] = q_row[e];
                amax = fmaxf(amax, fabsf(qv[e]));
            }
            // Reduce amax across the 4 lanes owning this 32-element block.
            amax = fmaxf(amax, __shfl_xor(amax, 1));
            amax = fmaxf(amax, __shfl_xor(amax, 2));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qd[m] = d;
            if (!blk_live) { qpack0[m] = 0; qpack1[m] = 0; qd[m] = 0.0f; }
            unsigned int p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int q0 = __float2int_rn(qv[e] * inv_d);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                p0 |= ((unsigned int)(q0 & 0xFF)) << (e * 8);
                int q1 = __float2int_rn(qv[e + 4] * inv_d);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                p1 |= ((unsigned int)(q1 & 0xFF)) << (e * 8);
            }
            qpack0[m] = (int)p0;
            qpack1[m] = (int)p1;
        } else {
            q_hi[m] = -1;
            js[m] = 0;
            je[m] = 0;
            qpack0[m] = 0;
            qpack1[m] = 0;
            qd[m] = 0.0f;
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }

    // K rows are read straight from the arena: LDS staging (both uint4 and
    // 32-bit word stores) was measured reading bytes that did not match what
    // it had staged - a fixed (split, row) slot produced different scores
    // across identical launches even under __syncthreads - so the shared
    // memory hop is removed rather than debugged around.
    for (int j0 = j_lo; j0 < j_hi; j0 += JT) {
        const int jt_cnt = (j0 + JT <= j_hi) ? JT : (j_hi - j0);
        for (int t = 0; t < jt_cnt; ++t) {
            const int cur_j = j0 + t;
            const unsigned char* kb = k_arena
                + (long long)cur_j * k_row_bytes
                + (long long)kv_head * K_HEAD_BYTES
                + blk_c * 28;
            float dk = __half2float(*reinterpret_cast<const __half*>(kb));
            // K6V4: lane's 8 codes are 6 bytes at +4+6*(sub/8); expand to the
            // two int8 words the sudot4 sequence below consumes.
            const unsigned char* cp = kb + 4 + 6 * (sub >> 3);
            unsigned int w0 = 0u, w1 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int bit = 6 * i;
                const int bi = bit >> 3;
                const int sh = bit & 7;
                unsigned int raw = ((unsigned int)cp[bi]) >> sh;
                if (sh > 2) raw |= ((unsigned int)cp[bi + 1]) << (8 - sh);
                const int c6 = (int)(raw & 0x3Fu);
                const int c = (c6 >= 32) ? (c6 - 64) : c6;
                if (i < 4) w0 |= ((unsigned int)(unsigned char)(signed char)c) << (8 * i);
                else       w1 |= ((unsigned int)(unsigned char)(signed char)c) << (8 * (i - 4));
            }
            int k0 = (int)w0;
            int k1 = (int)w1;
            if (!blk_live) { dk = 0.0f; k0 = 0; k1 = 0; }

            float scores[MAX_Q_PER_WAVE];
            bool wave_need_v = false;
            #pragma unroll
            for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                if (cur_j < js[m] || cur_j >= je[m]) {
                    scores[m] = -1e30f;
                    continue;
                }
                if ((triangle_sink > 0 || triangle_window > 0)
                    && cur_j >= triangle_sink
                    && cur_j < (q_hi[m] - 1) - triangle_window + 1) {
                    scores[m] = -1e30f;
                    continue;
                }
                int idot = __builtin_amdgcn_sudot4(true, qpack0[m], true, k0, 0, false);
                idot = __builtin_amdgcn_sudot4(true, qpack1[m], true, k1, idot, false);
                float partial = (float)idot * (qd[m] * dk);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) partial += __shfl_xor(partial, off);
                const float sc = partial * inv_sqrt_d;
                scores[m] = sc;
                if (sc - rmax[m] > -12.0f) wave_need_v = true;
            }

            if (wave_need_v) {
                const unsigned char* vb = v_arena + (long long)cur_j * v_row_bytes
                                        + (long long)kv_head * V_HEAD_BYTES + blk_c * 20;
                const float dv = __half2float(*reinterpret_cast<const __half*>(vb));
                const float mv = __half2float(*reinterpret_cast<const __half*>(vb + 2));
                const int byte_off = sub & 15;
                const int sh = (sub >= 16) ? 4 : 0;
                const unsigned int w0 = *reinterpret_cast<const unsigned int*>(vb + 4 + byte_off);
                const unsigned int w1 = *reinterpret_cast<const unsigned int*>(vb + 8 + byte_off);
                float vv[8];
                vv[0] = dv * (float)((w0 >> (0 + sh)) & 0xFu) + mv;
                vv[1] = dv * (float)((w0 >> (8 + sh)) & 0xFu) + mv;
                vv[2] = dv * (float)((w0 >> (16 + sh)) & 0xFu) + mv;
                vv[3] = dv * (float)((w0 >> (24 + sh)) & 0xFu) + mv;
                vv[4] = dv * (float)((w1 >> (0 + sh)) & 0xFu) + mv;
                vv[5] = dv * (float)((w1 >> (8 + sh)) & 0xFu) + mv;
                vv[6] = dv * (float)((w1 >> (16 + sh)) & 0xFu) + mv;
                vv[7] = dv * (float)((w1 >> (24 + sh)) & 0xFu) + mv;
                if (!blk_live) { for (int e = 0; e < 8; ++e) vv[e] = 0.0f; }

                #pragma unroll
                for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                    if (cur_j < js[m] || cur_j >= je[m]) continue;
                    const float sc = scores[m];
                    if (sc - rmax[m] <= -12.0f) continue;
                    const float m_new = fmaxf(rmax[m], sc);
                    const float sa = expf(rmax[m] - m_new);
                    const float sb = expf(sc - m_new);
                    rmax[m] = m_new;
                    rsum[m] = rsum[m] * sa + sb;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[m][e] = acc[m][e] * sa + sb * vv[e];
                }
            }
        }
    }

    if (j_hi < j_lo) {
        j_lo = 0;
        j_hi = 0;
    }
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int g_h = qr * num_heads + h;
        const int slot_idx = split_id * total_h + g_h;
        float* po = partial_out + (long long)slot_idx * HD + blk_c * 32 + sub;
        if (blk_live) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) po[e] = acc[m][e];
        }
        if (lane == 0) {
            partial_max[slot_idx] = rmax[m];
            partial_sum[slot_idx] = rsum[m];
        }
    }
}

// Phase 3: Build per-page (BC=32) int8 K min/max + f16 page scale from Q8_1 k_arena once at adoption.
// Halves Quest decode metadata VRAM (16 MiB/layer vs 32 MiB/layer, -128 MiB/card at 262k).
// Grid: (n_blocks, num_kv_heads, 1), Block: (256, 1, 1).
extern "C" __global__ void grim_q81_build_minmax_f16_bc32(
    const unsigned char* __restrict__ k_arena,
    signed char* __restrict__ k_min_i8,
    signed char* __restrict__ k_max_i8,
    __half* __restrict__ k_scale_f16,
    int num_kv_heads,
    int total_rows
) {
    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    const int j0 = b * 32;
    if (j0 >= total_rows) return;
    const int j1 = (j0 + 32 < total_rows) ? (j0 + 32) : total_rows;
    const int blk = d >> 5;
    const int elem = d & 31;
    const long long row_bytes = (long long)num_kv_heads * 288;
    float mn = 1e30f;
    float mx = -1e30f;
    for (int j = j0; j < j1; ++j) {
        const unsigned char* kb = k_arena + (long long)j * row_bytes + (long long)kvh * 288 + blk * 36;
        const float dk = __half2float(*reinterpret_cast<const __half*>(kb));
        const float v = dk * (float)(reinterpret_cast<const signed char*>(kb + 4)[elem]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    __shared__ float s_amax[256];
    s_amax[d] = fmaxf(fabsf(mn), fabsf(mx));
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (d < off) s_amax[d] = fmaxf(s_amax[d], s_amax[d + off]);
        __syncthreads();
    }
    const float sc = fmaxf(s_amax[0] / 127.0f, 1e-30f);
    const float inv_sc = 1.0f / sc;
    if (d == 0) {
        k_scale_f16[(long long)b * num_kv_heads + kvh] = __float2half(sc);
    }
    int qmn = __float2int_rn(mn * inv_sc);
    int qmx = __float2int_rn(mx * inv_sc);
    qmn = qmn < -127 ? -127 : (qmn > 127 ? 127 : qmn);
    qmx = qmx < -127 ? -127 : (qmx > 127 ? 127 : qmx);
    const long long out_off = ((long long)b * num_kv_heads + kvh) * 256 + d;
    k_min_i8[out_off] = (signed char)qmn;
    k_max_i8[out_off] = (signed char)qmx;
}

// Graph-capturable decode Quest page scorer (reads total_dev on-device, int8 min/max + f16 scale).
// Grid: (max_blocks, num_kv_heads, 1), Block: (256, 1, 1).
extern "C" __global__ void grim_q81_decode_quest_score_bc32(
    const float* __restrict__ q,
    const signed char* __restrict__ k_min_i8,
    const signed char* __restrict__ k_max_i8,
    const __half* __restrict__ k_scale_f16,
    float* __restrict__ scores,
    const int* __restrict__ total_dev,
    int steps,
    int num_heads,
    int num_kv_heads,
    int max_blocks
) {
    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int total = *total_dev + steps;
    const int n_blocks = (total + 31) >> 5;
    if (b >= n_blocks || b >= max_blocks) return;

    const float sc_page = __half2float(k_scale_f16[(long long)b * num_kv_heads + kvh]);
    const long long km_off = ((long long)b * num_kv_heads + kvh) * 256 + tid;
    const float km = sc_page * (float)k_min_i8[km_off];
    const float kx = sc_page * (float)k_max_i8[km_off];
    const int q_per_kv = num_heads / num_kv_heads;

    float best = -1e30f;
    __shared__ float s_red[256];
    for (int g = 0; g < q_per_kv; ++g) {
        const int h = kvh * q_per_kv + g;
        const float qv = q[(long long)h * 256 + tid];
        s_red[tid] = fmaxf(qv * km, qv * kx);
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        if (tid == 0) best = fmaxf(best, s_red[0]);
        __syncthreads();
    }
    if (tid == 0) {
        scores[(long long)kvh * max_blocks + b] = best;
    }
}

// Graph-capturable decode Quest top-k selector (reads total_dev on-device).
// Grid: (num_kv_heads, 1, 1), Block: (256, 1, 1).
// Pins sink block 0 + last 16 blocks (recent 512 tokens, incl. newly decoded tokens).
extern "C" __global__ void grim_q81_decode_quest_topk_bc32(
    const float* __restrict__ scores,
    int* __restrict__ block_ids,
    int* __restrict__ k_keep_out,
    const int* __restrict__ total_dev,
    int steps,
    int max_blocks,
    int pct
) {
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int total = *total_dev + steps;
    int n_blocks = (total + 31) >> 5;
    if (n_blocks > max_blocks) n_blocks = max_blocks;
    int k_keep = (n_blocks * pct + 99) / 100;
    if (k_keep < 64) k_keep = 64;
    if (k_keep > n_blocks) k_keep = n_blocks;
    if (kvh == 0 && tid == 0) k_keep_out[0] = k_keep;

    const float* sc = scores + (long long)kvh * max_blocks;
    int* out = block_ids + (long long)kvh * max_blocks;

    if (n_blocks <= k_keep) {
        for (int i = tid; i < k_keep; i += 256) out[i] = i;
        return;
    }

    const int local_start = (n_blocks > 17) ? (n_blocks - 16) : 1;
    const int n_pinned = 1 + (n_blocks - local_start);
    const int need_mid = (k_keep > n_pinned) ? (k_keep - n_pinned) : 0;

    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ int s_cnt[256];
    __shared__ int s_emit;

    float lmin = 1e30f, lmax = -1e30f;
    for (int b = 1 + tid; b < local_start; b += 256) {
        float v = sc[b];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + off]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        }
        __syncthreads();
    }
    float lo = s_min[0], hi = s_max[0];
    for (int it = 0; it < 16; ++it) {
        float mid = 0.5f * (lo + hi);
        int c = 0;
        for (int b = 1 + tid; b < local_start; b += 256) {
            if (sc[b] >= mid) ++c;
        }
        s_cnt[tid] = c;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_cnt[tid] += s_cnt[tid + off];
            __syncthreads();
        }
        if (s_cnt[0] >= need_mid) lo = mid; else hi = mid;
        __syncthreads();
    }
    float thresh = lo;
    if (tid == 0) {
        out[0] = 0;
        s_emit = 1;
    }
    __syncthreads();
    for (int b = 1 + tid; b < local_start; b += 256) {
        if (sc[b] > thresh) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < 1 + need_mid) out[pos] = b;
        }
    }
    __syncthreads();
    for (int b = 1 + tid; b < local_start; b += 256) {
        if (sc[b] == thresh) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < 1 + need_mid) out[pos] = b;
        }
    }
    __syncthreads();
    const int n_local = n_blocks - local_start;
    for (int i = tid; i < n_local; i += 256) {
        out[1 + need_mid + i] = local_start + i;
    }
}

// Sparse K8V4 GQA split-K decode attention (sudot4 + Lazy-V + JT=8 over Quest BC=32 pages).
extern "C" __global__ void grim_qkv_attention_dev_k8v4_gqa_splitk_sparse(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    const int* __restrict__ block_ids,
    const int* __restrict__ k_keep_dev,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    const int* __restrict__ total_dev,
    int steps,
    float inv_sqrt_d,
    int split_k,
    int max_blocks
) {
    constexpr int HD = 256;
    constexpr int K_HEAD_BYTES = 288;
    constexpr int V_HEAD_BYTES = 160;
    constexpr int JT = 8;
    constexpr int MAX_Q_PER_WAVE = 3;

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;
    const int sub = (lane & 3) * 8;

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const int total = *total_dev + steps;
    const int k_keep = k_keep_dev[0];
    const long long k_row_bytes = (long long)num_kv_heads * K_HEAD_BYTES;
    const long long v_row_bytes = (long long)num_kv_heads * V_HEAD_BYTES;
    const int total_h = seq_len * num_heads;

    const int p_base = k_keep / split_k;
    const int p_rem = k_keep % split_k;
    const int p_start = split_id * p_base + (split_id < p_rem ? split_id : p_rem);
    const int p_end = p_start + p_base + (split_id < p_rem ? 1 : 0);

    int qpack0[MAX_Q_PER_WAVE];
    int qpack1[MAX_Q_PER_WAVE];
    float qd[MAX_Q_PER_WAVE];
    float acc[MAX_Q_PER_WAVE][8];
    // Folded V offset (Q4_1 min): mv is one value per 32-element block and
    // this lane owns 8 elements of a single block, so sum_j p_j*mv is ONE
    // scalar per row instead of 8 per-key adds. Added into the partial at
    // the end; algebra: V = dv*q + mv  =>  sum p*V = sum p*dv*q + sum p*mv.
    float acc_off[MAX_Q_PER_WAVE];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int q_hi[MAX_Q_PER_WAVE];

    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        acc_off[m] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[m][e] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            q_hi[m] = total - (seq_len - 1 - qr);
            const float* q_row = q + ((long long)qr * num_heads + h) * HD + blk * 32 + sub;
            float qv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                qv[e] = q_row[e];
                amax = fmaxf(amax, fabsf(qv[e]));
            }
            amax = fmaxf(amax, __shfl_xor(amax, 1));
            amax = fmaxf(amax, __shfl_xor(amax, 2));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qd[m] = d * inv_sqrt_d; // K scale fold: per-row constant, applied once here
            unsigned int p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int q0 = __float2int_rn(qv[e] * inv_d);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                p0 |= ((unsigned int)(q0 & 0xFF)) << (e * 8);
                int q1 = __float2int_rn(qv[e + 4] * inv_d);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                p1 |= ((unsigned int)(q1 & 0xFF)) << (e * 8);
            }
            qpack0[m] = (int)p0;
            qpack1[m] = (int)p1;
        } else {
            q_hi[m] = -1;
            qpack0[m] = 0;
            qpack1[m] = 0;
            qd[m] = 0.0f;
        }
    }

    __shared__ alignas(16) unsigned char sK[JT][K_HEAD_BYTES];
    const int ld_kt0 = tid / 18;
    const int ld_kb0 = (tid % 18) * 16;
    const int tid1 = tid + 128;
    const int ld_kt1 = tid1 / 18;
    const int ld_kb1 = (tid1 % 18) * 16;
    const int* my_blocks = block_ids + (long long)kv_head * max_blocks;

    for (int p = p_start; p < p_end; ++p) {
        const int bid = my_blocks[p];
        if (bid < 0) continue;
        const int j_blk_start = bid * 32;
        const int j_blk_end = (j_blk_start + 32 < total) ? (j_blk_start + 32) : total;
        for (int j0 = j_blk_start; j0 < j_blk_end; j0 += JT) {
            {
                const int j = j0 + ld_kt0;
                if (j < j_blk_end) {
                    const long long off = (long long)j * k_row_bytes + (long long)kv_head * K_HEAD_BYTES + ld_kb0;
                    *reinterpret_cast<uint4*>(&sK[ld_kt0][ld_kb0]) = *reinterpret_cast<const uint4*>(&k_arena[off]);
                }
            }
            if (tid < 16) {
                const int j = j0 + ld_kt1;
                if (j < j_blk_end) {
                    const long long off = (long long)j * k_row_bytes + (long long)kv_head * K_HEAD_BYTES + ld_kb1;
                    *reinterpret_cast<uint4*>(&sK[ld_kt1][ld_kb1]) = *reinterpret_cast<const uint4*>(&k_arena[off]);
                }
            }
            __syncthreads();

            const int jt_cnt = (j0 + JT <= j_blk_end) ? JT : (j_blk_end - j0);
            for (int t = 0; t < jt_cnt; ++t) {
                const int cur_j = j0 + t;
                const unsigned char* kb = &sK[t][blk * 36];
                const float dk = __half2float(*reinterpret_cast<const __half*>(kb));
                const int k0 = *reinterpret_cast<const int*>(kb + 4 + sub);
                const int k1 = *reinterpret_cast<const int*>(kb + 8 + sub);

                float scores_q[MAX_Q_PER_WAVE];
                bool wave_need_v = false;
                #pragma unroll
                for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                    if (cur_j >= q_hi[m]) {
                        scores_q[m] = -1e30f;
                        continue;
                    }
                    int idot = __builtin_amdgcn_sudot4(true, qpack0[m], true, k0, 0, false);
                    idot = __builtin_amdgcn_sudot4(true, qpack1[m], true, k1, idot, false);
                    float partial = (float)idot * (qd[m] * dk);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) partial += __shfl_xor(partial, off);
                    const float sc = partial; // inv_sqrt_d folded into qd[m]
                    scores_q[m] = sc;
                    if (sc - rmax[m] > -12.0f) wave_need_v = true;
                }

                if (wave_need_v) {
                    const unsigned char* vb = v_arena + (long long)cur_j * v_row_bytes
                                            + (long long)kv_head * V_HEAD_BYTES + blk * 20;
                    const float dv = __half2float(*reinterpret_cast<const __half*>(vb));
                    const float mv = __half2float(*reinterpret_cast<const __half*>(vb + 2));
                    const int byte_off = sub & 15;
                    const int sh = (sub >= 16) ? 4 : 0;
                    const unsigned int w0 = *reinterpret_cast<const unsigned int*>(vb + 4 + byte_off);
                    const unsigned int w1 = *reinterpret_cast<const unsigned int*>(vb + 8 + byte_off);
                    float vq[8];
                    vq[0] = (float)((w0 >> (0 + sh)) & 0xFu);
                    vq[1] = (float)((w0 >> (8 + sh)) & 0xFu);
                    vq[2] = (float)((w0 >> (16 + sh)) & 0xFu);
                    vq[3] = (float)((w0 >> (24 + sh)) & 0xFu);
                    vq[4] = (float)((w1 >> (0 + sh)) & 0xFu);
                    vq[5] = (float)((w1 >> (8 + sh)) & 0xFu);
                    vq[6] = (float)((w1 >> (16 + sh)) & 0xFu);
                    vq[7] = (float)((w1 >> (24 + sh)) & 0xFu);
                    #pragma unroll
                    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                        if (cur_j >= q_hi[m]) continue;
                        const float sc = scores_q[m];
                        if (sc - rmax[m] <= -12.0f) continue;
                        // Monotone max: one of the two exponentials is expf(0)=1 exactly,
                        // and sc/rmax are wave-uniform, so the branch is uniform too.
                        // Bit-identical to the unconditional form.
                        float sa, sb;
                        if (sc > rmax[m]) {
                            sb = 1.0f;
                            sa = expf(rmax[m] - sc);
                            rmax[m] = sc;
                        } else {
                            sa = 1.0f;
                            sb = expf(sc - rmax[m]);
                        }
                        rsum[m] = rsum[m] * sa + sb;
                        const float w = sb * dv;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[m][e] = acc[m][e] * sa + w * vq[e];
                        acc_off[m] = acc_off[m] * sa + sb * mv;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (4 * MAX_Q_PER_WAVE) + wave + m * 4;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int g_h = qr * num_heads + h;
        const int slot_idx = split_id * total_h + g_h;
        float* po = partial_out + (long long)slot_idx * HD + blk * 32 + sub;
        #pragma unroll
        for (int e = 0; e < 8; ++e) po[e] = acc[m][e] + acc_off[m];
        if (lane == 0) {
            partial_max[slot_idx] = rmax[m];
            partial_sum[slot_idx] = rsum[m];
        }
    }
}

extern "C" __global__ void grim_qkv_attention_wmma_q81_v2_sparse(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    const int* __restrict__ block_ids, // [n_q_tiles, num_kv_heads, k_keep]
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d, int k_keep
) {
    constexpr int BR = 16;
    constexpr int BC = 32;
    const int kv_head = blockIdx.y;
    const int qt = blockIdx.x;
    const int i0 = qt * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int h = kv_head * q_per_kv + wave;
    const int n_q8_blocks = head_dim >> 5;
    const int head_bytes = n_q8_blocks * 36;
    const long long row_bytes = (long long)num_kv_heads * head_bytes;
    const int d_tiles = head_dim >> 4;

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[8 * BR][36];

    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int total_blocks = BC * n_q8_blocks;
    const int wave_max_abs_i = cache_offset + i0 + 15;
    const int* my_blks = block_ids + ((long long)qt * num_kv_heads + kv_head) * k_keep;

    for (int bi = 0; bi < k_keep; ++bi) {
        const int blk_id = my_blks[bi];
        if (blk_id < 0) continue;
        const int j0 = blk_id * BC;
        if (j0 >= hi) continue;

        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int kj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (kj < hi) {
                const unsigned char* bp = k_arena + (long long)kj * row_bytes + (long long)kv_head * head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.k[c][blk * 32 + lane] = val;
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = i0 + local_row;
                const int abs_i = cache_offset + qi;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (col0 <= abs_i);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (col1 <= abs_i);
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d) : -1e30f;

                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;

                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * BR + local_row][lane_r] = (_Float16)p0;
                sP[wave * BR + local_row][16 + lane_r] = (_Float16)p1;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int vj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (vj < hi) {
                const unsigned char* bp = v_arena + (long long)vj * row_bytes + (long long)kv_head * head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.vt[blk * 32 + lane][c] = val;
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * BR + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if (i0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = i0 + lane_h * 8 + r;
            if (qi < seq_len) {
                const float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * inv_s;
                }
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Phase 3b: Incremental per-page (BC=32) int8 K min/max + f16 scale refresh.
// Covers ONLY the 1-2 blocks this decode step appends into (rows
// [total, total+steps)); launched inside launch_qkv_attention_dev_batch_k8v4
// immediately BEFORE the Quest score kernel, so it is graph-captured and
// stream-ordered ahead of every score/top-k read of this metadata. Without
// it, pages past the DecodeGraph adoption position are never re-indexed and
// generations longer than the 512-token pinned tail lose retrieval.
// MTP ROLLBACK PROPERTY (deliberate — do not "fix"): after a draft rollback a
// recomputed block can briefly include rejected draft rows, which WIDENS the
// min/max bound. Quest then OVERESTIMATES page scores and keeps blocks it
// might otherwise drop — conservative-safe (never drops a needle), and it
// self-corrects as the ring overwrites those rows. Replacing this with an
// exact rebuild keyed on a built-position scalar could under-cover after a
// rollback.
// Grid: (2, num_kv_heads, 1), Block: (256, 1, 1). blockIdx.x = block offset
// within the [b_first .. b_last] touched range (span <= 2 for steps <= 32).
extern "C" __global__ void grim_q81_minmax_update_f16_bc32(
    const unsigned char* __restrict__ k_arena,
    signed char* __restrict__ k_min_i8,
    signed char* __restrict__ k_max_i8,
    __half* __restrict__ k_scale_f16,
    int num_kv_heads,
    const int* __restrict__ total_dev,
    int steps
) {
    const int kvh = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    const int prev_total = *total_dev;
    const int total = prev_total + steps;
    if (total <= 0) return;
    const int b_first = (prev_total > 0) ? (prev_total >> 5) : 0;
    const int b_last = (total - 1) >> 5;
    const int b = b_first + (int)blockIdx.x;
    if (b > b_last) return;
    const int j0 = b * 32;
    const int j1 = (j0 + 32 < total) ? (j0 + 32) : total;
    const int blk = d >> 5;
    const int elem = d & 31;
    const long long row_bytes = (long long)num_kv_heads * 288;
    float mn = 1e30f;
    float mx = -1e30f;
    for (int j = j0; j < j1; ++j) {
        const unsigned char* kb = k_arena + (long long)j * row_bytes + (long long)kvh * 288 + blk * 36;
        const float dk = __half2float(*reinterpret_cast<const __half*>(kb));
        const float v = dk * (float)(reinterpret_cast<const signed char*>(kb + 4)[elem]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    __shared__ float s_amax[256];
    s_amax[d] = fmaxf(fabsf(mn), fabsf(mx));
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (d < off) s_amax[d] = fmaxf(s_amax[d], s_amax[d + off]);
        __syncthreads();
    }
    const float sc = fmaxf(s_amax[0] / 127.0f, 1e-30f);
    const float inv_sc = 1.0f / sc;
    if (d == 0) {
        k_scale_f16[(long long)b * num_kv_heads + kvh] = __float2half(sc);
    }
    int qmn = __float2int_rn(mn * inv_sc);
    int qmx = __float2int_rn(mx * inv_sc);
    qmn = qmn < -127 ? -127 : (qmn > 127 ? 127 : qmn);
    qmx = qmx < -127 ? -127 : (qmx > 127 ? 127 : qmx);
    const long long out_off = ((long long)b * num_kv_heads + kvh) * 256 + d;
    k_min_i8[out_off] = (signed char)qmn;
    k_max_i8[out_off] = (signed char)qmx;
}

// ---------------------------------------------------------------------------
// Inkling-2-Mini: F32 -> F16 row copy, WMMA FlashAttention (F16 + K8V4),
// and Split-KV FlashDecode (F16 + K8V4) with in-tile RelPos + attention sinks.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float grim_inkling2_rel_dot(
    const float* __restrict__ rel_q_row,
    const float* __restrict__ rel_proj_t,
    int dist,
    int d_rel
) {
    const float* p = rel_proj_t + (long long)dist * d_rel;
    float acc = 0.0f;
    #pragma unroll 16
    for (int d = 0; d < d_rel; ++d) {
        acc += rel_q_row[d] * p[d];
    }
    return acc;
}

extern "C" __global__ void grim_kv_copy_f32_to_f16_rows(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    long long dst_row_off,
    int n_rows,
    int kv_stride
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)n_rows * kv_stride;
    if (tid >= total) return;
    dst[dst_row_off * kv_stride + tid] = f32_to_fp16_bits_device(src[tid]);
}

extern "C" __global__ void grim_qkv_attention_wmma_inkling2_f16(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ rel_q,      // nullable: [seq_len, num_heads, d_rel]
    const float* __restrict__ rel_proj_t, // nullable: [rel_extent, d_rel]
    const float* __restrict__ sinks,      // nullable: [seq_len, num_heads]
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, int window, int d_rel, int rel_extent, float inv_sqrt_d
) {
    constexpr int BR = 16;
    constexpr int BC = 64;
    const int kv_head = blockIdx.y;
    const int i0 = blockIdx.x * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int h = kv_head * q_per_kv + wave;
    const int n_threads = q_per_kv * 32;
    const int d_tiles = head_dim >> 4;
    const int vec8_per_row = head_dim >> 3;
    const int total_vec8 = BC * vec8_per_row;

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][68];
    } sKV;
    __shared__ _Float16 sP[8 * BR][68];

    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float rmax[8];
    float rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int wave_max_abs_i = cache_offset + i0 + 15;
    const int j_min_raw = (window > 0 && cache_offset + i0 + 1 > window) ? (cache_offset + i0 + 1 - window) : 0;
    const int j_start = (j_min_raw / BC) * BC;
    const long long kv_row_stride = (long long)num_kv_heads * head_dim;

    for (int j0 = j_start; j0 < hi; j0 += BC) {
        for (int idx = tid; idx < total_vec8; idx += n_threads) {
            const int c = idx / vec8_per_row;
            const int d8 = (idx % vec8_per_row) * 8;
            const int kj = j0 + c;
            uint4 v = {0u, 0u, 0u, 0u};
            if (kj < hi) {
                const __half* kp = k_cache + (long long)kj * kv_row_stride + (long long)kv_head * head_dim + d8;
                v = *reinterpret_cast<const uint4*>(kp);
            }
            *reinterpret_cast<uint4*>(&sKV.k[c][d8]) = v;
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                grim_attn_half8 vb2 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[32 + lane_r][doff]);
                grim_attn_half8 vb3 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[48 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
                s2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb2, s2);
                s3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb3, s3);
            }

            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            const int col2 = j0 + 32 + lane_r;
            const int col3 = j0 + 48 + lane_r;
            const bool tile_has_rel = (rel_q != nullptr) && (rel_proj_t != nullptr) && (d_rel > 0) && (rel_extent > 0)
                && ((cache_offset + i0) - (j0 + BC - 1) < rel_extent);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = i0 + local_row;
                const int abs_i = cache_offset + qi;
                const int d0 = abs_i - col0;
                const int d1 = abs_i - col1;
                const int d2 = abs_i - col2;
                const int d3 = abs_i - col3;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (d0 >= 0) && (window <= 0 || d0 < window);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (d1 >= 0) && (window <= 0 || d1 < window);
                const bool v2 = (qi < seq_len) && (col2 < hi) && (d2 >= 0) && (window <= 0 || d2 < window);
                const bool v3 = (qi < seq_len) && (col3 < hi) && (d3 >= 0) && (window <= 0 || d3 < window);
                const float* rel_row = tile_has_rel ? (rel_q + ((long long)qi * num_heads + h) * d_rel) : nullptr;
                const float r0 = (tile_has_rel && v0 && d0 < rel_extent) ? grim_inkling2_rel_dot(rel_row, rel_proj_t, d0, d_rel) : 0.0f;
                const float r1 = (tile_has_rel && v1 && d1 < rel_extent) ? grim_inkling2_rel_dot(rel_row, rel_proj_t, d1, d_rel) : 0.0f;
                const float r2 = (tile_has_rel && v2 && d2 < rel_extent) ? grim_inkling2_rel_dot(rel_row, rel_proj_t, d2, d_rel) : 0.0f;
                const float r3 = (tile_has_rel && v3 && d3 < rel_extent) ? grim_inkling2_rel_dot(rel_row, rel_proj_t, d3, d_rel) : 0.0f;
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d + r0) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d + r1) : -1e30f;
                const float sc2 = v2 ? (s2[r] * inv_sqrt_d + r2) : -1e30f;
                const float sc3 = v3 ? (s3[r] * inv_sqrt_d + r3) : -1e30f;

                float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));

                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;
                const float p2 = v2 ? expf(sc2 - m_new) : 0.0f;
                const float p3 = v3 ? expf(sc3 - m_new) : 0.0f;

                float tsum = (p0 + p1) + (p2 + p3);
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);

                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;

                sP[wave * BR + local_row][lane_r]      = (_Float16)p0;
                sP[wave * BR + local_row][16 + lane_r] = (_Float16)p1;
                sP[wave * BR + local_row][32 + lane_r] = (_Float16)p2;
                sP[wave * BR + local_row][48 + lane_r] = (_Float16)p3;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < total_vec8; idx += n_threads) {
            const int c = idx / vec8_per_row;
            const int d8 = (idx % vec8_per_row) * 8;
            const int vj = j0 + c;
            grim_attn_half8 vv = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
            if (vj < hi) {
                const __half* vp = v_cache + (long long)vj * kv_row_stride + (long long)kv_head * head_dim + d8;
                vv = *reinterpret_cast<const grim_attn_half8*>(vp);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sKV.vt[d8 + k][c] = vv[k];
            }
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * BR + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            grim_attn_half8 vp2 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][32 + lane_h * 8]);
            grim_attn_half8 vp3 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][48 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                grim_attn_half8 vv2 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][32 + lane_h * 8]);
                grim_attn_half8 vv3 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][48 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp2, vv2, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp3, vv3, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if (i0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = i0 + lane_h * 8 + r;
            if (qi < seq_len) {
                float scale_o = 0.0f;
                if (sinks != nullptr) {
                    const float sink_l = sinks[(long long)qi * num_heads + h];
                    const float m_fin = fmaxf(rmax[r], sink_l);
                    const float alpha_s = (rmax[r] > -1e20f) ? expf(rmax[r] - m_fin) : 0.0f;
                    const float denom = rsum[r] * alpha_s + expf(sink_l - m_fin);
                    scale_o = (denom > 0.0f) ? (alpha_s / denom) : 0.0f;
                } else {
                    scale_o = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                }
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * scale_o;
                }
            }
        }
    }
}

extern "C" __global__ void grim_qkv_attention_wmma_inkling2_k8v4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    const int* __restrict__ block_ids,
    const float* __restrict__ rel_q,      // nullable: [seq_len, num_heads, d_rel]
    const float* __restrict__ rel_proj_t, // nullable: [rel_extent, d_rel]
    const float* __restrict__ sinks,      // nullable: [seq_len, num_heads]
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, int d_rel, int rel_extent, float inv_sqrt_d, int k_keep
) {
    constexpr int BR = 16;
    constexpr int BC = 32;
    const int kv_head = blockIdx.y;
    const int qt = blockIdx.x;
    const int i0 = qt * BR;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;
    const int q_per_kv = num_heads / num_kv_heads;
    const int h = kv_head * q_per_kv + wave;
    const int n_q8_blocks = head_dim >> 5;
    const int k_head_bytes = n_q8_blocks * 36;
    const int v_head_bytes = n_q8_blocks * 20;
    const long long k_row_bytes = (long long)num_kv_heads * k_head_bytes;
    const long long v_row_bytes = (long long)num_kv_heads * v_head_bytes;
    const int d_tiles = head_dim >> 4;

    __shared__ union {
        _Float16 k[BC][264];
        _Float16 vt[256][36];
    } sKV;
    __shared__ _Float16 sP[8 * BR][36];

    grim_attn_half8 q_reg[16];
    const int q_row_global = i0 + lane_r;
    const float* q_ptr = (q_row_global < seq_len)
        ? (q + ((long long)q_row_global * num_heads + h) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (dt < d_tiles && q_ptr != nullptr) {
            const int doff = dt * 16 + lane_h * 8;
            float4 v0 = *reinterpret_cast<const float4*>(q_ptr + doff);
            float4 v1 = *reinterpret_cast<const float4*>(q_ptr + doff + 4);
            q_reg[dt] = {
                (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
            };
        } else {
            q_reg[dt] = {
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f,
                (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f
            };
        }
    }

    grim_attn_float8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float rmax[8], rsum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { rmax[r] = -1e30f; rsum[r] = 0.0f; }

    const int last_q = (i0 + BR - 1 < seq_len) ? (i0 + BR - 1) : (seq_len - 1);
    const int hi = (cache_offset + last_q + 1 < kv_seq_len) ? (cache_offset + last_q + 1) : kv_seq_len;
    const int total_blocks = BC * n_q8_blocks;
    const int wave_max_abs_i = cache_offset + i0 + 15;
    const int n_iters = (block_ids != nullptr) ? k_keep : ((hi + BC - 1) / BC);
    const int* my_blks = (block_ids != nullptr) ? (block_ids + ((long long)qt * num_kv_heads + kv_head) * k_keep) : nullptr;

    for (int bi = 0; bi < n_iters; ++bi) {
        const int blk_id = (my_blks != nullptr) ? my_blks[bi] : bi;
        if (blk_id < 0) continue;
        const int j0 = blk_id * BC;
        if (j0 >= hi) continue;

        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int kj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (kj < hi) {
                const unsigned char* bp = k_arena + (long long)kj * k_row_bytes + (long long)kv_head * k_head_bytes + blk * 36;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const signed char qv = reinterpret_cast<const signed char*>(bp + 4)[lane];
                val = (_Float16)(d_scale * (float)qv);
            }
            sKV.k[c][blk * 32 + lane] = val;
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            grim_attn_float8 s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            grim_attn_float8 s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int doff = dt * 16 + lane_h * 8;
                grim_attn_half8 vb0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[lane_r][doff]);
                grim_attn_half8 vb1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.k[16 + lane_r][doff]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], vb1, s1);
            }
            const int col0 = j0 + lane_r;
            const int col1 = j0 + 16 + lane_r;
            const bool tile_has_rel = (rel_q != nullptr) && (rel_proj_t != nullptr) && (d_rel > 0) && (rel_extent > 0)
                && ((cache_offset + i0) - (j0 + BC - 1) < rel_extent);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = lane_h * 8 + r;
                const int qi = i0 + local_row;
                const int abs_i = cache_offset + qi;
                const int d0 = abs_i - col0;
                const int d1 = abs_i - col1;
                const bool v0 = (qi < seq_len) && (col0 < hi) && (d0 >= 0);
                const bool v1 = (qi < seq_len) && (col1 < hi) && (d1 >= 0);
                const float* rel_row = tile_has_rel ? (rel_q + ((long long)qi * num_heads + h) * d_rel) : nullptr;
                const float r0 = (tile_has_rel && v0 && d0 < rel_extent) ? grim_inkling2_rel_dot(rel_row, rel_proj_t, d0, d_rel) : 0.0f;
                const float r1 = (tile_has_rel && v1 && d1 < rel_extent) ? grim_inkling2_rel_dot(rel_row, rel_proj_t, d1, d_rel) : 0.0f;
                const float sc0 = v0 ? (s0[r] * inv_sqrt_d + r0) : -1e30f;
                const float sc1 = v1 ? (s1[r] * inv_sqrt_d + r1) : -1e30f;
                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
                const float m_old = rmax[r];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                const float p1 = v1 ? expf(sc1 - m_new) : 0.0f;
                float tsum = p0 + p1;
                tsum += __shfl_xor(tsum, 8);
                tsum += __shfl_xor(tsum, 4);
                tsum += __shfl_xor(tsum, 2);
                tsum += __shfl_xor(tsum, 1);
                rmax[r] = m_new;
                rsum[r] = rsum[r] * alpha + tsum;
                sP[wave * BR + local_row][lane_r] = (_Float16)p0;
                sP[wave * BR + local_row][16 + lane_r] = (_Float16)p1;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (dt < d_tiles) o_acc[dt][r] *= alpha;
                    }
                }
            }
        }
        __syncthreads();

        for (int bidx = wave; bidx < total_blocks; bidx += q_per_kv) {
            const int c = bidx / n_q8_blocks;
            const int blk = bidx % n_q8_blocks;
            const int vj = j0 + c;
            _Float16 val = (_Float16)0.0f;
            if (vj < hi) {
                const unsigned char* bp = v_arena + (long long)vj * v_row_bytes + (long long)kv_head * v_head_bytes + blk * 20;
                const float d_scale = __half2float(*reinterpret_cast<const __half*>(bp));
                const float m_off = __half2float(*reinterpret_cast<const __half*>(bp + 2));
                const unsigned char packed = bp[4 + (lane & 15)];
                const int nib = (lane < 16) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
                val = (_Float16)(d_scale * (float)nib + m_off);
            }
            sKV.vt[blk * 32 + lane][c] = val;
        }
        __syncthreads();

        if (i0 < seq_len && j0 <= wave_max_abs_i) {
            const int p_row = wave * BR + lane_r;
            grim_attn_half8 vp0 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][lane_h * 8]);
            grim_attn_half8 vp1 = *reinterpret_cast<const grim_attn_half8*>(&sP[p_row][16 + lane_h * 8]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                if (dt >= d_tiles) break;
                const int d_row = dt * 16 + lane_r;
                grim_attn_half8 vv0 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][lane_h * 8]);
                grim_attn_half8 vv1 = *reinterpret_cast<const grim_attn_half8*>(&sKV.vt[d_row][16 + lane_h * 8]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp0, vv0, o_acc[dt]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vp1, vv1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if (i0 < seq_len) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qi = i0 + lane_h * 8 + r;
            if (qi < seq_len) {
                float scale_o = 0.0f;
                if (sinks != nullptr) {
                    const float sink_l = sinks[(long long)qi * num_heads + h];
                    const float m_fin = fmaxf(rmax[r], sink_l);
                    const float alpha_s = (rmax[r] > -1e20f) ? expf(rmax[r] - m_fin) : 0.0f;
                    const float denom = rsum[r] * alpha_s + expf(sink_l - m_fin);
                    scale_o = (denom > 0.0f) ? (alpha_s / denom) : 0.0f;
                } else {
                    scale_o = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
                }
                float* orow = out + ((long long)qi * num_heads + h) * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (dt < d_tiles) orow[dt * 16 + lane_r] = o_acc[dt][r] * scale_o;
                }
            }
        }
    }
}

// Fast Wave32-shuffled Inkling-2-Mini decode (seq_len < 16) for F16 KV
extern "C" __global__ void grim_qkv_attention_inkling2_decode_f16(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, int window, int d_rel, int rel_extent, float inv_sqrt_d
) {
    const int qi = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 0..head_dim-1 (128)
    if (qi >= seq_len || h >= num_heads || tid >= head_dim) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kvh = h / q_per_kv;
    const long long kv_stride = (long long)num_kv_heads * head_dim;
    const int abs_i = cache_offset + qi;
    const int hi = (abs_i + 1 < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = (window > 0 && abs_i + 1 > window) ? (abs_i + 1 - window) : 0;
    const float qv = q[((long long)qi * num_heads + h) * head_dim + tid];
    const float* rel_row = (rel_q != nullptr && rel_proj_t != nullptr && d_rel > 0 && rel_extent > 0)
        ? (rel_q + ((long long)qi * num_heads + h) * d_rel)
        : nullptr;

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_waves = head_dim >> 5;
    __shared__ float s_wave[8];

    float rmax = -1e30f;
    float rsum = 0.0f;
    float acc = 0.0f;

    for (int t = lo; t < hi; ++t) {
        const long long off = (long long)t * kv_stride + (long long)kvh * head_dim + tid;
        float dot = qv * __half2float(k_cache[off]);
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor(dot, s);
        if (lane == 0) s_wave[wave] = dot;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < num_waves) total += s_wave[w];
        }
        __syncthreads();
        const int dist = abs_i - t;
        float sc = total * inv_sqrt_d;
        if (rel_row != nullptr && dist >= 0 && dist < rel_extent) {
            sc += grim_inkling2_rel_dot(rel_row, rel_proj_t, dist, d_rel);
        }
        const float m_new = fmaxf(rmax, sc);
        const float alpha = (rmax > -1e20f) ? expf(rmax - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        rmax = m_new;
        rsum = rsum * alpha + p;
        acc = acc * alpha + p * __half2float(v_cache[off]);
    }

    float scale_o = 0.0f;
    if (sinks != nullptr) {
        const float sink_l = sinks[(long long)qi * num_heads + h];
        const float m_fin = fmaxf(rmax, sink_l);
        const float alpha_s = (rmax > -1e20f) ? expf(rmax - m_fin) : 0.0f;
        const float denom = rsum * alpha_s + expf(sink_l - m_fin);
        scale_o = (denom > 0.0f) ? (alpha_s / denom) : 0.0f;
    } else {
        scale_o = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
    }
    out[((long long)qi * num_heads + h) * head_dim + tid] = acc * scale_o;
}

// Fast Split-KV FlashDecode for K8V4 full-attention (seq_len < 16)
extern "C" __global__ void grim_qkv_attention_inkling2_splitk_k8v4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    float* __restrict__ out,         // used directly when num_splits == 1
    float* __restrict__ partial_buf, // [seq_len, num_heads, num_splits, head_dim + 2] when num_splits > 1
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, int d_rel, int rel_extent, float inv_sqrt_d, int num_splits,
    const int* __restrict__ scalars // nullable: when set, [0]=kv_len [1]=cache_offset
) {
    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int qi = blockIdx.z;
    const int tid = threadIdx.x;
    if (qi >= seq_len || h >= num_heads || split_id >= num_splits || tid >= head_dim) return;

    // Capture-safe length: read from the device mirror when the launcher is
    // replaying a captured graph (kernel args are frozen at capture time), so
    // this kernel serves both eager (scalars == nullptr, host values) and
    // graph replay with the SAME arithmetic.
    if (scalars != nullptr) {
        kv_seq_len = scalars[0];
        cache_offset = scalars[1];
    }
    const int q_per_kv = num_heads / num_kv_heads;
    const int kvh = h / q_per_kv;
    const int n_q8 = head_dim >> 5;
    const int k_hb = n_q8 * 36;
    const int v_hb = n_q8 * 20;
    const long long k_rb = (long long)num_kv_heads * k_hb;
    const long long v_rb = (long long)num_kv_heads * v_hb;
    const int blk = tid >> 5;
    const int lane = tid & 31;
    const int abs_i = cache_offset + qi;
    const int hi = (abs_i + 1 < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int base = hi / num_splits;
    const int rem = hi % num_splits;
    const int t_start = split_id * base + (split_id < rem ? split_id : rem);
    const int t_end = t_start + base + (split_id < rem ? 1 : 0);

    const float qv = q[((long long)qi * num_heads + h) * head_dim + tid];
    const float* rel_row = (rel_q != nullptr && rel_proj_t != nullptr && d_rel > 0 && rel_extent > 0)
        ? (rel_q + ((long long)qi * num_heads + h) * d_rel)
        : nullptr;

    __shared__ float s_wave[8];
    float rmax = -1e30f;
    float rsum = 0.0f;
    float acc = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const unsigned char* kbp = k_arena + (long long)t * k_rb + (long long)kvh * k_hb + blk * 36;
        const float kd = __half2float(*reinterpret_cast<const __half*>(kbp));
        float dot = qv * (kd * (float)reinterpret_cast<const signed char*>(kbp + 4)[lane]);
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor(dot, s);
        if (lane == 0) s_wave[blk] = dot;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < n_q8) total += s_wave[w];
        }
        __syncthreads();
        const int dist = abs_i - t;
        float sc = total * inv_sqrt_d;
        if (rel_row != nullptr && dist >= 0 && dist < rel_extent) {
            sc += grim_inkling2_rel_dot(rel_row, rel_proj_t, dist, d_rel);
        }
        const float m_new = fmaxf(rmax, sc);
        const float alpha = (rmax > -1e20f) ? expf(rmax - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        rmax = m_new;
        rsum = rsum * alpha + p;

        const unsigned char* vbp = v_arena + (long long)t * v_rb + (long long)kvh * v_hb + blk * 20;
        const float vd = __half2float(*reinterpret_cast<const __half*>(vbp));
        const float vm = __half2float(*reinterpret_cast<const __half*>(vbp + 2));
        const unsigned char vp = vbp[4 + (lane & 15)];
        const int nib = (lane < 16) ? (vp & 0x0F) : ((vp >> 4) & 0x0F);
        const float vv = vd * (float)nib + vm;
        acc = acc * alpha + p * vv;
    }

    if (num_splits == 1) {
        float scale_o = 0.0f;
        if (sinks != nullptr) {
            const float sink_l = sinks[(long long)qi * num_heads + h];
            const float m_fin = fmaxf(rmax, sink_l);
            const float alpha_s = (rmax > -1e20f) ? expf(rmax - m_fin) : 0.0f;
            const float denom = rsum * alpha_s + expf(sink_l - m_fin);
            scale_o = (denom > 0.0f) ? (alpha_s / denom) : 0.0f;
        } else {
            scale_o = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        }
        out[((long long)qi * num_heads + h) * head_dim + tid] = acc * scale_o;
    } else {
        const long long stride = head_dim + 2;
        const long long off = (((long long)qi * num_heads + h) * num_splits + split_id) * stride;
        partial_buf[off + tid] = acc;
        if (tid == 0) {
            partial_buf[off + head_dim] = rmax;
            partial_buf[off + head_dim + 1] = rsum;
        }
    }
}

// K8V4 Inkling2 split-K decode with a packed-int8 Q x K dot (v_dot4_i32_iu8).
// Same contract as grim_qkv_attention_inkling2_splitk_k8v4 (rel logits,
// sinks, split-K partial buffer) but each wave owns 128 elements with 4
// elements per lane, so the Q*K inner product is TWO sudot4 ops per lane
// instead of 32 scalar FMAs + an xor-shuffle tree. Launch with
// (head_dim/128) waves (32 threads each). V stays Q4_1 unpacked per lane.
extern "C" __global__ void grim_qkv_attention_inkling2_splitk_k8v4_dot4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    float* __restrict__ out,
    float* __restrict__ partial_buf,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, int d_rel, int rel_extent, float inv_sqrt_d, int num_splits,
    const int* __restrict__ scalars // nullable: when set, [0]=kv_len [1]=cache_offset
) {
    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int qi = blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_waves = (head_dim + 127) >> 7;   // 1 for hd<=128, 2 for hd=256
    if (qi >= seq_len || h >= num_heads || split_id >= num_splits || wave >= n_waves) return;

    if (scalars != nullptr) {
        kv_seq_len = scalars[0];
        cache_offset = scalars[1];
    }
    const int q_per_kv = num_heads / num_kv_heads;
    const int kvh = h / q_per_kv;
    const int n_q8 = head_dim >> 5;
    const int k_hb = n_q8 * 36;
    const int v_hb = n_q8 * 20;
    const long long k_rb = (long long)num_kv_heads * k_hb;
    const long long v_rb = (long long)num_kv_heads * v_hb;

    const int my_e0 = wave * 128 + lane * 4;   // first element of this lane
    const int blk = my_e0 >> 5;                // 32-element block index
    const int in_blk = my_e0 & 31;             // 0,4,...,28 within the block

    const int abs_i = cache_offset + qi;
    const int hi = (abs_i + 1 < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int base = hi / num_splits;
    const int rem = hi % num_splits;
    const int t_start = split_id * base + (split_id < rem ? split_id : rem);
    const int t_end = t_start + base + (split_id < rem ? 1 : 0);

    const int q_offset = ((long long)qi * num_heads + h) * head_dim;
    const float* rel_row = (rel_q != nullptr && rel_proj_t != nullptr && d_rel > 0 && rel_extent > 0)
        ? (rel_q + ((long long)qi * num_heads + h) * d_rel)
        : nullptr;

    // ── Pack this lane's 4 Q elements to int8 (scale shared per 32-block) ──
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int idx = my_e0 + e;
        if (idx < head_dim) {
            qv[e] = q[q_offset + idx];
            amax = fmaxf(amax, fabsf(qv[e]));
        }
    }
    // Lanes 0-7 share one 32-block, 8-15 the next, ... -> xor 1,2,4.
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    const float qd = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qpack = 0;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int q0 = __float2int_rn(qv[e] * inv_d);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        qpack |= (q0 & 0xFF) << (e * 8);
    }

    __shared__ float s_wave[2];
    float rmax = -1e30f;
    float rsum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = t_start; t < t_end; ++t) {
        const unsigned char* kbp = k_arena + (long long)t * k_rb + (long long)kvh * k_hb + blk * 36;
        const float kd = __half2float(*reinterpret_cast<const __half*>(kbp));
        const int kword = *reinterpret_cast<const int*>(kbp + 4 + in_blk);
        int idot = __builtin_amdgcn_sudot4(true, qpack, true, kword, 0, false);
        float partial = (float)idot * (qd * kd);
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) partial += __shfl_xor(partial, s);
        if (lane == 0) s_wave[wave] = partial;
        __syncthreads();
        float total = 0.0f;
        for (int w = 0; w < n_waves; ++w) total += s_wave[w];
        __syncthreads();
        const int dist = abs_i - t;
        float sc = total * inv_sqrt_d;
        if (rel_row != nullptr && dist >= 0 && dist < rel_extent) {
            sc += grim_inkling2_rel_dot(rel_row, rel_proj_t, dist, d_rel);
        }
        const float m_new = fmaxf(rmax, sc);
        const float alpha = (rmax > -1e20f) ? expf(rmax - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        rmax = m_new;
        rsum = rsum * alpha + p;

        const unsigned char* vbp = v_arena + (long long)t * v_rb + (long long)kvh * v_hb + blk * 20;
        const float vd = __half2float(*reinterpret_cast<const __half*>(vbp));
        const float vm = __half2float(*reinterpret_cast<const __half*>(vbp + 2));
        // Q4_1 packs element e as byte (e & 15), low nibble for e < 16 and
        // high nibble for e >= 16 (the scalar kernel's half-block layout).
        const int b_off = in_blk & 15;
        const bool hi_nib = in_blk >= 16;
        const unsigned char c0 = vbp[4 + b_off];
        const unsigned char c1 = vbp[4 + b_off + 1];
        const unsigned char c2 = vbp[4 + b_off + 2];
        const unsigned char c3 = vbp[4 + b_off + 3];
        const int n0 = hi_nib ? ((c0 >> 4) & 0x0F) : (c0 & 0x0F);
        const int n1 = hi_nib ? ((c1 >> 4) & 0x0F) : (c1 & 0x0F);
        const int n2 = hi_nib ? ((c2 >> 4) & 0x0F) : (c2 & 0x0F);
        const int n3 = hi_nib ? ((c3 >> 4) & 0x0F) : (c3 & 0x0F);
        acc[0] = acc[0] * alpha + p * (vd * (float)n0 + vm);
        acc[1] = acc[1] * alpha + p * (vd * (float)n1 + vm);
        acc[2] = acc[2] * alpha + p * (vd * (float)n2 + vm);
        acc[3] = acc[3] * alpha + p * (vd * (float)n3 + vm);
    }

    if (num_splits == 1) {
        float scale_o = 0.0f;
        if (sinks != nullptr) {
            const float sink_l = sinks[(long long)qi * num_heads + h];
            const float m_fin = fmaxf(rmax, sink_l);
            const float alpha_s = (rmax > -1e20f) ? expf(rmax - m_fin) : 0.0f;
            const float denom = rsum * alpha_s + expf(sink_l - m_fin);
            scale_o = (denom > 0.0f) ? (alpha_s / denom) : 0.0f;
        } else {
            scale_o = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int idx = my_e0 + e;
            if (idx < head_dim) out[q_offset + idx] = acc[e] * scale_o;
        }
    } else {
        const long long stride = head_dim + 2;
        const long long off = (((long long)qi * num_heads + h) * num_splits + split_id) * stride;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int idx = my_e0 + e;
            if (idx < head_dim) partial_buf[off + idx] = acc[e];
        }
        if (tid == 0) {
            partial_buf[off + head_dim] = rmax;
            partial_buf[off + head_dim + 1] = rsum;
        }
    }
}

extern "C" __global__ void grim_qkv_attention_inkling2_splitk_reduce(
    const float* __restrict__ partial_buf,
    const float* __restrict__ sinks,
    float* __restrict__ out,
    int num_heads, int head_dim, int seq_len, int num_splits
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int tid = threadIdx.x;
    if (qi >= seq_len || h >= num_heads || tid >= head_dim) return;
    const long long stride = head_dim + 2;
    const long long base = ((long long)qi * num_heads + h) * num_splits * stride;

    float m_fin = (sinks != nullptr) ? sinks[(long long)qi * num_heads + h] : -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = partial_buf[base + s * stride + head_dim];
        m_fin = fmaxf(m_fin, ms);
    }
    float denom = (sinks != nullptr) ? expf(sinks[(long long)qi * num_heads + h] - m_fin) : 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const long long off = base + s * stride;
        const float ms = partial_buf[off + head_dim];
        const float ls = partial_buf[off + head_dim + 1];
        if (ls > 0.0f) {
            const float w = expf(ms - m_fin);
            denom += ls * w;
            acc += partial_buf[off + tid] * w;
        }
    }
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    out[((long long)qi * num_heads + h) * head_dim + tid] = acc * inv;
}

// Per-(token, head) scaled + optional log-position-scaled L2 clip in-place on GPU.
// Grid: (seq_len * num_heads, 1, 1), Block: (min(dim, 128), 1, 1).
extern "C" __global__ void grim_inkling2_l2_clip(
    float* __restrict__ data,            // [seq_len, num_heads, dim]
    const float* __restrict__ scale,     // nullable: [num_heads, dim]
    const float* __restrict__ pos_scale, // nullable: [seq_len]
    float threshold,
    int seq_len, int num_heads, int dim
) {
    const int row = blockIdx.x;
    if (row >= seq_len * num_heads) return;
    const int s = row / num_heads;
    const int h = row % num_heads;
    const int tid = threadIdx.x;
    const float ps = (pos_scale != nullptr) ? pos_scale[s] : 1.0f;
    float* row_ptr = data + (long long)row * dim;

    __shared__ float s_sum[128];
    float local_sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float v = row_ptr[d];
        if (scale != nullptr) {
            v *= scale[(long long)h * dim + d];
        }
        v *= ps;
        row_ptr[d] = v;
        local_sq += v * v;
    }
    s_sum[tid] = local_sq;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    const float norm = sqrtf(s_sum[0]);
    const float fac = fminf(threshold / (norm + 1e-6f), 1.0f);
    if (fac < 1.0f) {
        for (int d = tid; d < dim; d += blockDim.x) {
            row_ptr[d] *= fac;
        }
    }
}

// Compute Inkling-2 log-position scale vector on device from graph scalars
// (`scalars[1] == cache_offset`) so capture and eager apply identical scaling.
extern "C" __global__ void grim_inkling2_pos_scale(
    const int* __restrict__ scalars, // scalars[1] = cache_offset
    float* __restrict__ out,         // [seq_len]
    int seq_len,
    float alpha,
    float n_floor
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= seq_len) return;
    const double p = (double)(scalars[1] + s) + 1.0;
    const double ratio = p / (double)n_floor;
    const double r = (ratio > 1.0) ? ratio : 1.0;
    out[s] = 1.0f + alpha * (float)log(r);
}

// Derive per-row causal device scalars `[kv_len, cache_offset]` for row `row_off`
// inside a row-exact `seq > 1` graph capture loop:
//   out[0] = base[1] + row_off + 1   (causal kv_len for this row)
//   out[1] = base[1] + row_off       (destination row / cache_offset for this row)
extern "C" __global__ void grim_inkling2_offset_scalars(
    const int* __restrict__ base_scalars,
    int* __restrict__ out_scalars,
    int row_off
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int co = base_scalars[1] + row_off;
        out_scalars[0] = co + 1;
        out_scalars[1] = co;
        const int real_seq = base_scalars[2];
        out_scalars[2] = (real_seq <= 0 || row_off < real_seq) ? 1 : 0;
    }
}

// In-place attn[i] *= sigmoid(gate[i])
extern "C" __global__ void grim_inkling2_gated_sigmoid_mul(
    float* __restrict__ attn,
    const float* __restrict__ gate,
    long long n_elems
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_elems) return;
    const float g = gate[tid];
    attn[tid] *= 1.0f / (1.0f + expf(-g));
}

// Softcapped SwiGLU for MoE expert: gu [m, 2*inter] -> out_h [m, inter]
extern "C" __global__ void grim_inkling2_moe_swiglu_softcap(
    const float* __restrict__ gu,
    float* __restrict__ out_h,
    int m, int inter, float s13, float gate_cap, float up_cap, int interleaved
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)m * inter;
    if (tid >= total) return;
    const int r = (int)(tid / inter);
    const int i = (int)(tid % inter);
    const long long base = (long long)r * (2 * inter);
    const float g_raw = interleaved ? gu[base + 2 * i] : gu[base + i];
    const float u_raw = interleaved ? gu[base + 2 * i + 1] : gu[base + inter + i];
    const float g = g_raw * s13;
    const float u = u_raw * s13;
    const float gc = tanhf(g / gate_cap) * gate_cap;
    const float uc = tanhf(u / up_cap) * up_cap;
    const float sig = 1.0f / (1.0f + expf(-g));
    out_h[tid] = gc * sig * uc;
}

// Fused SwiGLU+softcap -> Q8_1 quantization (1 wave32 = 1 Q8_1 block of 32 elems).
// Eliminates intermediate h_dev global write/read + separate quantize_q8_1 launch.
// GhostCrow fused MoE SwiGLU+softcap -> Q8_1 (exact ABI drop-in for grim_inkling2_moe_swiglu_softcap_q8_1).
extern "C" __global__ void __launch_bounds__(32) grim_ghost_crow_moe_swiglu_softcap_q8_1(
    const float* __restrict__ gu,
    unsigned char* __restrict__ out_q81,
    int m, int inter, float s13, float gate_cap, float up_cap, int interleaved
) {
    const int blk = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_blks = inter / 32;
    if (r >= m || blk >= n_blks) return;
    const int i = blk * 32 + lane;
    const long long base = (long long)r * (2 * inter);
    const float g_raw = interleaved ? gu[base + 2 * i] : gu[base + i];
    const float u_raw = interleaved ? gu[base + 2 * i + 1] : gu[base + inter + i];
    const float g = g_raw * s13;
    const float u = u_raw * s13;
    const float gc = tanhf(g / gate_cap) * gate_cap;
    const float uc = tanhf(u / up_cap) * up_cap;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float val = gc * sig * uc;

    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int q = max(-127, min(127, (int)rintf(val * inv_d)));
    float sum_v = (float)q * d;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_v += __shfl_xor(sum_v, off);
    }

    unsigned char* dst = out_q81 + ((long long)r * n_blks + blk) * 36;
    if (lane == 0) {
        __half d_h = __float2half(d);
        __half s_h = __float2half(sum_v);
        *(unsigned short*)(dst + 0) = *(const unsigned short*)&d_h;
        *(unsigned short*)(dst + 2) = *(const unsigned short*)&s_h;
    }
    ((signed char*)(dst + 4))[lane] = (signed char)q;
}

extern "C" __global__ void __launch_bounds__(32) grim_inkling2_moe_swiglu_softcap_q8_1(
    const float* __restrict__ gu,
    unsigned char* __restrict__ out_q81,
    int m, int inter, float s13, float gate_cap, float up_cap, int interleaved
) {
    const int blk = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_blks = inter / 32;
    if (r >= m || blk >= n_blks) return;
    const int i = blk * 32 + lane;
    const long long base = (long long)r * (2 * inter);
    const float g_raw = interleaved ? gu[base + 2 * i] : gu[base + i];
    const float u_raw = interleaved ? gu[base + 2 * i + 1] : gu[base + inter + i];
    const float g = g_raw * s13;
    const float u = u_raw * s13;
    const float gc = tanhf(g / gate_cap) * gate_cap;
    const float uc = tanhf(u / up_cap) * up_cap;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float val = gc * sig * uc;

    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int q = max(-127, min(127, (int)rintf(val * inv_d)));
    float sum_v = (float)q * d;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_v += __shfl_xor(sum_v, off);
    }

    unsigned char* dst = out_q81 + ((long long)r * n_blks + blk) * 36;
    if (lane == 0) {
        __half d_h = __float2half(d);
        __half s_h = __float2half(sum_v);
        *(unsigned short*)(dst + 0) = *(const unsigned short*)&d_h;
        *(unsigned short*)(dst + 2) = *(const unsigned short*)&s_h;
    }
    ((signed char*)(dst + 4))[lane] = (signed char)q;
}

// Slice [seq, full_vocab] -> [seq, unpadded_vocab] + softcap(l, cap)
extern "C" __global__ void grim_inkling2_logit_softcap(
    const float* __restrict__ logits,
    float* __restrict__ out,
    int seq, int full_vocab, int unpadded_vocab, float cap
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)seq * unpadded_vocab;
    if (tid >= total) return;
    const int s = (int)(tid / unpadded_vocab);
    const int v = (int)(tid % unpadded_vocab);
    const float l = logits[(long long)s * full_vocab + v];
    out[tid] = tanhf(l / cap) * cap;
}

// Project clipped rel [seq * nq, d_rel] x rel_proj [d_rel, rel_extent] -> [seq * nq, rel_extent]
extern "C" __global__ void grim_inkling2_rel_proj(
    const float* __restrict__ rel,
    const float* __restrict__ proj,
    float* __restrict__ out,
    int rows, int d_rel, int rel_extent
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * rel_extent;
    if (tid >= total) return;
    const int r = (int)(tid / rel_extent);
    const int e = (int)(tid % rel_extent);
    const float* r_ptr = rel + (long long)r * d_rel;
    float acc = 0.0f;
    for (int d = 0; d < d_rel; ++d) {
        acc += r_ptr[d] * proj[(long long)d * rel_extent + e];
    }
    out[tid] = acc;
}

// Cooperative 128-thread reduction for large-K (d_rel >= 64) projections:
// msg_gate (4608x64), router (2304x128), k/v_conv_proj (2304x32).
// Grid: (rel_extent, rows, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) grim_inkling2_rel_proj_reduce(
    const float* __restrict__ rel,
    const float* __restrict__ proj,
    float* __restrict__ out,
    int rows, int d_rel, int rel_extent
) {
    const int e = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= rows || e >= rel_extent) return;
    const int tid = threadIdx.x;
    const float* r_ptr = rel + (long long)r * d_rel;
    float acc = 0.0f;
    for (int d = tid; d < d_rel; d += 128) {
        acc += r_ptr[d] * proj[(long long)d * rel_extent + e];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off);
    }
    __shared__ float s_w[4];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? s_w[lane] : 0.0f;
        v += __shfl_xor(v, 2);
        v += __shfl_xor(v, 1);
        if (lane == 0) out[(long long)r * rel_extent + e] = v;
    }
}

// Gather x_all [seq, hidden] -> x_out [m, hidden] using tok_ids[offset..offset+m]
extern "C" __global__ void grim_inkling2_moe_gather(
    const float* __restrict__ x_all,
    const float* __restrict__ tok_ids,
    float* __restrict__ x_out,
    int offset, int m, int hidden
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)m * hidden;
    if (tid >= total) return;
    const int r = (int)(tid / hidden);
    const int c = (int)(tid % hidden);
    const int s = (int)tok_ids[offset + r];
    x_out[tid] = x_all[(long long)s * hidden + c];
}

// Weighted scatter-add y_in [m, hidden] -> out_acc [seq, hidden] using tok_ids/weights[offset..offset+m]
extern "C" __global__ void grim_inkling2_moe_scatter_add(
    const float* __restrict__ y_in,
    const float* __restrict__ tok_ids,
    const float* __restrict__ weights,
    float* __restrict__ out_acc,
    int offset, int m, int hidden, float s2
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)m * hidden;
    if (tid >= total) return;
    const int r = (int)(tid / hidden);
    const int c = (int)(tid % hidden);
    const int s = (int)tok_ids[offset + r];
    const float w = weights[offset + r] * s2;
    out_acc[(long long)s * hidden + c] += w * y_in[tid];
}

// Sigmoid top-k router on GPU: logits [seq, n_exp], optional bias [n_exp] ->
// out_ids [seq, k_top] (u32), out_weights [seq, k_top] (f32).
// Selection uses sigmoid(logit) + bias; weights use unbiased sigmoid(logit) normalized by sum + 1e-20 * route_scale.
// Wave32 parallel (32 threads/CTA): parallel expf + LDS + wave32 argmax passes (zero global sort writes).
extern "C" __global__ void __launch_bounds__(32) grim_inkling2_sigmoid_topk_router(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    unsigned int* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int seq, int n_exp, int k_top, float route_scale
) {
    const int s = blockIdx.x;
    if (s >= seq) return;
    const int lane = threadIdx.x;
    const float* row = logits + (long long)s * n_exp;
    unsigned int* ids = out_ids + (long long)s * k_top;
    float* wts = out_weights + (long long)s * k_top;

    __shared__ float s_sc[256];
    __shared__ float s_sig[256];
    for (int e = lane; e < n_exp; e += 32) {
        float sig = 1.0f / (1.0f + expf(-row[e]));
        s_sig[e] = sig;
        s_sc[e] = (bias != nullptr) ? (sig + bias[e]) : sig;
    }
    __builtin_amdgcn_wave_barrier();

    float sum = 1e-20f;
    float chosen_sig[16];
    unsigned int chosen_id[16];
    for (int j = 0; j < k_top; ++j) {
        float best_sc = -1e30f;
        int best_e = 0;
        for (int e = lane; e < n_exp; e += 32) {
            float v = s_sc[e];
            if (v > best_sc || (v == best_sc && e < best_e)) {
                best_sc = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sc = __shfl_xor(best_sc, off);
            int o_e = __shfl_xor(best_e, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                best_sc = o_sc;
                best_e = o_e;
            }
        }
        if (lane == 0) {
            chosen_id[j] = (unsigned int)best_e;
            chosen_sig[j] = s_sig[best_e];
            sum += s_sig[best_e];
            s_sc[best_e] = -1e30f;
        }
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 0) {
        const float inv = route_scale / sum;
        for (int j = 0; j < k_top; ++j) {
            ids[j] = chosen_id[j];
            wts[j] = chosen_sig[j] * inv;
        }
    }
}

// Per-row RMSNorm on GPU: x [rows, dim] -> out [rows, dim] (w nullable)
extern "C" __global__ void grim_inkling2_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows, int dim, float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + (long long)row * dim;
    float* orow = out + (long long)row * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int j = 0; j < nw; ++j) tot += s_wave[j];
        s_wave[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_wave[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i] * inv;
        if (w != nullptr) v *= w[i];
        orow[i] = v;
    }
}

// Static short-conv on GPU: 1 thread per channel, updates state [k-1, dim] in-place
extern "C" __global__ void grim_inkling2_sconv_static(
    const float* __restrict__ x,
    const float* __restrict__ w_static,
    float* __restrict__ state,
    float* __restrict__ out,
    int seq, int dim, int k, int prev_len,
    const int* __restrict__ scalars,
    float* __restrict__ snap_dst,
    float* __restrict__ rec_dst
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const float norm = rsqrtf((float)k + 1.0f);
    const int hist = k - 1;
    float ring[8];
    for (int i = 0; i < hist && i < 8; ++i) {
        ring[i] = (i < prev_len) ? state[(long long)i * dim + c] : 0.0f;
        if (snap_dst != nullptr) snap_dst[(long long)i * dim + c] = state[(long long)i * dim + c];
    }
    for (int s = 0; s < seq; ++s) {
        const float cur = x[(long long)s * dim + c];
        if (rec_dst != nullptr) rec_dst[(long long)s * dim + c] = cur;
        float acc = cur;
        for (int tap = 0; tap < k; ++tap) {
            float src = 0.0f;
            if (tap == 0) {
                src = cur;
            } else if (tap <= s) {
                src = x[(long long)(s - tap) * dim + c];
            } else {
                const int back = tap - s;
                if (back <= prev_len && back <= hist) {
                    src = ring[prev_len - back];
                }
            }
            acc += src * w_static[(long long)tap * dim + c];
        }
        out[(long long)s * dim + c] = acc * norm;
    }
    // Update ring state to last min(prev_len + eff_seq, hist) rows
    const int eff_seq = (scalars != nullptr && scalars[2] >= 0 && scalars[2] < seq) ? scalars[2] : seq;
    const int new_len = (prev_len + eff_seq < hist) ? (prev_len + eff_seq) : hist;
    for (int i = 0; i < new_len; ++i) {
        const int age = new_len - 1 - i; // 0 = most recent (s = eff_seq-1)
        float val = 0.0f;
        if (age < eff_seq) {
            val = x[(long long)(eff_seq - 1 - age) * dim + c];
        } else {
            const int back = age - eff_seq + 1;
            if (back <= prev_len) val = ring[prev_len - back];
        }
        state[(long long)i * dim + c] = val;
    }
}

// Fused RMSNorm(h) + RMSNorm(m) + Concat2D([hn, mn]) on GPU.
// Grid: (seq * 2, 1, 1) — blockIdx.y/even-odd: blockIdx.x = s * 2 + (0=h, 1=m).
// Eliminates 2 intermediate allocations and 2 kernel launches per msg_gate call.
extern "C" __global__ void grim_inkling2_rmsnorm_pair_concat(
    const float* __restrict__ h,
    const float* __restrict__ m,
    float* __restrict__ out, // [seq, 2 * dim]
    int seq, int dim, float eps
) {
    const int idx = blockIdx.x;
    if (idx >= seq * 2) return;
    const int s = idx >> 1;
    const int which = idx & 1; // 0 = h, 1 = m
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* xr = (which == 0 ? h : m) + (long long)s * dim;
    float* orow = out + (long long)s * (2 * dim) + (long long)which * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int j = 0; j < nw; ++j) tot += s_wave[j];
        s_wave[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_wave[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv;
    }
}

// Fused add_inplace(a, b) + rmsnorm(a, w) -> out.
// Updates a[i] += b[i] in-place and writes out[i] = rmsnorm(a, w).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void grim_inkling2_add_rmsnorm(
    float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ w, // nullable
    float* __restrict__ out,
    int rows, int dim, float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float* ar = a + (long long)row * dim;
    const float* br = b + (long long)row * dim;
    float* orow = out + (long long)row * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = ar[i] + br[i];
        ar[i] = v;
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int j = 0; j < nw; ++j) tot += s_wave[j];
        s_wave[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_wave[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = ar[i] * inv;
        if (w != nullptr) v *= w[i];
        orow[i] = v;
    }
}

// Fused static short-conv + per-(token, head) unweighted L2 clip.
// Grid: (num_heads, 1, 1), Block: (min(head_dim, 128), 1, 1).
// Eliminates the separate grim_inkling2_l2_clip launch on k_conv.
extern "C" __global__ void grim_inkling2_sconv_static_l2_clip(
    const float* __restrict__ x,
    const float* __restrict__ w_static,
    float* __restrict__ state,
    float* __restrict__ out,
    int seq, int num_heads, int head_dim, int k, int prev_len,
    float threshold,
    const int* __restrict__ scalars,
    float* __restrict__ snap_dst,
    float* __restrict__ rec_dst
) {
    const int h = blockIdx.x;
    if (h >= num_heads) return;
    const int dim = num_heads * head_dim;
    const int tid = threadIdx.x;
    const float norm = rsqrtf((float)k + 1.0f);
    const int hist = k - 1;
    const int eff_seq = (scalars != nullptr && scalars[2] >= 0 && scalars[2] < seq) ? scalars[2] : seq;
    const int new_len = (prev_len + eff_seq < hist) ? (prev_len + eff_seq) : hist;

    // 1. Run static short-conv per channel owned by this thread.
    for (int d = tid; d < head_dim; d += blockDim.x) {
        const int c = h * head_dim + d;
        float ring[8];
        for (int i = 0; i < hist && i < 8; ++i) {
            ring[i] = (i < prev_len) ? state[(long long)i * dim + c] : 0.0f;
            if (snap_dst != nullptr) snap_dst[(long long)i * dim + c] = state[(long long)i * dim + c];
        }
        for (int s = 0; s < seq; ++s) {
            const float cur = x[(long long)s * dim + c];
            if (rec_dst != nullptr) rec_dst[(long long)s * dim + c] = cur;
            float acc = cur;
            for (int tap = 0; tap < k; ++tap) {
                float src = 0.0f;
                if (tap == 0) {
                    src = cur;
                } else if (tap <= s) {
                    src = x[(long long)(s - tap) * dim + c];
                } else {
                    const int back = tap - s;
                    if (back <= prev_len && back <= hist) {
                        src = ring[prev_len - back];
                    }
                }
                acc += src * w_static[(long long)tap * dim + c];
            }
            out[(long long)s * dim + c] = acc * norm;
        }
        for (int i = 0; i < new_len; ++i) {
            const int age = new_len - 1 - i;
            float val = 0.0f;
            if (age < eff_seq) {
                val = x[(long long)(eff_seq - 1 - age) * dim + c];
            } else {
                const int back = age - eff_seq + 1;
                if (back <= prev_len) val = ring[prev_len - back];
            }
            state[(long long)i * dim + c] = val;
        }
    }

    // 2. Per-token unweighted L2 clip in-place on out[s, h, :].
    __shared__ float s_sum[128];
    for (int s = 0; s < seq; ++s) {
        float* row_ptr = out + (long long)s * dim + (long long)h * head_dim;
        float local_sq = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            float v = row_ptr[d];
            local_sq += v * v;
        }
        s_sum[tid] = local_sq;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (tid < off) s_sum[tid] += s_sum[tid + off];
            __syncthreads();
        }
        const float fac = fminf(threshold / (sqrtf(s_sum[0]) + 1e-6f), 1.0f);
        if (fac < 1.0f) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                row_ptr[d] *= fac;
            }
        }
        __syncthreads();
    }
}

// Dynamic short-conv on GPU with precomputed taps [seq, heads * k]
extern "C" __global__ void grim_inkling2_sconv_dynamic(
    const float* __restrict__ x,
    const float* __restrict__ taps,
    const float* __restrict__ w_static,
    float* __restrict__ state,
    float* __restrict__ out,
    int seq, int heads, int head_dim, int k, int prev_len,
    const int* __restrict__ scalars,
    float* __restrict__ snap_dst,
    float* __restrict__ rec_dst
) {
    const int dim = heads * head_dim;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int h = c / head_dim;
    const float norm = rsqrtf(2.0f * (float)k + 1.0f);
    const int hist = k - 1;
    float ring[8];
    for (int i = 0; i < hist && i < 8; ++i) {
        ring[i] = (i < prev_len) ? state[(long long)i * dim + c] : 0.0f;
        if (snap_dst != nullptr) snap_dst[(long long)i * dim + c] = state[(long long)i * dim + c];
    }
    for (int s = 0; s < seq; ++s) {
        const float cur = x[(long long)s * dim + c];
        if (rec_dst != nullptr) rec_dst[(long long)s * dim + c] = cur;
        float acc = cur;
        const float* t_row = taps + ((long long)s * heads + h) * k;
        for (int tap = 0; tap < k; ++tap) {
            float src = 0.0f;
            if (tap == 0) {
                src = cur;
            } else if (tap <= s) {
                src = x[(long long)(s - tap) * dim + c];
            } else {
                const int back = tap - s;
                if (back <= prev_len && back <= hist) {
                    src = ring[prev_len - back];
                }
            }
            acc += src * (w_static[(long long)tap * dim + c] + t_row[tap]);
        }
        out[(long long)s * dim + c] = acc * norm;
    }
    const int eff_seq = (scalars != nullptr && scalars[2] >= 0 && scalars[2] < seq) ? scalars[2] : seq;
    const int new_len = (prev_len + eff_seq < hist) ? (prev_len + eff_seq) : hist;
    for (int i = 0; i < new_len; ++i) {
        const int age = new_len - 1 - i;
        float val = 0.0f;
        if (age < eff_seq) {
            val = x[(long long)(eff_seq - 1 - age) * dim + c];
        } else {
            const int back = age - eff_seq + 1;
            if (back <= prev_len) val = ring[prev_len - back];
        }
        state[(long long)i * dim + c] = val;
    }
}

struct GrimSconvRestoreDesc {
    float* ring;
    const float* snap;
    const float* rec;
    int dim;
    int hist;
    int old_len;
    int rec_seq;
    int _pad;
};

// Batched exact short-conv ring rollback: 1 CTA per ring replaces up to 576 copyBuffer calls.
extern "C" __global__ void grim_inkling2_sconv_restore_batch(
    const GrimSconvRestoreDesc* __restrict__ descs,
    int n_descs,
    int keep
) {
    const int di = blockIdx.x;
    if (di >= n_descs) return;
    const GrimSconvRestoreDesc d = descs[di];
    if (d.ring == nullptr || d.snap == nullptr || d.rec == nullptr || d.dim <= 0) return;
    const int k_clamped = (keep < d.rec_seq) ? keep : d.rec_seq;
    int new_len = d.old_len + k_clamped;
    if (new_len > d.hist) new_len = d.hist;
    const int tid = threadIdx.x;
    for (int lag = 0; lag < new_len; ++lag) {
        const int t = k_clamped - new_len + lag;
        const float* src_row;
        if (t < 0) {
            int sr = d.old_len + t;
            if (sr < 0) sr = 0;
            src_row = d.snap + (long long)sr * d.dim;
        } else {
            int sr = t;
            int max_sr = (d.rec_seq > 0) ? (d.rec_seq - 1) : 0;
            if (sr > max_sr) sr = max_sr;
            src_row = d.rec + (long long)sr * d.dim;
        }
        float* dst_row = d.ring + (long long)lag * d.dim;
        for (int c = tid; c < d.dim; c += blockDim.x) {
            dst_row[c] = src_row[c];
        }
    }
}

// Elementwise in-place add: dst[i] += src[i]
extern "C" __global__ void grim_inkling2_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    long long n
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    dst[tid] += src[tid];
}

// Concatenate a [seq, dim] and b [seq, dim] -> out [seq, 2*dim]
extern "C" __global__ void grim_inkling2_concat_2d(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int seq, int dim
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)seq * 2 * dim;
    if (tid >= total) return;
    const int s = (int)(tid / (2 * dim));
    const int c = (int)(tid % (2 * dim));
    out[tid] = (c < dim) ? a[(long long)s * dim + c] : b[(long long)s * dim + (c - dim)];
}

// Message gate combine: out[i] = (1 - tanh(f[i])) * h[i] + tanh(a[i]) * m[i]
extern "C" __global__ void grim_inkling2_msg_gate_combine(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const float* __restrict__ f,
    const float* __restrict__ a,
    float* __restrict__ out,
    long long n
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    out[tid] = (1.0f - tanhf(f[tid])) * h[tid] + tanhf(a[tid]) * m[tid];
}

// Block-attention residual pooling on GPU:
// states: [n_blocks, seq, dim] (nullable when n_blocks == 0)
// cur:    [seq, dim]
// queries:[nq, dim]
// out:    [nq, seq, dim]
extern "C" __global__ void grim_inkling2_block_attn(
    const float* __restrict__ states,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int n_blocks, int nq, int seq, int dim, float eps
) {
    const int s = blockIdx.x;
    const int q = blockIdx.y;
    if (s >= seq || q >= nq) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int total_states = n_blocks + 1;
    const float* qv = queries + (long long)q * dim;
    const float inv_sqrt_d = rsqrtf((float)dim);

    __shared__ float s_wave[8];
    __shared__ float s_scores[32];
    __shared__ float s_inv_rms[32];

    for (int st = 0; st < total_states && st < 32; ++st) {
        const float* sv = (st < n_blocks)
            ? (states + ((long long)st * seq + s) * dim)
            : (cur + (long long)s * dim);
        float ss = 0.0f;
        float dot = 0.0f;
        for (int i = tid; i < dim; i += blockDim.x) {
            const float v = sv[i];
            ss += v * v;
            dot += v * qv[i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor(ss, off);
            dot += __shfl_xor(dot, off);
        }
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        float tot_ss = 0.0f;
        if (tid == 0) {
            for (int w = 0; w < nw; ++w) tot_ss += s_wave[w];
            s_inv_rms[st] = rsqrtf(tot_ss / (float)dim + eps);
        }
        __syncthreads();
        if (lane == 0) s_wave[wave] = dot;
        __syncthreads();
        if (tid == 0) {
            float tot_dot = 0.0f;
            for (int w = 0; w < nw; ++w) tot_dot += s_wave[w];
            s_scores[st] = (tot_dot * s_inv_rms[st]) * inv_sqrt_d;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e30f;
        for (int st = 0; st < total_states && st < 32; ++st) {
            if (s_scores[st] > mx) mx = s_scores[st];
        }
        float sum = 0.0f;
        for (int st = 0; st < total_states && st < 32; ++st) {
            s_scores[st] = expf(s_scores[st] - mx);
            sum += s_scores[st];
        }
        const float inv_sum = 1.0f / sum;
        for (int st = 0; st < total_states && st < 32; ++st) {
            s_scores[st] *= inv_sum;
        }
    }
    __syncthreads();

    float* dst = out + ((long long)q * seq + s) * dim;
    for (int i = tid; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int st = 0; st < total_states && st < 32; ++st) {
            const float* sv = (st < n_blocks)
                ? (states + ((long long)st * seq + s) * dim)
                : (cur + (long long)s * dim);
            // values are the NORMED states (unweighted RMS): normalization
            // scales the values, not only the scores
            acc += s_scores[st] * sv[i] * s_inv_rms[st];
        }
        dst[i] = acc;
    }
}

// Lever R (GRIM_BLOCK_ATTN_RMSNORM=1): fused block_attn (nq=1) + RMSNorm.
// Writes both optional raw_out [seq, dim] and norm_out [seq, dim].
extern "C" __global__ void grim_inkling2_block_attn_rmsnorm(
    const float* __restrict__ states,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    const float* __restrict__ norm_w,
    float* __restrict__ norm_out,
    float* __restrict__ raw_out,
    int n_blocks, int seq, int dim, float eps
) {
    const int s = blockIdx.x;
    if (s >= seq) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int total_states = n_blocks + 1;
    const float* qv = queries;
    const float inv_sqrt_d = rsqrtf((float)dim);

    __shared__ float s_wave[8];
    __shared__ float s_scores[32];
    __shared__ float s_inv_rms[32];

    for (int st = 0; st < total_states && st < 32; ++st) {
        const float* sv = (st < n_blocks)
            ? (states + ((long long)st * seq + s) * dim)
            : (cur + (long long)s * dim);
        float ss = 0.0f;
        float dot = 0.0f;
        for (int i = tid; i < dim; i += blockDim.x) {
            const float v = sv[i];
            ss += v * v;
            dot += v * qv[i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor(ss, off);
            dot += __shfl_xor(dot, off);
        }
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot_ss = 0.0f;
            for (int w = 0; w < nw; ++w) tot_ss += s_wave[w];
            s_inv_rms[st] = rsqrtf(tot_ss / (float)dim + eps);
        }
        __syncthreads();
        if (lane == 0) s_wave[wave] = dot;
        __syncthreads();
        if (tid == 0) {
            float tot_dot = 0.0f;
            for (int w = 0; w < nw; ++w) tot_dot += s_wave[w];
            s_scores[st] = (tot_dot * s_inv_rms[st]) * inv_sqrt_d;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e30f;
        for (int st = 0; st < total_states && st < 32; ++st) {
            if (s_scores[st] > mx) mx = s_scores[st];
        }
        float sum = 0.0f;
        for (int st = 0; st < total_states && st < 32; ++st) {
            s_scores[st] = expf(s_scores[st] - mx);
            sum += s_scores[st];
        }
        const float inv_sum = 1.0f / sum;
        for (int st = 0; st < total_states && st < 32; ++st) {
            s_scores[st] *= inv_sum;
        }
    }
    __syncthreads();

    float* ndst = norm_out + (long long)s * dim;
    float* rdst = raw_out ? (raw_out + (long long)s * dim) : nullptr;
    float out_ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int st = 0; st < total_states && st < 32; ++st) {
            const float* sv = (st < n_blocks)
                ? (states + ((long long)st * seq + s) * dim)
                : (cur + (long long)s * dim);
            acc += s_scores[st] * sv[i] * s_inv_rms[st];
        }
        if (rdst) rdst[i] = acc;
        ndst[i] = acc;
        out_ss += acc * acc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        out_ss += __shfl_xor(out_ss, off);
    }
    if (lane == 0) s_wave[wave] = out_ss;
    __syncthreads();
    if (tid == 0) {
        float tot_ss = 0.0f;
        for (int w = 0; w < nw; ++w) tot_ss += s_wave[w];
        s_inv_rms[0] = rsqrtf(tot_ss / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        const float w = norm_w ? norm_w[i] : 1.0f;
        ndst[i] = ndst[i] * inv_rms * w;
    }
}

// ─── Inkling-2-Mini f32 SIMT attention (full precision KV) ─────────────
// One block per (query position, head); blockDim = head_dim threads, one
// channel each. Scores in dynamic shared memory. f32 K/V + f32 math — the
// precision path for models whose block-state pooling is near-tie sensitive.
extern "C" __global__ void grim_inkling2_attn_f32(
    const float* __restrict__ q,          // [seq, nq, hd]
    const float* __restrict__ k,          // [kv_len, nkv, hd]
    const float* __restrict__ v,
    const float* __restrict__ rel_q,      // nullable [seq, nq, d_rel]
    const float* __restrict__ rel_proj_t, // nullable [extent, d_rel]
    const float* __restrict__ sinks,      // nullable [seq, nq]
    float* __restrict__ out,              // [seq, nq, hd]
    int nq, int nkv, int hd, int seq, int kv_len, int cache_offset,
    int window, int d_rel, int extent, float inv_sqrt_d
) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (qi >= seq || h >= nq) return;
    const int kvh = h / (nq / nkv);
    extern __shared__ float smem[];
    float* scores = smem;
    const float qv = q[((long long)qi * nq + h) * hd + tid];
    for (int t = tid; t < kv_len; t += blockDim.x) {
        const float* kr = k + ((long long)t * nkv + kvh) * hd;
        float dot = 0.0f;
        for (int dd = 0; dd < hd; ++dd) dot += q[((long long)qi * nq + h) * hd + dd] * kr[dd];
        float z = dot * inv_sqrt_d;
        const int dist = (cache_offset + qi) - t;
        if (rel_q != nullptr && rel_proj_t != nullptr && dist >= 0 && dist < extent) {
            const float* rq = rel_q + ((long long)qi * nq + h) * d_rel;
            const float* rp = rel_proj_t + (long long)dist * d_rel;
            float rb = 0.0f;
            for (int dd = 0; dd < d_rel; ++dd) rb += rq[dd] * rp[dd];
            z += rb;
        }
        if (dist < 0 || (window > 0 && dist >= window)) z = -1e30f;
        scores[t] = z;
    }
    __syncthreads();
    __shared__ float mx;
    __shared__ float sm;
    if (tid == 0) {
        float m = -1e30f;
        for (int t = 0; t < kv_len; ++t) m = (scores[t] > m) ? scores[t] : m;
        float sk = (sinks != nullptr) ? sinks[(long long)qi * nq + h] : -1e30f;
        mx = (sk > m) ? sk : m;
        float sum = (sinks != nullptr) ? expf(sk - mx) : 0.0f;
        for (int t = 0; t < kv_len; ++t) {
            if (scores[t] > -1e29f) sum += expf(scores[t] - mx);
        }
        sm = sum;
    }
    __syncthreads();
    const float inv = 1.0f / sm;
    float acc = 0.0f;
    for (int t = 0; t < kv_len; ++t) {
        float w = (scores[t] <= -1e29f) ? 0.0f : expf(scores[t] - mx) * inv;
        acc += w * v[((long long)t * nkv + kvh) * hd + tid];
    }
    out[((long long)qi * nq + h) * hd + tid] = acc;
}


// Device-length variant of grim_inkling2_attn_f32 for decode-graph replay:
// kv_len and cache_offset are read from a device int buffer (written by an
// async H2D outside the capture bracket each step) instead of baked kernel
// params. All other scalars are constant per layer at decode (nq/nkv/hd/
// window/extent/inv_sqrt_d baked; seq==1).
// Wave-parallel single-pass online-softmax sliding-window devlen attention (head_dim=128).
// Replaces the serial tid==0 max/sum/expf loops AND removes the O(max_kv_len) dynamic LDS array.
// Grid: (seq, nq, 1), Block: 128 (4 wave32s per (qi, h)), static LDS ~2 KB.
extern "C" __global__ void grim_inkling2_attn_f32_devlen_wave(
    const float* __restrict__ q,          // [seq, nq, hd]
    const float* __restrict__ k,          // [kv_len, nkv, hd]
    const float* __restrict__ v,
    const float* __restrict__ rel_q,      // nullable [seq, nq, d_rel]
    const float* __restrict__ rel_proj_t, // nullable [extent, d_rel]
    const float* __restrict__ sinks,      // nullable [seq, nq]
    const int* __restrict__ scalars,      // device: [0]=kv_len [1]=cache_offset
    float* __restrict__ out,              // [seq, nq, hd]
    int nq, int nkv, int hd, int seq,
    int window, int d_rel, int extent, float inv_sqrt_d
) {
    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    if (qi >= seq || h >= nq) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int kv_len = scalars[0];
    const int cache_offset = scalars[1];
    const int kvh = h / (nq / nkv);
    const int q_pos = cache_offset + qi;
    const int t_start = (window > 0 && q_pos - window + 1 > 0) ? (q_pos - window + 1) : 0;
    const int t_end = (q_pos + 1 < kv_len) ? (q_pos + 1) : kv_len;

    const grim_f32_v4* q4 = reinterpret_cast<const grim_f32_v4*>(q + ((long long)qi * nq + h) * hd);
    const grim_f32_v4 qv = q4[lane];
    const float* rq = (rel_q != nullptr && rel_proj_t != nullptr)
        ? (rel_q + ((long long)qi * nq + h) * d_rel) : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = t_start + wave; t < t_end; t += 4) {
        const grim_f32_v4* k4 = reinterpret_cast<const grim_f32_v4*>(k + ((long long)t * nkv + kvh) * hd);
        const grim_f32_v4 kv = k4[lane];
        float dot = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], qv[3] * kv[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
        float z = dot * inv_sqrt_d;
        const int dist = q_pos - t;
        if (rq != nullptr && dist >= 0 && dist < extent) {
            const float* rp = rel_proj_t + (long long)dist * d_rel;
            float rb = 0.0f;
            for (int dd = lane; dd < d_rel; dd += 32) rb += rq[dd] * rp[dd];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) rb += __shfl_xor(rb, off);
            z += rb;
        }
        const float m_new = (z > m_w) ? z : m_w;
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float beta = expf(z - m_new);
        const grim_f32_v4* v4 = reinterpret_cast<const grim_f32_v4*>(v + ((long long)t * nkv + kvh) * hd);
        const grim_f32_v4 vv = v4[lane];
        a0 = fmaf(beta, vv[0], alpha * a0);
        a1 = fmaf(beta, vv[1], alpha * a1);
        a2 = fmaf(beta, vv[2], alpha * a2);
        a3 = fmaf(beta, vv[3], alpha * a3);
        l_w = alpha * l_w + beta;
        m_w = m_new;
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_acc[4][128];
    if (lane == 0) {
        smem_m[wave] = m_w;
        smem_l[wave] = l_w;
    }
    const int d0 = lane << 2;
    smem_acc[wave][d0 + 0] = a0;
    smem_acc[wave][d0 + 1] = a1;
    smem_acc[wave][d0 + 2] = a2;
    smem_acc[wave][d0 + 3] = a3;
    __syncthreads();

    if (wave == 0) {
        float mg = (sinks != nullptr) ? sinks[(long long)qi * nq + h] : -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (smem_l[w] > 0.0f && smem_m[w] > mg) mg = smem_m[w];
        }
        float lg = (sinks != nullptr) ? expf(sinks[(long long)qi * nq + h] - mg) : 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (smem_l[w] > 0.0f) {
                const float fac = expf(smem_m[w] - mg);
                lg += fac * smem_l[w];
                r0 = fmaf(fac, smem_acc[w][d0 + 0], r0);
                r1 = fmaf(fac, smem_acc[w][d0 + 1], r1);
                r2 = fmaf(fac, smem_acc[w][d0 + 2], r2);
                r3 = fmaf(fac, smem_acc[w][d0 + 3], r3);
            }
        }
        const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        grim_f32_v4* o4 = reinterpret_cast<grim_f32_v4*>(out + ((long long)qi * nq + h) * hd);
        grim_f32_v4 ov = {r0 * inv, r1 * inv, r2 * inv, r3 * inv};
        o4[lane] = ov;
    }
}

extern "C" __global__ void grim_inkling2_attn_f32_devlen(
    const float* __restrict__ q,          // [1, nq, hd]
    const float* __restrict__ k,          // [kv_len, nkv, hd]
    const float* __restrict__ v,
    const float* __restrict__ rel_q,      // nullable [1, nq, d_rel]
    const float* __restrict__ rel_proj_t, // nullable [extent, d_rel]
    const float* __restrict__ sinks,      // nullable [1, nq]
    const int* __restrict__ scalars,      // device: [0]=kv_len [1]=cache_offset
    float* __restrict__ out,              // [1, nq, hd]
    int nq, int nkv, int hd, int seq,
    int window, int d_rel, int extent, float inv_sqrt_d
) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (qi >= seq || h >= nq) return;
    const int kv_len = scalars[0];
    const int cache_offset = scalars[1];
    const int kvh = h / (nq / nkv);
    extern __shared__ float smem[];
    float* scores = smem;
    for (int t = tid; t < kv_len; t += blockDim.x) {
        const float* kr = k + ((long long)t * nkv + kvh) * hd;
        float dot = 0.0f;
        for (int dd = 0; dd < hd; ++dd) dot += q[((long long)qi * nq + h) * hd + dd] * kr[dd];
        float z = dot * inv_sqrt_d;
        const int dist = (cache_offset + qi) - t;
        if (rel_q != nullptr && rel_proj_t != nullptr && dist >= 0 && dist < extent) {
            const float* rq = rel_q + ((long long)qi * nq + h) * d_rel;
            const float* rp = rel_proj_t + (long long)dist * d_rel;
            float rb = 0.0f;
            for (int dd = 0; dd < d_rel; ++dd) rb += rq[dd] * rp[dd];
            z += rb;
        }
        if (dist < 0 || (window > 0 && dist >= window)) z = -1e30f;
        scores[t] = z;
    }
    __syncthreads();
    __shared__ float mx;
    __shared__ float sm;
    if (tid == 0) {
        float m = -1e30f;
        for (int t = 0; t < kv_len; ++t) m = (scores[t] > m) ? scores[t] : m;
        float sk = (sinks != nullptr) ? sinks[(long long)qi * nq + h] : -1e30f;
        mx = (sk > m) ? sk : m;
        float sum = (sinks != nullptr) ? expf(sk - mx) : 0.0f;
        for (int t = 0; t < kv_len; ++t) {
            if (scores[t] > -1e29f) sum += expf(scores[t] - mx);
        }
        sm = sum;
    }
    __syncthreads();
    const float inv = 1.0f / sm;
    float acc = 0.0f;
    for (int t = 0; t < kv_len; ++t) {
        float w = (scores[t] <= -1e29f) ? 0.0f : expf(scores[t] - mx) * inv;
        acc += w * v[((long long)t * nkv + kvh) * hd + tid];
    }
    out[((long long)qi * nq + h) * hd + tid] = acc;
}

extern "C" __global__ void grim_kv_append_f32_devidx(
    const float* __restrict__ k_src,   // [seq, stride]
    const float* __restrict__ v_src,   // [seq, stride]
    float* __restrict__ k_dst,         // [cap, stride]
    float* __restrict__ v_dst,         // [cap, stride]
    const int* __restrict__ scalars,   // [1] = destination row (= cache_offset)
    int stride, int seq
) {
    // Decode-graph KV append: the destination row must come from DEVICE memory
    // because a captured kernel's arguments are frozen at capture time, so a
    // host-side row constant would rewrite the same arena row on every replay.
    const int row = scalars[1];
    for (int i = blockIdx.x; i < seq; i += gridDim.x) {
        const long long src_off = (long long)i * stride;
        const long long dst_off = (long long)(row + i) * stride;
        for (int j = threadIdx.x; j < stride; j += blockDim.x) {
            k_dst[dst_off + j] = k_src[src_off + j];
            v_dst[dst_off + j] = v_src[src_off + j];
        }
    }
}
// K8V4 decode attention with a barrier-light reduction.
// Same per-thread partials and same V update as grim_qkv_attention_k8v4_decode,
// but the per-token Q.K reduction is a warp shuffle tree plus ONE shared stage
// (2 __syncthreads per token) instead of a 256-thread shared-memory tree
// (10 per token). At 500 KV x 16 layers x 2 rows the old form issued ~160k
// barriers per step, which was the whole attention wall.
extern "C" __global__ void grim_qkv_attention_k8v4_decode_v2(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    const int qi = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (qi >= seq_len || h >= num_heads || tid >= head_dim) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kvh = h / q_per_kv;
    const int n_q8 = head_dim >> 5;
    const int k_hb = n_q8 * 36;
    const int v_hb = n_q8 * 20;
    const long long k_rb = (long long)num_kv_heads * k_hb;
    const long long v_rb = (long long)num_kv_heads * v_hb;
    const int blk = tid >> 5;
    const int lane = tid & 31;
    const int nw = head_dim >> 5;
    const int hi = (cache_offset + qi + 1 < kv_seq_len) ? (cache_offset + qi + 1) : kv_seq_len;

    const float qv = q[((long long)qi * num_heads + h) * head_dim + tid];
    __shared__ float s_warp[8];
    float rmax = -1e30f;
    float rsum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < hi; ++t) {
        const unsigned char* kbp = k_arena + (long long)t * k_rb + (long long)kvh * k_hb + blk * 36;
        const float kd = __half2float(*reinterpret_cast<const __half*>(kbp));
        const float kv = kd * (float)reinterpret_cast<const signed char*>(kbp + 4)[lane];
        float part = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor(part, off);
        if (lane == 0) s_warp[tid >> 5] = part;
        __syncthreads();
        float dot = 0.0f;
        for (int w = 0; w < nw; ++w) dot += s_warp[w];
        const float sc = dot * inv_sqrt_d;
        const float m_new = fmaxf(rmax, sc);
        const float alpha = (rmax > -1e20f) ? expf(rmax - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        rmax = m_new;
        rsum = rsum * alpha + p;

        const unsigned char* vbp = v_arena + (long long)t * v_rb + (long long)kvh * v_hb + blk * 20;
        const float vd = __half2float(*reinterpret_cast<const __half*>(vbp));
        const float vm = __half2float(*reinterpret_cast<const __half*>(vbp + 2));
        const unsigned char vp = vbp[4 + (lane & 15)];
        const int nib = (lane < 16) ? (vp & 0x0F) : ((vp >> 4) & 0x0F);
        const float vv = vd * (float)nib + vm;
        acc = acc * alpha + p * vv;
        __syncthreads();
    }
    const float inv_s = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
    out[((long long)qi * num_heads + h) * head_dim + tid] = acc * inv_s;
}

// K6V4 (2026-12-16): eager decode. Same structure as the K8V4 kernel above;
// the K block is 28 B [d: f16][pad: f16][24 B of 32 x 6-bit codes, LSB-first]
// and each lane owns one code (sign-extended from 6 to 32 bits). V stays Q4_1,
// identical to K8V4.
extern "C" __global__ void grim_qkv_attention_k6v4_decode_v2(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, int kv_seq_len,
    int cache_offset, float inv_sqrt_d
) {
    const int qi = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (qi >= seq_len || h >= num_heads || tid >= head_dim) return;
    const int q_per_kv = num_heads / num_kv_heads;
    const int kvh = h / q_per_kv;
    const int n_q8 = head_dim >> 5;
    const int k_hb = n_q8 * 28;
    const int v_hb = n_q8 * 20;
    const long long k_rb = (long long)num_kv_heads * k_hb;
    const long long v_rb = (long long)num_kv_heads * v_hb;
    const int blk = tid >> 5;
    const int lane = tid & 31;
    const int nw = head_dim >> 5;
    const int hi = (cache_offset + qi + 1 < kv_seq_len) ? (cache_offset + qi + 1) : kv_seq_len;

    const float qv = q[((long long)qi * num_heads + h) * head_dim + tid];
    __shared__ float s_warp[8];
    float rmax = -1e30f;
    float rsum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < hi; ++t) {
        const unsigned char* kbp = k_arena + (long long)t * k_rb
            + (long long)kvh * k_hb + blk * 28;
        const float kd = __half2float(*reinterpret_cast<const __half*>(kbp));
        // Lane's 6-bit code, LSB-first over the 24-byte stream at kbp+4.
        const int bit = 6 * lane;
        const int bi = bit >> 3;
        const int sh = bit & 7;
        unsigned int raw = ((unsigned int)kbp[4 + bi]) >> sh;
        if (sh > 2) raw |= ((unsigned int)kbp[5 + bi]) << (8 - sh);
        const int c6 = (int)(raw & 0x3Fu);
        const int cw = (c6 >= 32) ? (c6 - 64) : c6;
        const float kv = kd * (float)cw;
        float part = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor(part, off);
        if (lane == 0) s_warp[tid >> 5] = part;
        __syncthreads();
        float dot = 0.0f;
        for (int w = 0; w < nw; ++w) dot += s_warp[w];
        const float sc = dot * inv_sqrt_d;
        const float m_new = fmaxf(rmax, sc);
        const float alpha = (rmax > -1e20f) ? expf(rmax - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        rmax = m_new;
        rsum = rsum * alpha + p;

        const unsigned char* vbp = v_arena + (long long)t * v_rb
            + (long long)kvh * v_hb + blk * 20;
        const float vd = __half2float(*reinterpret_cast<const __half*>(vbp));
        const float vm = __half2float(*reinterpret_cast<const __half*>(vbp + 2));
        const unsigned char vp = vbp[4 + (lane & 15)];
        const int nib = (lane < 16) ? (vp & 0x0F) : ((vp >> 4) & 0x0F);
        const float vv = vd * (float)nib + vm;
        acc = acc * alpha + p * vv;
        __syncthreads();
    }
    const float inv_s = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
    out[((long long)qi * num_heads + h) * head_dim + tid] = acc * inv_s;
}

extern "C" __global__ void grim_qwen4_mtp_broadcast_add_f32(
    const float* __restrict__ e,   // [rows, h]
    const float* __restrict__ hn,  // [rows, hc * h]
    float* __restrict__ out,       // [rows, hc * h]
    int rows, int hc, int h
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * hc * h;
    if (idx >= total) return;
    const long long row_stride = (long long)hc * h;
    const long long t = idx / row_stride;
    const long long i = idx % h;
    out[idx] = e[t * h + i] + hn[idx];
}

extern "C" __global__ void grim_slice_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    long long start_elem,
    long long count
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = src[start_elem + idx];
}

extern "C" __global__ void grim_logits_argmax_top1_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    unsigned int* __restrict__ part_idx,
    int vocab
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float t_max = -3.402823466e+38f;
    float t_sum = 0.0f;
    unsigned int t_idx = 0;
    for (int i = bid * blockDim.x + tid; i < vocab; i += stride) {
        float x = logits[i];
        if (x > t_max) {
            t_sum = (t_sum > 0.0f) ? (t_sum * expf(t_max - x) + 1.0f) : 1.0f;
            t_max = x;
            t_idx = (unsigned int)i;
        } else {
            t_sum += expf(x - t_max);
        }
    }
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ unsigned int s_idx[256];
    s_max[tid] = t_max;
    s_sum[tid] = t_sum;
    s_idx[tid] = t_idx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid];
            float m2 = s_max[tid + off];
            float sum1 = s_sum[tid];
            float sum2 = s_sum[tid + off];
            unsigned int i1 = s_idx[tid];
            unsigned int i2 = s_idx[tid + off];
            if (m2 > m1 || (m2 == m1 && i2 < i1)) {
                s_sum[tid] = sum2 + (sum1 > 0.0f ? sum1 * expf(m1 - m2) : 0.0f);
                s_max[tid] = m2;
                s_idx[tid] = i2;
            } else {
                s_sum[tid] = sum1 + (sum2 > 0.0f ? sum2 * expf(m2 - m1) : 0.0f);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_max[bid] = s_max[0];
        part_sum[bid] = s_sum[0];
        part_idx[bid] = s_idx[0];
    }
}

extern "C" __global__ void grim_logits_argmax_top1_stage2_f32(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const unsigned int* __restrict__ part_idx,
    unsigned int* __restrict__ out_pair, // [0]=argmax_id (u32), [1]=top1_prob bits (f32)
    int n_parts
) {
    const int tid = threadIdx.x;
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ unsigned int s_idx[256];
    if (tid < n_parts) {
        s_max[tid] = part_max[tid];
        s_sum[tid] = part_sum[tid];
        s_idx[tid] = part_idx[tid];
    } else {
        s_max[tid] = -3.402823466e+38f;
        s_sum[tid] = 0.0f;
        s_idx[tid] = 0;
    }
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid];
            float m2 = s_max[tid + off];
            float sum1 = s_sum[tid];
            float sum2 = s_sum[tid + off];
            unsigned int i1 = s_idx[tid];
            unsigned int i2 = s_idx[tid + off];
            if (m2 > m1 || (m2 == m1 && i2 < i1)) {
                s_sum[tid] = sum2 + (sum1 > 0.0f ? sum1 * expf(m1 - m2) : 0.0f);
                s_max[tid] = m2;
                s_idx[tid] = i2;
            } else {
                s_sum[tid] = sum1 + (sum2 > 0.0f ? sum2 * expf(m2 - m1) : 0.0f);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_pair[0] = s_idx[0];
        float prob = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
        out_pair[1] = __float_as_uint(prob);
    }
}

"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct BlockTableEntry {
    pub block_id: u32,
    pub page_size: u32,
}

use grim_tensor::backend::BackendStorage;

fn arg<T>(v: &mut T) -> *mut std::ffi::c_void {
    v as *mut T as *mut std::ffi::c_void
}

pub fn launch_paged_attention(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,            // [batch, num_heads, head_dim]
    block_tables: &dyn BackendStorage, // [batch, max_blocks] of BlockTableEntry
    k_pages: &dyn BackendStorage,      // [num_pages, page_size, num_kv_heads, head_dim]
    v_pages: &dyn BackendStorage,      // [num_pages, page_size, num_kv_heads, head_dim]
    out: &mut dyn BackendStorage,      // [batch, num_heads, head_dim]
    batch: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_blocks: u32,
    page_size: u32,
    kv_seq_len: u32,
    cache_offset: u32,
    window_lo: i32, // sliding-window lower bound; 0 = full causal
    // WI-X5: autotuner block-dim override. `None` keeps the wavefront-aware default of 4 waves per block.
    block_dim_override: Option<u32>,
) -> Result<(), crate::Error> {
    // The kernel bakes in a hard cap at head_dim > 256 (writes NaN + returns).
    // Reject unsupported head_dim at the wrapper so callers get a clear error rather than silent.
    if head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "qkv_attention: head_dim {} exceeds kernel cap of 256",
            head_dim
        )));
    }
    let q_s = q
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("q must be RocmStorage".into()))?;
    let block_tables_s = block_tables
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("block_tables must be RocmStorage".into()))?;
    let k_pages_s = k_pages
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("k_pages must be RocmStorage".into()))?;
    let v_pages_s = v_pages
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("v_pages must be RocmStorage".into()))?;
    let out_s = out
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("out must be RocmStorage".into()))?;

    let q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no device ptr".into()))?;
    let block_tables_ptr = block_tables_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("block_tables has no device ptr".into()))?;
    let k_pages_ptr = k_pages_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_pages has no device ptr".into()))?;
    let v_pages_ptr = v_pages_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_pages has no device ptr".into()))?;
    let out_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no device ptr".into()))?;

    let wf = dev.wavefront_size() as u32;
    let grid_dim = crate::HipDim3::new(batch, num_heads, 1);
    // WI-X5: honor the autotuner override when it respects the kernel's wavefront-multiple /
    // 8-wave LDS invariants; otherwise keep the default 4-waves-per-block launch (W32→128 threads, W64→256 threads).
    let block_x = match block_dim_override {
        Some(d) if d % wf == 0 && d / wf <= 8 => d,
        _ => wf * 4,
    };
    let block_dim = crate::HipDim3::new(block_x, 1, 1);
    // The kernel derives num_waves = blockDim.x / wavefront at runtime and its
    // LDS accumulators are sized for up to 8 waves; assert the invariant.
    debug_assert!(
        block_dim.x % wf == 0 && block_dim.x / wf <= 8,
        "qkv_attention_paged: block_dim.x ({}) violates wavefront/LDS invariant (wf={}, max 8 waves)",
        block_dim.x,
        wf
    );

    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let mut qptr = q_ptr;
    let mut btptr = block_tables_ptr;
    let mut kptr = k_pages_ptr;
    let mut vptr = v_pages_ptr;
    let mut optr = out_ptr;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut mb = max_blocks as i32;
    let mut ps = page_size as i32;
    let mut ksl = kv_seq_len as i32;
    let mut co = cache_offset as i32;
    let mut isd = inv_sqrt_d;
    // Sliding-window lower bound (0 for full causal; >=0 for SWA).
    // Mirrors the non-paged wrapper's host-side `window_lo_i` computation.
    let mut wlo = window_lo;

    dev.launch_compute_kernel(
        "grim_qkv_attention_paged",
        grid_dim,
        block_dim,
        &mut [
            arg(&mut qptr),
            arg(&mut btptr),
            arg(&mut kptr),
            arg(&mut vptr),
            arg(&mut optr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut mb),
            arg(&mut ps),
            arg(&mut ksl),
            arg(&mut co),
            arg(&mut isd),
            arg(&mut wlo),
        ],
    )?;

    Ok(())
}

pub fn launch_tree_attention(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,            // [batch, 1+gamma, num_heads, head_dim]
    k: &dyn BackendStorage,            // [batch, kv_seq_len, num_kv_heads, head_dim]
    v: &dyn BackendStorage,            // [batch, kv_seq_len, num_kv_heads, head_dim]
    tree_parents: &dyn BackendStorage, // [1+gamma] uint32 parent indices
    out: &mut dyn BackendStorage,      // [batch, 1+gamma, num_heads, head_dim]
    batch: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    gamma: u32,
    kv_seq_len: u32,
    cache_offset: u32,
) -> Result<(), crate::Error> {
    let q_s = q
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("q must be RocmStorage".into()))?;
    let k_s = k
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("k must be RocmStorage".into()))?;
    let v_s = v
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("v must be RocmStorage".into()))?;
    let parents_s = tree_parents
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("tree_parents must be RocmStorage".into()))?;
    let out_s = out
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("out must be RocmStorage".into()))?;

    let q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no device ptr".into()))?;
    let k_ptr = k_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k has no device ptr".into()))?;
    let v_ptr = v_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v has no device ptr".into()))?;
    let parents_ptr = parents_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("tree_parents has no device ptr".into()))?;
    let out_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no device ptr".into()))?;

    let wf = dev.wavefront_size() as u32;
    // Wavefront-aware: W32→128 threads, W64→256 threads
    let grid_dim = crate::HipDim3::new(1 + gamma, num_heads, batch);
    let block_dim = crate::HipDim3::new(wf * 4, 1, 1);

    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let mut qptr = q_ptr;
    let mut kptr = k_ptr;
    let mut vptr = v_ptr;
    let mut pptr = parents_ptr;
    let mut optr = out_ptr;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut gm = gamma as i32;
    let mut ksl = kv_seq_len as i32;
    let mut co = cache_offset as i32;
    let mut isd = inv_sqrt_d;

    dev.launch_compute_kernel(
        "grim_tree_attention",
        grid_dim,
        block_dim,
        &mut [
            arg(&mut qptr),
            arg(&mut kptr),
            arg(&mut vptr),
            arg(&mut pptr),
            arg(&mut optr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut gm),
            arg(&mut ksl),
            arg(&mut co),
            arg(&mut isd),
        ],
    )?;

    Ok(())
}

/// Host launcher for the WMMA tensor-core fused QKV attention kernel.
pub fn launch_qkv_attention_wmma(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k: &dyn BackendStorage,
    v: &dyn BackendStorage,
    out: &mut dyn BackendStorage,
    out_max: Option<&mut dyn BackendStorage>,
    out_sum: Option<&mut dyn BackendStorage>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    kv_seq_len: u32,
    cache_offset: u32,
    window_lo: i32,
) -> Result<(), crate::Error> {
    let q_s = q
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("q must be RocmStorage".into()))?;
    let k_s = k
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("k must be RocmStorage".into()))?;
    let v_s = v
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("v must be RocmStorage".into()))?;
    let out_s = out
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("out must be RocmStorage".into()))?;

    let q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no device ptr".into()))?;
    let k_ptr = k_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k has no device ptr".into()))?;
    let v_ptr = v_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v has no device ptr".into()))?;
    let out_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no device ptr".into()))?;

    let max_ptr = match out_max {
        Some(m) => m
            .as_any()
            .downcast_ref::<crate::memory::storage::RocmStorage>()
            .and_then(|s| s.device_ptr)
            .unwrap_or(0),
        None => 0,
    };
    let sum_ptr = match out_sum {
        Some(s) => s
            .as_any()
            .downcast_ref::<crate::memory::storage::RocmStorage>()
            .and_then(|st| st.device_ptr)
            .unwrap_or(0),
        None => 0,
    };

    let wf = dev.wavefront_size() as u32;
    // One block per 16-query tile of one head; a single wave owns the tile.
    let q_tiles = seq_len.div_ceil(16);
    let grid_dim = crate::HipDim3::new(q_tiles, num_heads, 1);
    let block_dim = crate::HipDim3::new(wf, 1, 1);
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let mut qptr = q_ptr;
    let mut kptr = k_ptr;
    let mut vptr = v_ptr;
    let mut optr = out_ptr;
    let mut mptr = max_ptr;
    let mut sptr = sum_ptr;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut ksl = kv_seq_len as i32;
    let mut co = cache_offset as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut o_proj: u64 = 0;
    let mut o_dim: i32 = 0;
    let mut fuse_o: i32 = 0;

    dev.launch_compute_kernel(
        "grim_qkv_attention_wmma",
        grid_dim,
        block_dim,
        &mut [
            arg(&mut qptr),
            arg(&mut kptr),
            arg(&mut vptr),
            arg(&mut optr),
            arg(&mut mptr),
            arg(&mut sptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut ksl),
            arg(&mut co),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut o_proj),
            arg(&mut o_dim),
            arg(&mut fuse_o),
        ],
    )?;

    Ok(())
}

/// Quantization formats for KV-cache attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum KvCacheQuantFormat {
    Int8 = 0,
    Int4 = 1, // W4A16 packed 4-bit nibbles
    Fp8E4M3 = 2,
    Fp8E5M2 = 3,
    Fp4E2M1 = 4,
    MxFp4 = 5,
    MxFp8 = 6,
    /// NVFP4: E2M1 codes with an **E4M3** block scale stored inline per 16
    /// values (9 bytes per 16). Same layout as [`Self::NutFp4`], different
    /// scale decode — never share a page buffer between the two.
    NvFp4 = 7,
    /// Nutcracker: E2M1 codes with a per-16 block scale stored inline in the
    /// packed buffer (9 bytes per 16 values), whose low 2 bits are stolen as a
    /// special-value selector. 4-bit element, so this tags as FP4.
    ///
    /// Unlike every other variant here, this one reads its scale out of the
    /// buffer and ignores the caller's per-tensor `k_scale`/`v_scale`.
    NutFp4 = 8,
    /// WhiteCrow: RDNA 3/4 native unsigned 4-bit group-128 OSTQuant layout
    /// (discriminant matches `grim_tensor::PagedKvQuantFormat::WhiteCrow`).
    ///
    /// 67 bytes per 128 values: 64 B u4 codes + 2 B bf16 scale + 1 B u8 zero,
    /// decoded on device by the `quant_format == 9` arm of
    /// `dequant_kv_element` as `scale * (nibble - zero)`. Like `NutFp4`, the
    /// scale travels inline in the buffer, so the caller's per-tensor
    /// `k_scale`/`v_scale` is ignored.
    WhiteCrow = 9,
}

impl KvCacheQuantFormat {
    /// Packed bytes needed to store `num_values` elements in this format.
    ///
    /// The per-tensor `k_scale`/`v_scale` is supplied separately by the caller
    /// and is not counted here.
    ///
    /// Use this for page allocation; the decode arms in
    /// `dequant_kv_element` index with exactly these strides.
    pub fn packed_bytes(self, num_values: usize) -> usize {
        let bits = self.element_bits() as usize;
        // Number of inline scale bytes. `Fp4E2M1` and the unpacked formats
        // carry no inline scale — the caller's per-tensor `k_scale`/`v_scale`
        // covers them.
        let groups = match self {
            // Per-16 sub-blocks with one inline scale byte.
            Self::NvFp4 | Self::NutFp4 => (num_values + 15) / 16,
            // Per-32 microscale groups with one inline E8M0 scale byte.
            Self::MxFp4 | Self::MxFp8 => (num_values + 31) / 32,
            Self::Int8 | Self::Int4 | Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Fp4E2M1 => 0,
            // WhiteCrow: per 128 values - 64 B codes + 2 B scale + 1 B zero = 67 bytes.
            Self::WhiteCrow => (num_values + 127) / 128 * 3,
        };
        let payload = match self {
            Self::WhiteCrow => ((num_values + 127) / 128) * 64,
            _ => (num_values * bits).div_ceil(8),
        };
        payload + groups
    }

    /// Bits per stored element (before any per-tensor scaling).
    pub fn element_bits(self) -> u32 {
        match self {
            Self::Int8 | Self::Fp8E4M3 | Self::Fp8E5M2 | Self::MxFp8 => 8,
            Self::Int4 | Self::Fp4E2M1 | Self::MxFp4 | Self::NvFp4 | Self::NutFp4 => 4,
            // WhiteCrow codes are unsigned 4-bit group-128.
            Self::WhiteCrow => 4,
        }
    }
}

impl From<grim_tensor::PagedKvQuantFormat> for KvCacheQuantFormat {
    /// The neutral `grim_tensor` enum and this backend's enum share the same
    /// discriminants (they are the values the kernel switches on), so the
    /// conversion is a discriminant cast rather than a translation table.
    fn from(f: grim_tensor::PagedKvQuantFormat) -> Self {
        match f {
            grim_tensor::PagedKvQuantFormat::Int8 => KvCacheQuantFormat::Int8,
            grim_tensor::PagedKvQuantFormat::Int4 => KvCacheQuantFormat::Int4,
            grim_tensor::PagedKvQuantFormat::Fp8E4M3 => KvCacheQuantFormat::Fp8E4M3,
            grim_tensor::PagedKvQuantFormat::Fp8E5M2 => KvCacheQuantFormat::Fp8E5M2,
            grim_tensor::PagedKvQuantFormat::Fp4E2M1 => KvCacheQuantFormat::Fp4E2M1,
            grim_tensor::PagedKvQuantFormat::MxFp4 => KvCacheQuantFormat::MxFp4,
            grim_tensor::PagedKvQuantFormat::MxFp8 => KvCacheQuantFormat::MxFp8,
            grim_tensor::PagedKvQuantFormat::NvFp4 => KvCacheQuantFormat::NvFp4,
            grim_tensor::PagedKvQuantFormat::NutFp4 => KvCacheQuantFormat::NutFp4,
            grim_tensor::PagedKvQuantFormat::WhiteCrow => KvCacheQuantFormat::WhiteCrow,
        }
    }
}

/// Host launcher for quantized and microscaled paged KV-cache attention.
pub fn launch_paged_attention_quant(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    block_tables: &dyn BackendStorage,
    k_pages: &dyn BackendStorage,
    v_pages: &dyn BackendStorage,
    out: &mut dyn BackendStorage,
    batch: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_blocks: u32,
    page_size: u32,
    kv_seq_len: u32,
    cache_offset: u32,
    window_lo: i32,
    quant_format: KvCacheQuantFormat,
    k_scale: f32,
    k_bias: f32,
    v_scale: f32,
    v_bias: f32,
) -> Result<(), crate::Error> {
    let q_s = q
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("q must be RocmStorage".into()))?;
    let block_tables_s = block_tables
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("block_tables must be RocmStorage".into()))?;
    let k_pages_s = k_pages
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("k_pages must be RocmStorage".into()))?;
    let v_pages_s = v_pages
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("v_pages must be RocmStorage".into()))?;
    let out_s = out
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("out must be RocmStorage".into()))?;

    let q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no device ptr".into()))?;
    let block_tables_ptr = block_tables_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("block_tables has no device ptr".into()))?;
    let k_pages_ptr = k_pages_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_pages has no device ptr".into()))?;
    let v_pages_ptr = v_pages_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_pages has no device ptr".into()))?;
    let out_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no device ptr".into()))?;

    let wf = dev.wavefront_size() as u32;
    let grid_dim = crate::HipDim3::new(batch, num_heads, 1);
    let block_dim = crate::HipDim3::new(wf * 4, 1, 1);
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let mut qptr = q_ptr;
    let mut btptr = block_tables_ptr;
    let mut kptr = k_pages_ptr;
    let mut vptr = v_pages_ptr;
    let mut optr = out_ptr;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut mb = max_blocks as i32;
    let mut ps = page_size as i32;
    let mut ksl = kv_seq_len as i32;
    let mut co = cache_offset as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut qf = quant_format as i32;
    let mut ks = k_scale;
    let mut kb = k_bias;
    let mut vs = v_scale;
    let mut vb = v_bias;

    dev.launch_compute_kernel(
        "grim_qkv_attention_paged_quant",
        grid_dim,
        block_dim,
        &mut [
            arg(&mut qptr),
            arg(&mut btptr),
            arg(&mut kptr),
            arg(&mut vptr),
            arg(&mut optr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut mb),
            arg(&mut ps),
            arg(&mut ksl),
            arg(&mut co),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut qf),
            arg(&mut ks),
            arg(&mut kb),
            arg(&mut vs),
            arg(&mut vb),
        ],
    )?;

    Ok(())
}

/// Token-parallel (flash-decoding) split of [`launch_paged_attention_quant`]:
/// two launches — `grim_qkv_attention_paged_quant_split` writes per-chunk
/// online-softmax partials into caller-provided device scratch, then
/// `grim_qkv_attention_paged_merge` LSE-combines and normalizes into `out`.
///
/// `chunk_len` is tokens per chunk; `n_chunks` is computed here from the same
/// host-visible causal window the kernel clamps to, so empty chunks never
/// occur (the merge still skips l==0 defensively). Partials must be sized:
/// `pm`/`pl` = n_chunks*batch*num_heads f32, `po` = n_chunks*batch*num_heads*head_dim f32.
#[allow(clippy::too_many_arguments)]
pub fn launch_paged_attention_quant_split(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    block_tables: &dyn BackendStorage,
    k_pages: &dyn BackendStorage,
    v_pages: &dyn BackendStorage,
    partial_m: &dyn BackendStorage,
    partial_l: &dyn BackendStorage,
    partial_o: &dyn BackendStorage,
    out: &mut dyn BackendStorage,
    batch: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_blocks: u32,
    page_size: u32,
    kv_seq_len: u32,
    cache_offset: u32,
    window_lo: i32,
    quant_format: KvCacheQuantFormat,
    k_scale: f32,
    k_bias: f32,
    v_scale: f32,
    v_bias: f32,
    chunk_len: u32,
) -> Result<(), crate::Error> {
    if chunk_len == 0 {
        return Err(crate::Error::Backend(
            "paged split: chunk_len must be > 0".into(),
        ));
    }
    let range_lo = window_lo.max(0) as u32;
    let range_hi = (cache_offset + 1).min(kv_seq_len);
    let range_len = range_hi.saturating_sub(range_lo);
    if range_len == 0 {
        return Err(crate::Error::Backend(
            "paged split: empty causal window".into(),
        ));
    }
    let n_chunks = range_len.div_ceil(chunk_len).max(1);

    let ptr = |b: &dyn BackendStorage, what: &str| -> Result<u64, crate::Error> {
        b.as_any()
            .downcast_ref::<crate::memory::storage::RocmStorage>()
            .ok_or_else(|| crate::Error::Backend(format!("{what} must be RocmStorage")))?
            .device_ptr
            .ok_or_else(|| crate::Error::Backend(format!("{what} has no device ptr")))
    };
    let mut qptr = ptr(q, "q")?;
    let mut btptr = ptr(block_tables, "block_tables")?;
    let mut kptr = ptr(k_pages, "k_pages")?;
    let mut vptr = ptr(v_pages, "v_pages")?;
    let mut pmptr = ptr(partial_m, "partial_m")?;
    let mut plptr = ptr(partial_l, "partial_l")?;
    let mut poptr = ptr(partial_o, "partial_o")?;
    let mut optr = ptr(out, "out")?;

    let wf = dev.wavefront_size() as u32;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut mb = max_blocks as i32;
    let mut ps = page_size as i32;
    let mut ksl = kv_seq_len as i32;
    let mut co = cache_offset as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut qf = quant_format as i32;
    let mut ks = k_scale;
    let mut kb = k_bias;
    let mut vs = v_scale;
    let mut vb = v_bias;
    let mut cl = chunk_len as i32;
    let mut nc = n_chunks as i32;

    dev.launch_compute_kernel(
        "grim_qkv_attention_paged_quant_split",
        crate::HipDim3::new(batch, num_heads, n_chunks),
        crate::HipDim3::new(wf * 4, 1, 1),
        &mut [
            arg(&mut qptr),
            arg(&mut btptr),
            arg(&mut kptr),
            arg(&mut vptr),
            arg(&mut pmptr),
            arg(&mut plptr),
            arg(&mut poptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut mb),
            arg(&mut ps),
            arg(&mut ksl),
            arg(&mut co),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut qf),
            arg(&mut ks),
            arg(&mut kb),
            arg(&mut vs),
            arg(&mut vb),
            arg(&mut cl),
            arg(&mut nc),
        ],
    )?;

    let mut nh_m = num_heads as i32;
    let mut hd_m = head_dim as i32;
    let mut nc_m = n_chunks as i32;
    let mut bt_m = batch as i32;
    dev.launch_compute_kernel(
        "grim_qkv_attention_paged_merge",
        crate::HipDim3::new(batch, num_heads, 1),
        crate::HipDim3::new(wf * 4, 1, 1),
        &mut [
            arg(&mut pmptr),
            arg(&mut plptr),
            arg(&mut poptr),
            arg(&mut optr),
            arg(&mut nh_m),
            arg(&mut hd_m),
            arg(&mut nc_m),
            arg(&mut bt_m),
        ],
    )?;

    Ok(())
}

/// Item 3 launcher: `grim_kv_append`. Copies `steps*kv_stride` elements from
/// `k_rot` into `k_arena` at the device-computed offset `*past_dev * kv_stride`.
/// P0-2 (PLAN-improve-grim-perf): accept both owning `RocmStorage` and
/// non-owning `RocmStorageView` for the rotated-K/V operands — the fused
/// Q8_0 QKV decode path produces `RocmStorageView` slices of one fused
/// output buffer, and a hard downcast to `RocmStorage` turned that into a
/// fatal error instead of a working append. Views never free, so borrowing
/// their parent-backed device pointer here is sound.
fn kv_rot_device_ptr(
    s: &dyn BackendStorage,
    label: &str,
) -> std::result::Result<*mut std::ffi::c_void, crate::Error> {
    if let Some(r) = s
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
    {
        return r
            .device_ptr
            .map(|p| p as *mut std::ffi::c_void)
            .ok_or_else(|| crate::Error::Backend(format!("kv_append: {label} has no device ptr")));
    }
    if let Some(v) = s
        .as_any()
        .downcast_ref::<crate::memory::view::RocmStorageView>()
    {
        let p = v.device_ptr_u64();
        if p != 0 {
            return Ok(p as *mut std::ffi::c_void);
        }
    }
    Err(crate::Error::Backend(format!(
        "kv_append: {label} must be RocmStorage or RocmStorageView"
    )))
}

/// M3: KV-arena representation from STORAGE, not env. Uniform F32 or
/// uniform F16 arenas are accepted regardless of `GRIM_F16_KV` (the flag is
/// only an allocation hint); anything else — mixed dtypes, packed/quant
/// storages that the dense kernels would reinterpret — fails loud here and
/// routes callers to the host fallback instead of garbage. Returns true for
/// f16 arenas (kernels take the f16 leg) and false for f32.
fn kv_arena_f16(arena: &dyn BackendStorage, what: &str) -> Result<bool, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let s = arena
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{what}: K/V arena must be RocmStorage")))?;
    match s.dtype.arith {
        grim_tensor::dtype::ArithType::F16 => Ok(true),
        grim_tensor::dtype::ArithType::F32 => Ok(false),
        other => Err(crate::Error::Backend(format!(
            "{what}: K/V arena dtype {other:?} needs the paged quant path, not dense kernels"
        ))),
    }
}

pub fn launch_kv_append(
    dev: &crate::RocmDevice,
    k_arena: &dyn BackendStorage,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    kv_stride: usize,
    steps: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut f16_flag = kv_arena_f16(k_arena, "kv_append")? as i32;
    let total = steps * kv_stride;
    let arena_s = k_arena
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append: k_arena must be RocmStorage".into()))?;
    let mut rot_ptr = kv_rot_device_ptr(k_rot, "k_rot")?;
    let past_s = past_dev
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append: past_dev must be RocmStorage".into()))?;
    let mut arena_ptr = arena_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append: k_arena has no device ptr".into()))?;
    let mut past_ptr = past_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append: past_dev has no device ptr".into()))?;
    let mut stride_i = kv_stride as i32;
    let mut steps_i = steps as i32;
    // Phase 3 ring (cap_rows <= 0 disables eviction).
    let mut cap_rows_i = ring.cap_rows;
    let mut sink_rows_i = ring.sink_rows;
    let (grid, block) = crate::device::util::linear_launch(total);
    // Legacy single-sequence path: batch=1 (slot always 0 in the kernel).
    dev.launch_compute_kernel(
        "grim_kv_append",
        grid,
        block,
        &mut [
            arg(&mut arena_ptr),
            arg(&mut rot_ptr),
            arg(&mut past_ptr),
            arg(&mut stride_i),
            arg(&mut steps_i),
            arg(&mut 1i32),
            arg(&mut 0i32),
            arg(&mut f16_flag),
            arg(&mut cap_rows_i),
            arg(&mut sink_rows_i),
        ],
    )
}

/// P3 batched KV append: `k_rot` is `[batch, steps*kv_stride]` flat, arena is
/// per-slot regions of `arena_slot_stride` elements each, `past_dev` has one
/// i32 per slot. batch=1 with stride 0 matches the legacy kernel exactly.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_append_batch(
    dev: &crate::RocmDevice,
    k_arena: &dyn BackendStorage,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    kv_stride: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    // Phase 3 ring (cap_rows <= 0 disables eviction).
    let mut cap_rows_i = ring.cap_rows;
    let mut sink_rows_i = ring.sink_rows;
    let mut f16_flag = kv_arena_f16(k_arena, "kv_append_batch")? as i32;
    let arena_s = k_arena
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_append_batch: k_arena must be RocmStorage".into())
        })?;
    let mut rot_ptr = kv_rot_device_ptr(k_rot, "k_rot_batch")?;
    let past_s = past_dev
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_append_batch: past_dev must be RocmStorage".into())
        })?;
    let mut arena_ptr = arena_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_append_batch: k_arena has no device ptr".into())
    })?;
    let mut past_ptr = past_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_append_batch: past_dev has no device ptr".into())
    })?;
    let mut stride_i = kv_stride as i32;
    let mut steps_i = steps as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = arena_slot_stride as i32;
    let total = batch.max(1) * steps * kv_stride;
    let (grid, block) = crate::device::util::linear_launch(total);
    dev.launch_compute_kernel(
        "grim_kv_append",
        grid,
        block,
        &mut [
            arg(&mut arena_ptr),
            arg(&mut rot_ptr),
            arg(&mut past_ptr),
            arg(&mut stride_i),
            arg(&mut steps_i),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut f16_flag),
            arg(&mut cap_rows_i),
            arg(&mut sink_rows_i),
        ],
    )
}

// Phase 2 launcher: `grim_kv_append_i8`. Quantizes `steps` f32 rows per slot
/// (each (step, kv_head) head-vector independently, symmetric int8 with an
/// f32 per-vector scale) into the u8 codes arena + f32 scales sidecar.
/// Block 256 required (one thread per head_dim element, `head_dim` <= 256).
#[allow(clippy::too_many_arguments)]
/// Phase 2 launcher: `grim_kv_quantize_rows_i8`. Host-offset sibling of
/// `launch_kv_append_i8` for the eager path (offsets computed on host like
/// `copy_slice_range`; no past_dev). Quantizes `n_rows` f32 head-vectors.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_quantize_rows_i8(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    codes: &dyn BackendStorage,
    codes_off: usize,
    scales: &dyn BackendStorage,
    scales_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let src_s = src.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i8: src must be RocmStorage".into())
    })?;
    if src_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i8: src must be F32".into(),
        ));
    }
    let codes_s = codes
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_quantize_rows_i8: codes must be RocmStorage".into())
        })?;
    if codes_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i8: codes must be U8".into(),
        ));
    }
    let scales_s = scales
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_quantize_rows_i8: scales must be RocmStorage".into())
        })?;
    if scales_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i8: scales must be F32".into(),
        ));
    }
    if head_dim == 0 || head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "kv_quantize_rows_i8: head_dim {head_dim} not in 1..=256"
        )));
    }
    let mut sptr = src_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i8: src has no device ptr".into())
    })?;
    let mut cptr = codes_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i8: codes have no device ptr".into())
    })?;
    let mut scptr = scales_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i8: scales have no device ptr".into())
    })?;
    let mut src_off_i = src_off as i32;
    let mut codes_off_i = codes_off as i32;
    let mut scales_off_i = scales_off as i32;
    let mut n_rows_i = n_rows as i32;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let grid = crate::HipDim3::new((n_rows * nkv_heads) as u32, 1, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    dev.launch_compute_kernel(
        "grim_kv_quantize_rows_i8",
        grid,
        block,
        &mut [
            arg(&mut sptr),
            arg(&mut src_off_i),
            arg(&mut cptr),
            arg(&mut codes_off_i),
            arg(&mut scptr),
            arg(&mut scales_off_i),
            arg(&mut n_rows_i),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
        ],
    )
}

/// SPEED-DOT4: Q8_1 KV Row Quantizer Launcher.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_quantize_rows_q41(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    dst: &dyn BackendStorage,
    dst_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let src_s = src.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_q41: src must be RocmStorage".into())
    })?;
    let dst_s = dst.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_q41: dst must be RocmStorage".into())
    })?;
    let mut sptr = src_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_q41: src has no device ptr".into())
    })?;
    let mut dptr = dst_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_q41: dst has no device ptr".into())
    })?;
    let mut soff = src_off as i64;
    let mut doff = dst_off as i64;
    let mut nr = n_rows as i32;
    let mut st = kv_stride as i32;
    let mut nkv = nkv_heads as i32;
    let mut hd = head_dim as i32;
    let total_blocks = (n_rows * nkv_heads * (head_dim / 32)) as u32;
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    dev.launch_compute_kernel(
        "grim_kv_quantize_rows_q41",
        crate::HipDim3::new(total_blocks, 1, 1),
        crate::HipDim3::new(32, 1, 1),
        &mut [
            arg(&mut sptr),
            arg(&mut soff),
            arg(&mut dptr),
            arg(&mut doff),
            arg(&mut nr),
            arg(&mut st),
            arg(&mut nkv),
            arg(&mut hd),
        ],
    )
}

pub fn launch_kv_quantize_rows_q81(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    dst: &dyn BackendStorage,
    dst_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_kv_quantize_rows_named(
        "grim_kv_quantize_rows_q81",
        dev,
        src,
        src_off,
        dst,
        dst_off,
        n_rows,
        kv_stride,
        nkv_heads,
        head_dim,
    )
}

/// K6V4 (2026-12-16): eager 6-bit K row quantizer into 28-byte blocks.
pub fn launch_kv_quantize_rows_k6(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    dst: &dyn BackendStorage,
    dst_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_kv_quantize_rows_named(
        "grim_kv_quantize_rows_k6",
        dev,
        src,
        src_off,
        dst,
        dst_off,
        n_rows,
        kv_stride,
        nkv_heads,
        head_dim,
    )
}

/// Capture-safe Q8_1 K row quantizer: destination row from `scalars[1]`
/// (cache_offset), so the append can be replayed inside a HIP graph.
pub fn launch_kv_quantize_rows_q81_devidx(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    scalars_ptr: u64,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_kv_quantize_rows_devidx(
        "grim_kv_quantize_rows_q81_devidx",
        dev,
        src,
        dst,
        scalars_ptr,
        n_rows,
        kv_stride,
        nkv_heads,
        head_dim,
        crate::HipDim3::new((n_rows * nkv_heads) as u32, 1, 1),
        crate::HipDim3::new(256, 1, 1),
    )
}

/// Capture-safe Q4_1 V row quantizer: destination row from `scalars[1]`.
pub fn launch_kv_quantize_rows_q41_devidx(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    scalars_ptr: u64,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let total_blocks = (n_rows * nkv_heads * (head_dim / 32)) as u32;
    launch_kv_quantize_rows_devidx(
        "grim_kv_quantize_rows_q41_devidx",
        dev,
        src,
        dst,
        scalars_ptr,
        n_rows,
        kv_stride,
        nkv_heads,
        head_dim,
        crate::HipDim3::new(total_blocks, 1, 1),
        crate::HipDim3::new(32, 1, 1),
    )
}

fn launch_kv_quantize_rows_devidx(
    kernel: &str,
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    scalars_ptr: u64,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    grid: crate::HipDim3,
    block: crate::HipDim3,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    if scalars_ptr == 0 {
        return Err(crate::Error::Backend(format!("{kernel}: null scalars")));
    }
    let src_s = src
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: src must be RocmStorage")))?;
    if src_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(format!("{kernel}: src must be F32")));
    }
    let dst_s = dst
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: dst must be RocmStorage")))?;
    if dst_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(format!("{kernel}: dst must be U8")));
    }
    let mut sptr = src_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: src has no device ptr")))?;
    let mut dptr = dst_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: dst has no device ptr")))?;
    let mut scp = scalars_ptr;
    let mut n_rows_i = n_rows as i32;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    dev.launch_compute_kernel(
        kernel,
        grid,
        block,
        &mut [
            arg(&mut sptr),
            arg(&mut dptr),
            arg(&mut scp),
            arg(&mut n_rows_i),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
        ],
    )
}

fn launch_kv_quantize_rows_named(
    kernel: &str,
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    dst: &dyn BackendStorage,
    dst_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let src_s = src
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: src must be RocmStorage")))?;
    if src_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(format!("{kernel}: src must be F32")));
    }
    let dst_s = dst
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: dst must be RocmStorage")))?;
    if dst_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(format!("{kernel}: dst must be U8")));
    }
    let mut sptr = src_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: src has no device ptr")))?;
    let mut dptr = dst_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: dst has no device ptr")))?;
    let mut src_off_i = src_off as i32;
    let mut dst_off_i = dst_off as i32;
    let mut n_rows_i = n_rows as i32;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let grid = crate::HipDim3::new((n_rows * nkv_heads) as u32, 1, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    dev.launch_compute_kernel(
        kernel,
        grid,
        block,
        &mut [
            arg(&mut sptr),
            arg(&mut src_off_i),
            arg(&mut dptr),
            arg(&mut dst_off_i),
            arg(&mut n_rows_i),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
        ],
    )
}

/// Phase 3 launcher: `grim_kv_quantize_rows_i4`.
/// Quantizes `n_rows` f32 head-vectors into packed 4-bit nibbles + f32 per-vector scales.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_quantize_rows_i4(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    codes: &dyn BackendStorage,
    codes_off: usize,
    scales: &dyn BackendStorage,
    scales_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let src_s = src.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i4: src must be RocmStorage".into())
    })?;
    if src_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i4: src must be F32".into(),
        ));
    }
    let codes_s = codes
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_quantize_rows_i4: codes must be RocmStorage".into())
        })?;
    if codes_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i4: codes must be U8 (byte storage for packed u4)".into(),
        ));
    }
    let scales_s = scales
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_quantize_rows_i4: scales must be RocmStorage".into())
        })?;
    if scales_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i4: scales must be F32".into(),
        ));
    }
    if head_dim == 0 || head_dim > 256 || head_dim % 2 != 0 {
        return Err(crate::Error::Backend(format!(
            "kv_quantize_rows_i4: head_dim {head_dim} must be even and in 1..=256"
        )));
    }
    let mut sptr = src_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i4: src has no device ptr".into())
    })?;
    let mut cptr = codes_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i4: codes have no device ptr".into())
    })?;
    let mut scptr = scales_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i4: scales have no device ptr".into())
    })?;
    let mut src_off_i = src_off as i32;
    let mut codes_off_i = codes_off as i32;
    let mut scales_off_i = scales_off as i32;
    let mut n_rows_i = n_rows as i32;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let grid = crate::HipDim3::new((n_rows * nkv_heads) as u32, 1, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    dev.launch_compute_kernel(
        "grim_kv_quantize_rows_i4",
        grid,
        block,
        &mut [
            arg(&mut sptr),
            arg(&mut src_off_i),
            arg(&mut cptr),
            arg(&mut codes_off_i),
            arg(&mut scptr),
            arg(&mut scales_off_i),
            arg(&mut n_rows_i),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
        ],
    )
}

/// WS-3A: 2-bit KEY quantizer launcher. Same per-(row, kv_head) amax scheme
/// as the i4 launcher, packing four codes per byte (`head_dim % 4 == 0`).
pub fn launch_kv_quantize_rows_i2(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    codes: &dyn BackendStorage,
    codes_off: usize,
    scales: &dyn BackendStorage,
    scales_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let src_s = src.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i2: src must be RocmStorage".into())
    })?;
    if src_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i2: src must be F32".into(),
        ));
    }
    let codes_s = codes
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_quantize_rows_i2: codes must be RocmStorage".into())
        })?;
    if codes_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i2: codes must be U8 (byte storage for packed u2)".into(),
        ));
    }
    let scales_s = scales
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_quantize_rows_i2: scales must be RocmStorage".into())
        })?;
    if scales_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_i2: scales must be F32".into(),
        ));
    }
    // 2-bit packing puts FOUR codes per byte, so head_dim must divide by 4.
    if head_dim == 0 || head_dim > 256 || head_dim % 4 != 0 {
        return Err(crate::Error::Backend(format!(
            "kv_quantize_rows_i2: head_dim {head_dim} must be a multiple of 4 and in 1..=256"
        )));
    }
    let mut sptr = src_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i2: src has no device ptr".into())
    })?;
    let mut cptr = codes_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i2: codes have no device ptr".into())
    })?;
    let mut scptr = scales_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_i2: scales have no device ptr".into())
    })?;
    let mut src_off_i = src_off as i32;
    let mut codes_off_i = codes_off as i32;
    let mut scales_off_i = scales_off as i32;
    let mut n_rows_i = n_rows as i32;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let grid = crate::HipDim3::new((n_rows * nkv_heads) as u32, 1, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    dev.launch_compute_kernel(
        "grim_kv_quantize_rows_i2",
        grid,
        block,
        &mut [
            arg(&mut sptr),
            arg(&mut src_off_i),
            arg(&mut cptr),
            arg(&mut codes_off_i),
            arg(&mut scptr),
            arg(&mut scales_off_i),
            arg(&mut n_rows_i),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
        ],
    )
}

/// WhiteCrow launcher: `grim_kv_quantize_rows_whitecrow`.
/// Quantizes `n_rows` f32 token rows into interleaved 67-byte u4 group-128
/// blocks (inline bf16 scale + u8 zero). NO f32 scale sidecar — the scales ride
/// inline. `head_dim` must be a multiple of 128 so groups align to head vectors.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_quantize_rows_whitecrow(
    dev: &crate::RocmDevice,
    src: &dyn BackendStorage,
    src_off: usize,
    dst: &dyn BackendStorage,
    dst_off: usize,
    n_rows: usize,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let src_s = src.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_whitecrow: src must be RocmStorage".into())
    })?;
    if src_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_whitecrow: src must be F32".into(),
        ));
    }
    let dst_s = dst.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_whitecrow: dst must be RocmStorage".into())
    })?;
    if dst_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "kv_quantize_rows_whitecrow: dst must be U8 (byte storage for 67B blocks)".into(),
        ));
    }
    if head_dim == 0 || head_dim % 128 != 0 {
        return Err(crate::Error::Backend(format!(
            "kv_quantize_rows_whitecrow: head_dim {head_dim} must be a positive multiple of 128 \
             so 128-value groups align to head vectors"
        )));
    }
    let mut sptr = src_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_whitecrow: src has no device ptr".into())
    })?;
    let mut dptr = dst_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_quantize_rows_whitecrow: dst has no device ptr".into())
    })?;
    let mut src_off_i = src_off as i32;
    let mut dst_off_i = dst_off as i32;
    let mut n_rows_i = n_rows as i32;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let groups_per_head = head_dim / 128;
    let grid = crate::HipDim3::new((n_rows * nkv_heads * groups_per_head) as u32, 1, 1);
    let block = crate::HipDim3::new(128, 1, 1);
    dev.launch_compute_kernel(
        "grim_kv_quantize_rows_whitecrow",
        grid,
        block,
        &mut [
            arg(&mut sptr),
            arg(&mut src_off_i),
            arg(&mut dptr),
            arg(&mut dst_off_i),
            arg(&mut n_rows_i),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
        ],
    )
}

pub fn launch_kv_append_i8(
    dev: &crate::RocmDevice,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    codes: &dyn BackendStorage,
    scales: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    scale_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    // Phase 3 ring (cap_rows <= 0 disables eviction).
    let mut cap_rows_i = ring.cap_rows;
    let mut sink_rows_i = ring.sink_rows;
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let codes_s = codes
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append_i8: codes must be RocmStorage".into()))?;
    if codes_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "kv_append_i8: codes arena must be U8 (int8 format)".into(),
        ));
    }
    let scales_s = scales
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append_i8: scales must be RocmStorage".into()))?;
    if scales_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_append_i8: scales sidecar must be F32".into(),
        ));
    }
    if head_dim == 0 || head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "kv_append_i8: head_dim {head_dim} not in 1..=256"
        )));
    }
    let mut rot_ptr = kv_rot_device_ptr(k_rot, "k_rot_i8")?;
    let past_s = past_dev
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_append_i8: past_dev must be RocmStorage".into())
        })?;
    let mut codes_ptr = codes_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_i8: codes have no device ptr".into()))?;
    let mut scales_ptr = scales_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_i8: scales have no device ptr".into()))?;
    let mut past_ptr = past_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_i8: past_dev has no device ptr".into()))?;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let mut steps_i = steps as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = arena_slot_stride as i32;
    let mut sc_slot_stride_i = scale_slot_stride as i32;
    let grid = crate::HipDim3::new((batch.max(1) * steps * nkv_heads) as u32, 1, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    dev.launch_compute_kernel(
        "grim_kv_append_i8",
        grid,
        block,
        &mut [
            arg(&mut rot_ptr),
            arg(&mut past_ptr),
            arg(&mut codes_ptr),
            arg(&mut scales_ptr),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
            arg(&mut steps_i),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut sc_slot_stride_i),
            arg(&mut cap_rows_i),
            arg(&mut sink_rows_i),
        ],
    )
}

/// Phase 3 launcher: `grim_kv_append_i4`. The int4 twin of
/// [`launch_kv_append_i8`] — same device-side `past`, same ring mapping, same
/// argument order; the kernel packs TWO codes per byte, so the arena's codes
/// buffer holds `kv_stride / 2` bytes per row.
///
/// Bit-for-bit parity with the eager `launch_kv_quantize_rows_i4` is pinned by
/// `graph_i4_append_matches_eager_quantizer` in tests/qkv_attention.rs.
pub fn launch_kv_append_i4(
    dev: &crate::RocmDevice,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    codes: &dyn BackendStorage,
    scales: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    scale_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    // Phase 3 ring (cap_rows <= 0 disables eviction).
    let mut cap_rows_i = ring.cap_rows;
    let mut sink_rows_i = ring.sink_rows;
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let codes_s = codes
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append_i4: codes must be RocmStorage".into()))?;
    if codes_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "kv_append_i4: codes arena must be U8 (int8 format)".into(),
        ));
    }
    let scales_s = scales
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append_i4: scales must be RocmStorage".into()))?;
    if scales_s.dtype.arith != ArithType::F32 {
        return Err(crate::Error::Backend(
            "kv_append_i4: scales sidecar must be F32".into(),
        ));
    }
    if head_dim == 0 || head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "kv_append_i4: head_dim {head_dim} not in 1..=256"
        )));
    }
    // Two codes per byte are packed by pairing ADJACENT LANES, so an odd
    // head_dim pairs the last lane of one head-vector with the first lane of
    // the next and writes two different heads' codes into one byte.
    if head_dim % 2 != 0 {
        return Err(crate::Error::Backend(format!(
            "kv_append_i4: head_dim {head_dim} must be even (2 codes per byte)"
        )));
    }
    let mut rot_ptr = kv_rot_device_ptr(k_rot, "k_rot_i8")?;
    let past_s = past_dev
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_append_i4: past_dev must be RocmStorage".into())
        })?;
    let mut codes_ptr = codes_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_i4: codes have no device ptr".into()))?;
    let mut scales_ptr = scales_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_i4: scales have no device ptr".into()))?;
    let mut past_ptr = past_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_i4: past_dev has no device ptr".into()))?;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let mut steps_i = steps as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = arena_slot_stride as i32;
    let mut sc_slot_stride_i = scale_slot_stride as i32;
    let grid = crate::HipDim3::new((batch.max(1) * steps * nkv_heads) as u32, 1, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    dev.launch_compute_kernel(
        "grim_kv_append_i4",
        grid,
        block,
        &mut [
            arg(&mut rot_ptr),
            arg(&mut past_ptr),
            arg(&mut codes_ptr),
            arg(&mut scales_ptr),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
            arg(&mut steps_i),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut sc_slot_stride_i),
            arg(&mut cap_rows_i),
            arg(&mut sink_rows_i),
        ],
    )
}

/// Graph launcher: `grim_kv_append_whitecrow`. Device-side append + quantize
/// into the dense WhiteCrow arena — the sibling of [`launch_kv_append_i4`]
/// minus the scale sidecar (the bf16 scale + u8 zero ride inline in each
/// 67-byte block) and with WhiteCrow's group geometry: `arena_slot_stride` is
/// in BYTES (`max_ctx * nkv * (head_dim/128) * 67`), `kv_stride` stays in
/// ELEMENTS (`nkv * head_dim`) for the f32 source rows, and `head_dim` must be
/// a positive multiple of 128 so groups align to head vectors.
/// Fused K-rope + WhiteCrow append launcher: one launch replaces
/// [`Self::rope_dev_base_into`] (K arm) + [`Self::launch_kv_append_whitecrow`]
/// (K arm). `k_pre` is the PRE-rope K buffer (k_buf); the kernel applies the
/// NeoX rotation in-register and quantizes the rotated row straight into the
/// arena. `rope_base`/`interleaved`/`rotary_dim` are the same rope params the
/// K rope call passed. Capture-safe: caller-owned buffers + device pos only.
#[allow(clippy::too_many_arguments)]
pub fn launch_rope_append_whitecrow_k(
    dev: &crate::RocmDevice,
    k_pre: &dyn BackendStorage,
    pos_base_dev: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
    rope_base: f32,
    interleaved: bool,
    rotary_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let _dev_guard = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let dst_s = dst.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("rope_append_whitecrow_k: dst must be RocmStorage".into())
    })?;
    if dst_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "rope_append_whitecrow_k: dst arena must be U8 (byte storage for 67B blocks)".into(),
        ));
    }
    let mut rot_ptr = kv_rot_device_ptr(k_pre, "k_pre_rope_append")?;
    let past_s = pos_base_dev
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("rope_append_whitecrow_k: pos_base must be RocmStorage".into())
        })?;
    let mut dst_ptr = dst_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("rope_append_whitecrow_k: dst has no device ptr".into())
    })?;
    let mut past_ptr = past_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("rope_append_whitecrow_k: pos_base has no device ptr".into())
    })?;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let mut steps_i = steps as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = i32::try_from(arena_slot_stride).map_err(|_| {
        crate::Error::Backend("rope_append_whitecrow_k: arena_slot_stride exceeds i32::MAX".into())
    })?;
    let mut cap_rows_i = ring.cap_rows;
    let mut sink_rows_i = ring.sink_rows;
    let mut base_f = rope_base;
    let mut inter_i = if interleaved { 1 } else { 0 };
    let mut rotary_i = rotary_dim.min(head_dim) as i32;
    let groups_per_head = head_dim / 128;
    let grid = crate::HipDim3::new(
        (batch.max(1) * steps * nkv_heads * groups_per_head) as u32,
        1,
        1,
    );
    let block = crate::HipDim3::new(128, 1, 1);
    dev.launch_compute_kernel(
        "grim_rope_append_whitecrow_k",
        grid,
        block,
        &mut [
            arg(&mut rot_ptr),
            arg(&mut past_ptr),
            arg(&mut dst_ptr),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
            arg(&mut steps_i),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut cap_rows_i),
            arg(&mut sink_rows_i),
            arg(&mut base_f),
            arg(&mut inter_i),
            arg(&mut rotary_i),
        ],
    )
}

/// QSA f32 row-gather launcher (plans/PLAN-qsa-dequant-on-gather.md):
/// copy the selected rows of a window's f32 K/V into a compact scratch.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_gather_f32(
    dev: &crate::RocmDevice,
    k_src: &dyn BackendStorage,
    v_src: &dyn BackendStorage,
    row_ids: &dyn BackendStorage,
    n_ids: usize,
    stride: usize,
    k_dst: &crate::memory::storage::RocmStorage,
    v_dst: &crate::memory::storage::RocmStorage,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let ks = k_src
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_gather_f32: k_src must be RocmStorage".into()))?;
    let vs = v_src
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_gather_f32: v_src must be RocmStorage".into()))?;
    let ids = row_ids
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_gather_f32: row_ids must be RocmStorage".into())
        })?;
    let mut kp = ks
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_f32: k_src has no device ptr".into()))?;
    let mut vp = vs
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_f32: v_src has no device ptr".into()))?;
    let mut idp = ids
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_f32: row_ids has no device ptr".into()))?;
    let mut kd = k_dst
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_f32: k_dst has no device ptr".into()))?;
    let mut vd = v_dst
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_f32: v_dst has no device ptr".into()))?;
    let mut n_i = n_ids as i32;
    let mut stride_i = stride as i32;
    let mut dst_stride_i = stride as i32;
    dev.launch_compute_kernel(
        "grim_kv_gather_f32",
        crate::HipDim3::new(n_ids as u32, 1, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            crate::arg(&mut kp),
            crate::arg(&mut vp),
            crate::arg(&mut idp),
            crate::arg(&mut n_i),
            crate::arg(&mut stride_i),
            crate::arg(&mut kd),
            crate::arg(&mut vd),
            crate::arg(&mut dst_stride_i),
        ],
    )
}

/// K8V4 variant of [`launch_kv_gather_f32`]: gathers the selected rows of the
/// quantized K (`K8`) / V (`V4`) arenas and dequantizes them into the compact
/// f32 buffers the dense attention tail consumes. Row strides follow the
/// append kernels: `nkv * (head_dim/32) * 36` bytes for K, `* 20` for V.
pub fn launch_kv_gather_k8v4(
    dev: &crate::RocmDevice,
    k_src: &dyn BackendStorage,
    v_src: &dyn BackendStorage,
    row_ids: &dyn BackendStorage,
    n_ids: usize,
    nkv_heads: usize,
    head_dim: usize,
    k_dst: &crate::memory::storage::RocmStorage,
    v_dst: &crate::memory::storage::RocmStorage,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let ks = k_src
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_gather_k8v4: k_src must be RocmStorage".into()))?;
    let vs = v_src
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_gather_k8v4: v_src must be RocmStorage".into()))?;
    let ids = row_ids
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_gather_k8v4: row_ids must be RocmStorage".into())
        })?;
    let mut kp = ks
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_k8v4: k_src has no device ptr".into()))?;
    let mut vp = vs
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_k8v4: v_src has no device ptr".into()))?;
    let mut idp = ids
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_k8v4: row_ids has no device ptr".into()))?;
    let mut kd = k_dst
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_k8v4: k_dst has no device ptr".into()))?;
    let mut vd = v_dst
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_k8v4: v_dst has no device ptr".into()))?;
    let nblk = head_dim / 32;
    let mut n_i = n_ids as i32;
    let mut nkv = nkv_heads as i32;
    let mut hd = head_dim as i32;
    let mut k_row = (nkv_heads * nblk * 36) as i32;
    let mut v_row = (nkv_heads * nblk * 20) as i32;
    let mut dst_stride_i = (nkv_heads * head_dim) as i32;
    let total = n_ids * nkv_heads * head_dim;
    dev.launch_compute_kernel(
        "grim_kv_gather_k8v4",
        crate::HipDim3::new((total as u32).div_ceil(256), 1, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            crate::arg(&mut kp),
            crate::arg(&mut vp),
            crate::arg(&mut idp),
            crate::arg(&mut n_i),
            crate::arg(&mut nkv),
            crate::arg(&mut hd),
            crate::arg(&mut k_row),
            crate::arg(&mut v_row),
            crate::arg(&mut kd),
            crate::arg(&mut vd),
            crate::arg(&mut dst_stride_i),
        ],
    )
}

/// Batched per-row QSA gather-and-attend for prefill: one CTA per
/// (query row, KV head) gathers that row's selected cells into LDS and attends
/// them, so no `[rows x top_k x head_dim]` gather buffer is ever materialized.
#[allow(clippy::too_many_arguments)]
pub fn launch_qsa_prefill_gather_attend(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_src: &dyn BackendStorage,
    v_src: &dyn BackendStorage,
    sel: &dyn BackendStorage,
    sel_n: &dyn BackendStorage,
    out: &dyn BackendStorage,
    n_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    max_sel: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    if head_dim != 256 {
        return Err(crate::Error::Backend(format!(
            "qsa_prefill_gather_attend: head_dim must be 256, got {head_dim}"
        )));
    }
    if n_kv_heads == 0 || n_heads % n_kv_heads != 0 || n_heads / n_kv_heads > 8 {
        return Err(crate::Error::Backend(format!(
            "qsa_prefill_gather_attend: needs 1..=8 query heads per KV head, got {n_heads}/{n_kv_heads}"
        )));
    }
    let ptr = |t: &dyn BackendStorage, what: &str| -> Result<*mut std::ffi::c_void, crate::Error> {
        t.as_any()
            .downcast_ref::<RocmStorage>()
            .and_then(|s| s.device_ptr)
            .map(|p| p as *mut std::ffi::c_void)
            .ok_or_else(|| {
                crate::Error::Backend(format!(
                    "qsa_prefill_gather_attend: {what} has no device ptr"
                ))
            })
    };
    let mut qp = ptr(q, "q")?;
    let mut kp = ptr(k_src, "k_src")?;
    let mut vp = ptr(v_src, "v_src")?;
    let mut sp = ptr(sel, "sel")?;
    let mut snp = ptr(sel_n, "sel_n")?;
    let mut op = ptr(out, "out")?;
    let mut nh = n_heads as i32;
    let mut nkv = n_kv_heads as i32;
    let mut ms = max_sel as i32;
    let mut inv = 1.0f32 / (head_dim as f32).sqrt();
    let grid = crate::HipDim3::new(seq_len as u32, n_kv_heads as u32, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    dev.launch_compute_kernel(
        "grim_qsa_prefill_gather_attend",
        grid,
        block,
        &mut [
            crate::arg(&mut qp),
            crate::arg(&mut kp),
            crate::arg(&mut vp),
            crate::arg(&mut sp),
            crate::arg(&mut snp),
            crate::arg(&mut op),
            crate::arg(&mut nh),
            crate::arg(&mut nkv),
            crate::arg(&mut ms),
            crate::arg(&mut inv),
        ],
    )
}

/// Quantized-source variant of [`launch_qsa_prefill_gather_attend`]: K/V come
/// straight from the K8V4 arena (`k_k8`/`v_v4`), no f32 staging.
#[allow(clippy::too_many_arguments)]
pub fn launch_qsa_prefill_gather_attend_k8v4(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_src: &dyn BackendStorage,
    v_src: &dyn BackendStorage,
    sel: &dyn BackendStorage,
    sel_n: &dyn BackendStorage,
    out: &crate::memory::storage::RocmStorage,
    n_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    max_sel: usize,
    head_dim: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    if head_dim != 256 {
        return Err(crate::Error::Backend(format!(
            "qsa_prefill_gather_attend_k8v4: head_dim must be 256, got {head_dim}"
        )));
    }
    if n_kv_heads == 0 || n_heads % n_kv_heads != 0 || n_heads / n_kv_heads > 8 {
        return Err(crate::Error::Backend(format!(
            "qsa_prefill_gather_attend_k8v4: needs 1..=8 query heads per KV head, got {n_heads}/{n_kv_heads}"
        )));
    }
    let ptr = |t: &dyn BackendStorage, what: &str| -> Result<*mut std::ffi::c_void, crate::Error> {
        t.as_any()
            .downcast_ref::<RocmStorage>()
            .and_then(|s| s.device_ptr)
            .map(|p| p as *mut std::ffi::c_void)
            .ok_or_else(|| {
                crate::Error::Backend(format!(
                    "qsa_prefill_gather_attend_k8v4: {what} has no device ptr"
                ))
            })
    };
    let mut qp = ptr(q, "q")?;
    let mut kp = ptr(k_src, "k_src")?;
    let mut vp = ptr(v_src, "v_src")?;
    let mut sp = ptr(sel, "sel")?;
    let mut snp = ptr(sel_n, "sel_n")?;
    let mut op = ptr(out, "out")?;
    let mut nh = n_heads as i32;
    let mut nkv = n_kv_heads as i32;
    let mut ms = max_sel as i32;
    let mut inv = 1.0f32 / (head_dim as f32).sqrt();
    let grid = crate::HipDim3::new(seq_len as u32, n_kv_heads as u32, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    // Packed-int8 Q x K dot (v_dot4_i32_iu8) arm - the Inkling-2 K8V4 dot
    // technique applied to the gather-attend prefill. Same grid/block/args.
    let dot4 = matches!(
        std::env::var("GRIM_QSA_K8V4_DOT4").as_deref(),
        Ok("1" | "true" | "on")
    );
    let kernel = if dot4 {
        "grim_qsa_prefill_gather_attend_k8v4_dot4"
    } else {
        "grim_qsa_prefill_gather_attend_k8v4"
    };
    dev.launch_compute_kernel(
        kernel,
        grid,
        block,
        &mut [
            crate::arg(&mut qp),
            crate::arg(&mut kp),
            crate::arg(&mut vp),
            crate::arg(&mut sp),
            crate::arg(&mut snp),
            crate::arg(&mut op),
            crate::arg(&mut nh),
            crate::arg(&mut nkv),
            crate::arg(&mut ms),
            crate::arg(&mut inv),
        ],
    )
}

/// Batched [`launch_qsa_index_score`]: scores `[n_tps, n_cells]` in one launch,
/// with an optional per-row block limit (causal cut).
#[allow(clippy::too_many_arguments)]
pub fn launch_qsa_index_score_rows(
    dev: &crate::RocmDevice,
    keys: &dyn BackendStorage,
    q_rows: &dyn BackendStorage,
    scores: &crate::memory::storage::RocmStorage,
    limit: Option<&crate::memory::storage::RocmStorage>,
    n_tps: usize,
    n_cells: usize,
    idx_dim: usize,
    n_idx_h: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let ptr = |t: &dyn BackendStorage, what: &str| -> Result<u64, crate::Error> {
        t.as_any()
            .downcast_ref::<RocmStorage>()
            .and_then(|s| s.device_ptr)
            .ok_or_else(|| {
                crate::Error::Backend(format!("qsa_index_score_rows: {what} has no device ptr"))
            })
    };
    let mut kp = ptr(keys, "keys")?;
    let mut qp = ptr(q_rows, "q_rows")?;
    let mut sp = scores.device_ptr.ok_or_else(|| {
        crate::Error::Backend("qsa_index_score_rows: scores has no device ptr".into())
    })?;
    let mut lp = match limit {
        Some(l) => l.device_ptr.ok_or_else(|| {
            crate::Error::Backend("qsa_index_score_rows: limit has no device ptr".into())
        })?,
        None => 0u64,
    };
    let mut nc = n_cells as i32;
    let mut dim = idx_dim as i32;
    let mut nh = n_idx_h as i32;
    dev.launch_compute_kernel(
        "grim_qsa_index_score_rows",
        crate::HipDim3::new(n_cells as u32, n_tps as u32, 1),
        crate::HipDim3::new(32, 1, 1),
        &mut [
            crate::arg(&mut kp),
            crate::arg(&mut qp),
            crate::arg(&mut sp),
            crate::arg(&mut nc),
            crate::arg(&mut dim),
            crate::arg(&mut nh),
            crate::arg(&mut lp),
        ],
    )
}

/// QSA indexer score launcher (plans/PLAN-qsa-dequant-on-gather.md):
/// one block per cell, warp-reduced per-head dots, rectified sum.
pub fn launch_qsa_index_score(
    dev: &crate::RocmDevice,
    keys: &dyn BackendStorage,
    q: &dyn BackendStorage,
    scores: &crate::memory::storage::RocmStorage,
    n_cells: usize,
    idx_dim: usize,
    n_idx_h: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let ks = keys
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("qsa_index_score: keys must be RocmStorage".into()))?;
    let qs = q
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("qsa_index_score: q must be RocmStorage".into()))?;
    let mut kp = ks
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_index_score: keys has no device ptr".into()))?;
    let mut qp = qs
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_index_score: q has no device ptr".into()))?;
    let mut sp = scores
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_index_score: scores has no device ptr".into()))?;
    let mut nc = n_cells as i32;
    let mut dim = idx_dim as i32;
    let mut nh = n_idx_h as i32;
    dev.launch_compute_kernel(
        "grim_qsa_index_score",
        crate::HipDim3::new(n_cells as u32, 1, 1),
        crate::HipDim3::new(32, 1, 1),
        &mut [
            crate::arg(&mut kp),
            crate::arg(&mut qp),
            crate::arg(&mut sp),
            crate::arg(&mut nc),
            crate::arg(&mut dim),
            crate::arg(&mut nh),
        ],
    )
}

/// QSA D2D KV append launcher.
pub fn launch_qsa_kv_append(
    dev: &crate::RocmDevice,
    k_src: &crate::memory::storage::RocmStorage,
    v_src: &crate::memory::storage::RocmStorage,
    k_arena: &crate::memory::storage::RocmStorage,
    v_arena: &crate::memory::storage::RocmStorage,
    pos: usize,
    stride: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut ksp = k_src
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_kv_append: k_src ptr".into()))?;
    let mut vsp = v_src
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_kv_append: v_src ptr".into()))?;
    let mut kap = k_arena
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_kv_append: k_arena ptr".into()))?;
    let mut vap = v_arena
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_kv_append: v_arena ptr".into()))?;
    let mut p = pos as i32;
    let mut st = stride as i32;
    let grid_x = stride.div_ceil(256) as u32;
    dev.launch_compute_kernel(
        "grim_qsa_kv_append",
        crate::HipDim3::new(grid_x, 1, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            crate::arg(&mut ksp),
            crate::arg(&mut vsp),
            crate::arg(&mut kap),
            crate::arg(&mut vap),
            crate::arg(&mut p),
            crate::arg(&mut st),
        ],
    )
}

/// QSA D2D indexer key append + block-completion pool + RMSNorm + NeoX RoPE launcher.
#[allow(clippy::too_many_arguments)]
pub fn launch_qsa_indexer_append_pool(
    dev: &crate::RocmDevice,
    k_new: &crate::memory::storage::RocmStorage,
    k_tail: &crate::memory::storage::RocmStorage,
    k_pooled: &crate::memory::storage::RocmStorage,
    k_norm_w: Option<&crate::memory::storage::RocmStorage>,
    pos: usize,
    r: usize,
    idx_dim: usize,
    rotary_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut knp = k_new
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_indexer_append_pool: k_new ptr".into()))?;
    let mut ktp = k_tail
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_indexer_append_pool: k_tail ptr".into()))?;
    let mut kpp = k_pooled
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_indexer_append_pool: k_pooled ptr".into()))?;
    let mut nwp: u64 = match k_norm_w {
        Some(w) => w
            .device_ptr
            .ok_or_else(|| crate::Error::Backend("qsa_indexer_append_pool: k_norm_w ptr".into()))?,
        None => 0u64,
    };
    let mut p = pos as i32;
    let mut rr = r as i32;
    let mut dim = idx_dim as i32;
    let mut rdim = rotary_dim as i32;
    let mut eps = rms_eps;
    let mut theta = rope_theta;
    dev.launch_compute_kernel(
        "grim_qsa_indexer_append_pool",
        crate::HipDim3::new(1, 1, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            crate::arg(&mut knp),
            crate::arg(&mut ktp),
            crate::arg(&mut kpp),
            crate::arg(&mut nwp),
            crate::arg(&mut p),
            crate::arg(&mut rr),
            crate::arg(&mut dim),
            crate::arg(&mut rdim),
            crate::arg(&mut eps),
            crate::arg(&mut theta),
        ],
    )
}

/// QSA D2D block-level top-k launcher (exact HF `select_compression_indices` semantics).
#[allow(clippy::too_many_arguments)]
pub fn launch_qsa_block_topk(
    dev: &crate::RocmDevice,
    scores: &crate::memory::storage::RocmStorage,
    complete: usize,
    block_budget: usize,
    q_pos: usize,
    n_kv: usize,
    r: usize,
    out_cells: &crate::memory::storage::RocmStorage,
    out_count: &crate::memory::storage::RocmStorage,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut sp = scores
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_block_topk: scores ptr".into()))?;
    let mut cp = out_cells
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_block_topk: out_cells ptr".into()))?;
    let mut np = out_count
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("qsa_block_topk: out_count ptr".into()))?;
    let mut comp = complete as i32;
    let mut bud = block_budget as i32;
    let mut qp = q_pos as i32;
    let mut nkv = n_kv as i32;
    let mut rr = r as i32;
    dev.launch_compute_kernel(
        "grim_qsa_block_topk",
        crate::HipDim3::new(1, 1, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            crate::arg(&mut sp),
            crate::arg(&mut comp),
            crate::arg(&mut bud),
            crate::arg(&mut qp),
            crate::arg(&mut nkv),
            crate::arg(&mut rr),
            crate::arg(&mut cp),
            crate::arg(&mut np),
        ],
    )
}

/// QSA dequant-on-gather launcher (plans/PLAN-qsa-dequant-on-gather.md):
/// gather `row_ids` from a Q8_1 arena into fp16 scratch. The scratch is a
/// compact f16 arena the existing fp16 attention path reads with
/// kv_seq_len = n_ids, replacing the all-rows masked read for sparse layers.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_gather_q81(
    dev: &crate::RocmDevice,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    row_ids: &dyn BackendStorage,
    n_ids: usize,
    num_kv_heads: usize,
    head_dim: usize,
    arena_slot_stride: usize,
    k_dst: &crate::memory::storage::RocmStorage,
    v_dst: &crate::memory::storage::RocmStorage,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let k_a = k_arena
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_gather_q81: k_arena must be RocmStorage".into())
        })?;
    let v_a = v_arena
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_gather_q81: v_arena must be RocmStorage".into())
        })?;
    let ids = row_ids
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_gather_q81: row_ids must be RocmStorage".into())
        })?;
    let mut kp = k_a
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_q81: k_arena has no device ptr".into()))?;
    let mut vp = v_a
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_q81: v_arena has no device ptr".into()))?;
    let mut idp = ids
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_q81: row_ids has no device ptr".into()))?;
    let mut kd = k_dst
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_q81: k_dst has no device ptr".into()))?;
    let mut vd = v_dst
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_gather_q81: v_dst has no device ptr".into()))?;
    let mut n_i = n_ids as i32;
    let mut nkv_i = num_kv_heads as i32;
    let mut hd_i = head_dim as i32;
    let mut slot_stride_i = i64::try_from(arena_slot_stride)
        .map_err(|_| crate::Error::Backend("kv_gather_q81: arena_slot_stride overflow".into()))?;
    let mut dst_stride_i = (num_kv_heads * head_dim) as i32;
    let total = n_ids * num_kv_heads * head_dim;
    let block = crate::HipDim3::new(256, 1, 1);
    let grid = crate::HipDim3::new((total as u32).div_ceil(256), 1, 1);
    dev.launch_compute_kernel(
        "grim_kv_gather_q81",
        grid,
        block,
        &mut [
            crate::arg(&mut kp),
            crate::arg(&mut vp),
            crate::arg(&mut idp),
            crate::arg(&mut n_i),
            crate::arg(&mut nkv_i),
            crate::arg(&mut hd_i),
            crate::arg(&mut slot_stride_i),
            crate::arg(&mut kd),
            crate::arg(&mut vd),
            crate::arg(&mut dst_stride_i),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn launch_kv_append_q41(
    dev: &crate::RocmDevice,
    v_in: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    use crate::memory::storage::RocmStorage;
    let vs = v_in
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append_q41: v_in".into()))?;
    let ps = past_dev
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append_q41: past".into()))?;
    let ds = dst
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("kv_append_q41: dst".into()))?;
    let mut vp = vs
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_q41: v ptr".into()))?;
    let mut pp = ps
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_q41: past ptr".into()))?;
    let mut dp = ds
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("kv_append_q41: dst ptr".into()))?;
    let mut st = kv_stride as i32;
    let mut nkv = nkv_heads as i32;
    let mut hd = head_dim as i32;
    let mut stp = steps as i32;
    let mut b = batch.max(1) as i32;
    let mut ss = arena_slot_stride as i32;
    let mut cr = ring.cap_rows;
    let mut sr = ring.sink_rows;
    let total = (batch.max(1) * steps * nkv_heads * (head_dim / 32)) as u32;
    dev.launch_compute_kernel(
        "grim_kv_append_q41",
        crate::HipDim3::new(total, 1, 1),
        crate::HipDim3::new(32, 1, 1),
        &mut [
            arg(&mut vp),
            arg(&mut pp),
            arg(&mut dp),
            arg(&mut st),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut stp),
            arg(&mut b),
            arg(&mut ss),
            arg(&mut cr),
            arg(&mut sr),
        ],
    )
}

pub fn launch_kv_append_q81(
    dev: &crate::RocmDevice,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_kv_append_named(
        "grim_kv_append_q81",
        dev,
        k_rot,
        past_dev,
        dst,
        kv_stride,
        nkv_heads,
        head_dim,
        steps,
        batch,
        arena_slot_stride,
        ring,
    )
}

/// K6V4 (2026-12-16): 6-bit K append into 28-byte blocks.
pub fn launch_kv_append_k6(
    dev: &crate::RocmDevice,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_kv_append_named(
        "grim_kv_append_k6",
        dev,
        k_rot,
        past_dev,
        dst,
        kv_stride,
        nkv_heads,
        head_dim,
        steps,
        batch,
        arena_slot_stride,
        ring,
    )
}

fn launch_kv_append_named(
    kernel: &str,
    dev: &crate::RocmDevice,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut cap_rows_i = ring.cap_rows;
    let mut sink_rows_i = ring.sink_rows;
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let dst_s = dst
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: dst must be RocmStorage")))?;
    if dst_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(format!(
            "{kernel}: dst arena must be U8 (byte storage for packed KV blocks)"
        )));
    }
    if head_dim == 0 || head_dim % 32 != 0 {
        return Err(crate::Error::Backend(format!(
            "{kernel}: head_dim {head_dim} must be a multiple of 32"
        )));
    }
    let mut rot_ptr = kv_rot_device_ptr(k_rot, "k_rot_packed")?;
    let past_s = past_dev
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: past_dev must be RocmStorage")))?;
    let mut dst_ptr = dst_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: dst has no device ptr")))?;
    let mut past_ptr = past_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend(format!("{kernel}: past_dev has no device ptr")))?;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let mut steps_i = steps as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = i32::try_from(arena_slot_stride).map_err(|_| {
        crate::Error::Backend(format!("{kernel}: arena_slot_stride exceeds i32::MAX"))
    })?;
    let num_blocks = head_dim / 32;
    let grid = crate::HipDim3::new((batch.max(1) * steps * nkv_heads * num_blocks) as u32, 1, 1);
    let block = crate::HipDim3::new(32, 1, 1);
    dev.launch_compute_kernel(
        kernel,
        grid,
        block,
        &mut [
            arg(&mut rot_ptr),
            arg(&mut past_ptr),
            arg(&mut dst_ptr),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
            arg(&mut steps_i),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut cap_rows_i),
            arg(&mut sink_rows_i),
        ],
    )
}

pub fn launch_kv_append_whitecrow(
    dev: &crate::RocmDevice,
    k_rot: &dyn BackendStorage,
    past_dev: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    kv_stride: usize,
    nkv_heads: usize,
    head_dim: usize,
    steps: usize,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut cap_rows_i = ring.cap_rows;
    let mut sink_rows_i = ring.sink_rows;
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    let dst_s = dst.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        crate::Error::Backend("kv_append_whitecrow: dst must be RocmStorage".into())
    })?;
    if dst_s.dtype.arith != ArithType::U8 {
        return Err(crate::Error::Backend(
            "kv_append_whitecrow: dst arena must be U8 (byte storage for 67B blocks)".into(),
        ));
    }
    if head_dim == 0 || head_dim % 128 != 0 {
        return Err(crate::Error::Backend(format!(
            "kv_append_whitecrow: head_dim {head_dim} must be a positive multiple of 128 \
             so 128-value groups align to head vectors"
        )));
    }
    if arena_slot_stride == 0 {
        return Err(crate::Error::Backend(
            "kv_append_whitecrow: arena_slot_stride must be non-zero BYTES".into(),
        ));
    }
    let mut rot_ptr = kv_rot_device_ptr(k_rot, "k_rot_whitecrow")?;
    let past_s = past_dev
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("kv_append_whitecrow: past_dev must be RocmStorage".into())
        })?;
    let mut dst_ptr = dst_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_append_whitecrow: dst has no device ptr".into())
    })?;
    let mut past_ptr = past_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("kv_append_whitecrow: past_dev has no device ptr".into())
    })?;
    let mut stride_i = kv_stride as i32;
    let mut nkv_i = nkv_heads as i32;
    let mut hd_i = head_dim as i32;
    let mut steps_i = steps as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = i32::try_from(arena_slot_stride).map_err(|_| {
        crate::Error::Backend("kv_append_whitecrow: arena_slot_stride exceeds i32::MAX".into())
    })?;
    // One block per (slot, step, kv_head, group); block = 128 values.
    let groups_per_head = head_dim / 128;
    let grid = crate::HipDim3::new(
        (batch.max(1) * steps * nkv_heads * groups_per_head) as u32,
        1,
        1,
    );
    let block = crate::HipDim3::new(128, 1, 1);
    dev.launch_compute_kernel(
        "grim_kv_append_whitecrow",
        grid,
        block,
        &mut [
            arg(&mut rot_ptr),
            arg(&mut past_ptr),
            arg(&mut dst_ptr),
            arg(&mut stride_i),
            arg(&mut nkv_i),
            arg(&mut hd_i),
            arg(&mut steps_i),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut cap_rows_i),
            arg(&mut sink_rows_i),
        ],
    )
}

/// Item 3 launcher: `grim_qkv_attention_dev`. Same math as `launch_qkv_attention`
/// but reads the KV length from a device scalar `total_dev` instead of a host
/// `kv_seq_len` parameter, making the node graph-capturable.
pub fn launch_qkv_attention_dev(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_tensor: &dyn BackendStorage,
    v_tensor: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_qkv_attention_dev_batch(
        dev,
        q,
        k_tensor,
        v_tensor,
        out,
        out_max,
        out_sum,
        total_dev,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        steps,
        inv_sqrt_d,
        window_lo,
        softcap,
        o_proj_w,
        o_dim,
        fuse_o,
        alibi_slopes,
        has_alibi,
        1,
        0,
        ring,
    )
}

/// P3 batched device-total attention: grid (seq_len, num_heads, batch).
/// Per-slot: q/out stride `seq_len*num_heads*head_dim`, arena regions of
/// `arena_slot_stride` elements, `total_dev[slot]` per-slot KV length.
/// batch=1 with stride 0 matches the legacy kernel exactly.
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_attention_dev_batch(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_tensor: &dyn BackendStorage,
    v_tensor: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let (handle, _gate_fused) = launch_qkv_attention_dev_batch_inner(
        dev,
        q,
        k_tensor,
        v_tensor,
        out,
        out_max,
        out_sum,
        total_dev,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        steps,
        inv_sqrt_d,
        window_lo,
        softcap,
        o_proj_w,
        o_dim,
        fuse_o,
        alibi_slopes,
        has_alibi,
        batch,
        arena_slot_stride,
        ring,
        None,
    )?;
    Ok(handle)
}

/// T2.3: the batched device-total attention with the output gate
/// (`out *= sigmoid(gate)`) folded into the main kernel's epilogue. Returns
/// whether the gate was folded: the split-K arm and the fused O-projection
/// epilogue cannot carry it, and the caller then keeps its separate gate
/// launch. `gate` has the attention output's flat layout.
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_attention_dev_batch_gated(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_tensor: &dyn BackendStorage,
    v_tensor: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    gate: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<bool, crate::Error> {
    let (_handle, gate_fused) = launch_qkv_attention_dev_batch_inner(
        dev,
        q,
        k_tensor,
        v_tensor,
        out,
        out_max,
        out_sum,
        total_dev,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        steps,
        inv_sqrt_d,
        window_lo,
        softcap,
        o_proj_w,
        o_dim,
        fuse_o,
        alibi_slopes,
        has_alibi,
        batch,
        arena_slot_stride,
        ring,
        Some(gate),
    )?;
    Ok(gate_fused)
}

#[allow(clippy::too_many_arguments)]
fn launch_qkv_attention_dev_batch_inner(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_tensor: &dyn BackendStorage,
    v_tensor: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
    gate: Option<&dyn BackendStorage>,
) -> Result<(*mut std::ffi::c_void, bool), crate::Error> {
    const KERNEL: &str = "grim_qkv_attention_dev";
    if head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "{}: head_dim {} exceeds kernel cap of 256",
            KERNEL, head_dim
        )));
    }
    let q_s = q
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: q must be RocmStorage", KERNEL)))?;
    let k_f16 = kv_arena_f16(k_tensor, "grim_qkv_attention_dev k")?;
    let v_f16 = kv_arena_f16(v_tensor, "grim_qkv_attention_dev v")?;
    if k_f16 != v_f16 {
        return Err(crate::Error::Backend(
            "grim_qkv_attention_dev: K/V arenas must share one dtype (storage truth)".into(),
        ));
    }
    let mut f16_flag = k_f16 as i32;
    let k_s = k_tensor
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: k must be RocmStorage", KERNEL)))?;
    let v_s = v_tensor
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: v must be RocmStorage", KERNEL)))?;
    let out_s = out
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: out must be RocmStorage", KERNEL)))?;
    let om_s = out_max
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: out_max must be RocmStorage", KERNEL)))?;
    let os_s = out_sum
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: out_sum must be RocmStorage", KERNEL)))?;
    let total_s = total_dev
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend(format!("{}: total_dev must be RocmStorage", KERNEL))
        })?;
    let oproj_s = o_proj_w
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend(format!("{}: o_proj_w must be RocmStorage", KERNEL))
        })?;
    let alibi_s = alibi_slopes
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend(format!("{}: alibi_slopes must be RocmStorage", KERNEL))
        })?;
    let mut q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no ptr".into()))?;
    let mut k_ptr = k_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k has no ptr".into()))?;
    let mut v_ptr = v_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v has no ptr".into()))?;
    let mut o_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no ptr".into()))?;
    let mut om_ptr = om_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_max has no ptr".into()))?;
    let mut os_ptr = os_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_sum has no ptr".into()))?;
    let mut tot_ptr = total_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("total_dev has no ptr".into()))?;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut steps_i = steps as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut sc = softcap;
    let mut od = o_dim as i32;
    let mut fo = fuse_o as i32;
    let mut asl = alibi_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("alibi has no ptr".into()))?;
    let mut ha = has_alibi as i32;
    let mut opptr = oproj_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("o_proj_w has no ptr".into()))?;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = arena_slot_stride as i32;
    // f16_flag derived from the arenas above (storage truth).
    let grid_dim = crate::HipDim3::new(sl as u32, nh as u32, batch.max(1) as u32);
    let block_dim = crate::HipDim3::new(128, 1, 1);
    // Phase 3 ring (cap_rows <= 0 disables eviction).
    let mut cap_rows_i = ring.cap_rows;
    let f16_splitk_enabled = crate::device::compute::small_m_policy::attn_splitk(
        crate::device::compute::small_m_policy::SplitkArm::F16,
    );
    let (tri_sink_i, tri_window_i) = triangle_mask_params();
    let triangle_active = tri_sink_i > 0 || tri_window_i > 0;
    if k_f16
        && !triangle_active
        && seq_len >= 1
        && seq_len <= 3
        && batch <= 1
        && fuse_o == 0
        && f16_splitk_enabled
    {
        const SPLIT_K: usize = 64; // unified: 64 measured 2.3-3x faster than 8 (32k-131k KV)
        let scratch_ptrs = get_or_alloc_splitk_scratch(dev, num_heads, head_dim)?;
        if let Some((mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr)) = scratch_ptrs {
            let mut split_k_i = SPLIT_K as i32;
            let mut null_diag = 0u64;
            let split_grid = crate::HipDim3::new(SPLIT_K as u32, nh as u32, seq_len as u32);
            let split_block = crate::HipDim3::new(128, 1, 1);
            // T2.4: the split kernel combines in its last-arriving block, so the
            // separate combine launch is gone. The arrival counter lives in the
            // module's device globals (no per-call allocation).
            let handle = dev.launch_compute_kernel(
                "grim_qkv_attention_dev_f16_splitk",
                split_grid,
                split_block,
                &mut [
                    arg(&mut q_ptr),
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut o_ptr),
                    arg(&mut om_ptr),
                    arg(&mut os_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut tot_ptr),
                    arg(&mut steps_i),
                    arg(&mut isd),
                    arg(&mut wl),
                    arg(&mut sc),
                    arg(&mut asl),
                    arg(&mut ha),
                    arg(&mut cap_rows_i),
                    arg(&mut split_k_i),
                    arg(&mut null_diag),
                ],
            )?;
            // T2.3: the split-K arm cannot carry the gate; the caller keeps it.
            return Ok((handle, false));
        }
    }
    let gate_fused = gate.is_some() && fuse_o == 0;
    let mut gate_ptr = match gate {
        Some(g) => g
            .as_any()
            .downcast_ref::<crate::memory::storage::RocmStorage>()
            .and_then(|s| s.device_ptr)
            .ok_or_else(|| crate::Error::Backend("attention gate has no device ptr".into()))?,
        None => 0,
    };
    let mut fuse_gate_i = gate_fused as i32;
    let mut tri_sink = tri_sink_i;
    let mut tri_window = tri_window_i;
    let handle = dev.launch_compute_kernel(
        KERNEL,
        grid_dim,
        block_dim,
        &mut [
            arg(&mut q_ptr),
            arg(&mut k_ptr),
            arg(&mut v_ptr),
            arg(&mut o_ptr),
            arg(&mut om_ptr),
            arg(&mut os_ptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut sc),
            arg(&mut opptr),
            arg(&mut od),
            arg(&mut fo),
            arg(&mut asl),
            arg(&mut ha),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut f16_flag),
            arg(&mut cap_rows_i),
            arg(&mut gate_ptr),
            arg(&mut fuse_gate_i),
            arg(&mut tri_sink),
            arg(&mut tri_window),
        ],
    )?;
    Ok((handle, gate_fused))
}

/// Phase-2 launcher: `grim_qkv_attention_dev_i8`. Device-total twin of the
/// scalar int8 attend: K/V are biased-u8 codes with f32 per-(slot,row,kv_head)
/// scales. Same capture semantics as `launch_qkv_attention_dev_batch`.
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_attention_dev_batch_i8(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    scale_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    // Phase 3 ring (cap_rows <= 0 disables eviction).
    let mut cap_rows_i = ring.cap_rows;
    const KERNEL: &str = "grim_qkv_attention_dev_i8";
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    if head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "{}: head_dim {} exceeds kernel cap of 256",
            KERNEL, head_dim
        )));
    }
    let q_s = q
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: q must be RocmStorage", KERNEL)))?;
    for (buf, what, want) in [
        (k_codes, "k_codes", ArithType::U8),
        (v_codes, "v_codes", ArithType::U8),
        (k_scales, "k_scales", ArithType::F32),
        (v_scales, "v_scales", ArithType::F32),
    ] {
        let r = buf.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!("{KERNEL}: {what} must be RocmStorage"))
        })?;
        if r.dtype.arith != want {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} must be {want:?}, got {:?}",
                r.dtype.arith
            )));
        }
        if !r.device_ptr_is_valid() {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} lacks a valid device pointer"
            )));
        }
    }
    fn dc<'a>(
        b: &'a dyn BackendStorage,
        what: &'static str,
    ) -> Result<&'a RocmStorage, crate::Error> {
        b.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!(
                "grim_qkv_attention_dev_i8: {what} must be RocmStorage"
            ))
        })
    }
    let out_s = dc(out, "out")?;
    let om_s = dc(out_max, "out_max")?;
    let os_s = dc(out_sum, "out_sum")?;
    let total_s = dc(total_dev, "total_dev")?;
    let oproj_s = dc(o_proj_w, "o_proj_w")?;
    let alibi_s = dc(alibi_slopes, "alibi_slopes")?;
    let kq = dc(k_codes, "k_codes")?;
    let ks = dc(k_scales, "k_scales")?;
    let vq = dc(v_codes, "v_codes")?;
    let vs = dc(v_scales, "v_scales")?;
    let mut q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no ptr".into()))?;
    let mut k_ptr = kq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_codes have no ptr".into()))?;
    let mut ksc_ptr = ks
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_scales have no ptr".into()))?;
    let mut v_ptr = vq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_codes have no ptr".into()))?;
    let mut vsc_ptr = vs
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_scales have no ptr".into()))?;
    let mut o_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no ptr".into()))?;
    let mut om_ptr = om_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_max has no ptr".into()))?;
    let mut os_ptr = os_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_sum has no ptr".into()))?;
    let mut tot_ptr = total_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("total_dev has no ptr".into()))?;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut steps_i = steps as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut sc = softcap;
    let mut od = o_dim as i32;
    let mut fo = fuse_o as i32;
    let mut asl = alibi_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("alibi_slopes has no ptr".into()))?;
    let mut ha = has_alibi as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = arena_slot_stride as i32;
    let mut sc_slot_stride_i = scale_slot_stride as i32;
    let mut opptr = oproj_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("o_proj_w has no ptr".into()))?;
    let q81_splitk_enabled = crate::device::compute::small_m_policy::attn_splitk(
        crate::device::compute::small_m_policy::SplitkArm::Q81,
    );
    if seq_len >= 1 && seq_len <= 3 && batch <= 1 && fuse_o == 0 && q81_splitk_enabled {
        const SPLIT_K: usize = 64; // unified: 64 measured 2.3-3x faster than 8 (32k-131k KV)
        let total_h = (seq_len as usize) * (num_heads as usize);
        let scratch_ptrs = get_or_alloc_splitk_scratch(dev, num_heads, head_dim)?;
        if let Some((mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr)) = scratch_ptrs {
            let mut split_k_i = SPLIT_K as i32;
            let split_grid = crate::HipDim3::new(SPLIT_K as u32, nh as u32, seq_len as u32);
            let split_block = crate::HipDim3::new(128, 1, 1);
            dev.launch_compute_kernel(
                "grim_qkv_attention_dev_q81_splitk",
                split_grid,
                split_block,
                &mut [
                    arg(&mut q_ptr),
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut tot_ptr),
                    arg(&mut steps_i),
                    arg(&mut isd),
                    arg(&mut wl),
                    arg(&mut sc),
                    arg(&mut asl),
                    arg(&mut ha),
                    arg(&mut slot_stride_i),
                    arg(&mut cap_rows_i),
                    arg(&mut split_k_i),
                ],
            )?;
            let mut total_h_i = total_h as i32;
            let comb_grid = crate::HipDim3::new(total_h as u32, 1, 1);
            let comb_block = crate::HipDim3::new(hd as u32, 1, 1);
            return dev.launch_compute_kernel(
                "grim_qkv_attention_splitk_combine",
                comb_grid,
                comb_block,
                &mut [
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut o_ptr),
                    arg(&mut om_ptr),
                    arg(&mut os_ptr),
                    arg(&mut total_h_i),
                    arg(&mut hd),
                    arg(&mut split_k_i),
                ],
            );
        }
    }
    let grid_dim = crate::HipDim3::new(sl as u32, nh as u32, batch.max(1) as u32);
    let block_dim = crate::HipDim3::new(128, 1, 1);
    dev.launch_compute_kernel(
        KERNEL,
        grid_dim,
        block_dim,
        &mut [
            // Argument order MUST match `grim_qkv_attention_dev_i8`'s parameter
            // list exactly. The i8 kernel takes the code/scale pointers LAST
            // (after the batch/slot strides), not next to k/v: emitting them
            // early made the kernel treat `k_scales` as `out`, `num_heads` as a
            // pointer, and fault at the first dereference.
            arg(&mut q_ptr),
            arg(&mut k_ptr),
            arg(&mut v_ptr),
            arg(&mut o_ptr),
            arg(&mut om_ptr),
            arg(&mut os_ptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut sc),
            arg(&mut opptr),
            arg(&mut od),
            arg(&mut fo),
            arg(&mut asl),
            arg(&mut ha),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut ksc_ptr),
            arg(&mut vsc_ptr),
            arg(&mut sc_slot_stride_i),
            arg(&mut cap_rows_i),
        ],
    )
}

pub fn launch_qkv_attention_dev_batch_i4(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    scale_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    // Phase 3 ring (cap_rows <= 0 disables eviction).
    let mut cap_rows_i = ring.cap_rows;
    const KERNEL: &str = "grim_qkv_attention_dev_i4";
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    if head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "{}: head_dim {} exceeds kernel cap of 256",
            KERNEL, head_dim
        )));
    }
    let q_s = q
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{}: q must be RocmStorage", KERNEL)))?;
    for (buf, what, want) in [
        (k_codes, "k_codes", ArithType::U8),
        (v_codes, "v_codes", ArithType::U8),
        (k_scales, "k_scales", ArithType::F32),
        (v_scales, "v_scales", ArithType::F32),
    ] {
        let r = buf.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!("{KERNEL}: {what} must be RocmStorage"))
        })?;
        if r.dtype.arith != want {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} must be {want:?}, got {:?}",
                r.dtype.arith
            )));
        }
        if !r.device_ptr_is_valid() {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} lacks a valid device pointer"
            )));
        }
    }
    fn dc<'a>(
        b: &'a dyn BackendStorage,
        what: &'static str,
    ) -> Result<&'a RocmStorage, crate::Error> {
        b.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!(
                "grim_qkv_attention_dev_i4: {what} must be RocmStorage"
            ))
        })
    }
    let out_s = dc(out, "out")?;
    let om_s = dc(out_max, "out_max")?;
    let os_s = dc(out_sum, "out_sum")?;
    let total_s = dc(total_dev, "total_dev")?;
    let oproj_s = dc(o_proj_w, "o_proj_w")?;
    let alibi_s = dc(alibi_slopes, "alibi_slopes")?;
    let kq = dc(k_codes, "k_codes")?;
    let ks = dc(k_scales, "k_scales")?;
    let vq = dc(v_codes, "v_codes")?;
    let vs = dc(v_scales, "v_scales")?;
    let mut q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no ptr".into()))?;
    let mut k_ptr = kq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_codes have no ptr".into()))?;
    let mut ksc_ptr = ks
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_scales have no ptr".into()))?;
    let mut v_ptr = vq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_codes have no ptr".into()))?;
    let mut vsc_ptr = vs
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_scales have no ptr".into()))?;
    let mut o_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no ptr".into()))?;
    let mut om_ptr = om_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_max has no ptr".into()))?;
    let mut os_ptr = os_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_sum has no ptr".into()))?;
    let mut tot_ptr = total_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("total_dev has no ptr".into()))?;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut steps_i = steps as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut sc = softcap;
    let mut od = o_dim as i32;
    let mut fo = fuse_o as i32;
    let mut asl = alibi_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("alibi_slopes has no ptr".into()))?;
    let mut ha = has_alibi as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = arena_slot_stride as i32;
    let mut sc_slot_stride_i = scale_slot_stride as i32;
    let mut opptr = oproj_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("o_proj_w has no ptr".into()))?;
    let q81_splitk_enabled = crate::device::compute::small_m_policy::attn_splitk(
        crate::device::compute::small_m_policy::SplitkArm::Q81,
    );
    if seq_len >= 1 && seq_len <= 3 && batch <= 1 && fuse_o == 0 && q81_splitk_enabled {
        const SPLIT_K: usize = 64; // unified: 64 measured 2.3-3x faster than 8 (32k-131k KV)
        let total_h = (seq_len as usize) * (num_heads as usize);
        let scratch_ptrs = get_or_alloc_splitk_scratch(dev, num_heads, head_dim)?;
        if let Some((mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr)) = scratch_ptrs {
            let mut split_k_i = SPLIT_K as i32;
            let split_grid = crate::HipDim3::new(SPLIT_K as u32, nh as u32, seq_len as u32);
            let split_block = crate::HipDim3::new(128, 1, 1);
            dev.launch_compute_kernel(
                "grim_qkv_attention_dev_q81_splitk",
                split_grid,
                split_block,
                &mut [
                    arg(&mut q_ptr),
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut tot_ptr),
                    arg(&mut steps_i),
                    arg(&mut isd),
                    arg(&mut wl),
                    arg(&mut sc),
                    arg(&mut asl),
                    arg(&mut ha),
                    arg(&mut slot_stride_i),
                    arg(&mut cap_rows_i),
                    arg(&mut split_k_i),
                ],
            )?;
            let mut total_h_i = total_h as i32;
            let comb_grid = crate::HipDim3::new(total_h as u32, 1, 1);
            let comb_block = crate::HipDim3::new(hd as u32, 1, 1);
            return dev.launch_compute_kernel(
                "grim_qkv_attention_splitk_combine",
                comb_grid,
                comb_block,
                &mut [
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut o_ptr),
                    arg(&mut om_ptr),
                    arg(&mut os_ptr),
                    arg(&mut total_h_i),
                    arg(&mut hd),
                    arg(&mut split_k_i),
                ],
            );
        }
    }
    let grid_dim = crate::HipDim3::new(sl as u32, nh as u32, batch.max(1) as u32);
    let block_dim = crate::HipDim3::new(128, 1, 1);
    dev.launch_compute_kernel(
        KERNEL,
        grid_dim,
        block_dim,
        &mut [
            // Argument order MUST match `grim_qkv_attention_dev_i4`'s parameter
            // list exactly. The i4 kernel takes the code/scale pointers LAST
            // (after the batch/slot strides), not next to k/v: emitting them
            // early made the kernel treat `k_scales` as `out`, `num_heads` as a
            // pointer, and fault at the first dereference.
            arg(&mut q_ptr),
            arg(&mut k_ptr),
            arg(&mut v_ptr),
            arg(&mut o_ptr),
            arg(&mut om_ptr),
            arg(&mut os_ptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut sc),
            arg(&mut opptr),
            arg(&mut od),
            arg(&mut fo),
            arg(&mut asl),
            arg(&mut ha),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut ksc_ptr),
            arg(&mut vsc_ptr),
            arg(&mut sc_slot_stride_i),
            arg(&mut cap_rows_i),
        ],
    )
}

struct K8v4QuestState {
    k_min_i8: crate::memory::storage::RocmStorage,
    k_max_i8: crate::memory::storage::RocmStorage,
    k_scale_f16: crate::memory::storage::RocmStorage,
    scores: crate::memory::storage::RocmStorage,
    block_ids: crate::memory::storage::RocmStorage,
    k_keep_dev: crate::memory::storage::RocmStorage,
    max_blocks: usize,
}

fn k8v4_quest_registry()
-> &'static std::sync::Mutex<std::collections::HashMap<(usize, u64, u64), K8v4QuestState>> {
    static REG: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, u64, u64), K8v4QuestState>>,
    > = std::sync::OnceLock::new();
    REG.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn sparse_decode_pct() -> usize {
    std::env::var("GRIM_SPARSE_DECODE_PCT")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&p| p > 0 && p < 100)
        .unwrap_or(0)
}

fn get_or_alloc_k8v4_quest_ptrs(
    dev: &crate::RocmDevice,
    k_ptr: u64,
    num_kv_heads: u32,
    max_ctx: u32,
) -> Result<(u64, u64, u64, u64, u64, u64, usize), crate::Error> {
    use crate::memory::storage::RocmStorage;
    use grim_tensor::{DType, Shape};
    let ord = dev.ordinal();
    let max_blocks = ((max_ctx as usize) + 31) / 32;
    let mut map = k8v4_quest_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // E3: key by (device, k_ptr, stream) so concurrent streams never alias Quest metadata.
    let entry = map.entry((ord, k_ptr, dev.active_stream() as u64));
    let st = match entry {
        std::collections::hash_map::Entry::Occupied(o) if o.get().max_blocks >= max_blocks => {
            o.into_mut()
        }
        other => {
            let _dg = crate::DeviceGuard::set(ord as i32);
            let nkv = num_kv_heads as usize;
            let k_min_i8 = RocmStorage::alloc_gpu(
                &Shape::new(vec![max_blocks * nkv * 256]),
                DType::U8,
                &dev.allocator_handle(),
                ord,
            )?;
            let k_max_i8 = RocmStorage::alloc_gpu(
                &Shape::new(vec![max_blocks * nkv * 256]),
                DType::U8,
                &dev.allocator_handle(),
                ord,
            )?;
            let k_scale_f16 = RocmStorage::alloc_gpu(
                &Shape::new(vec![max_blocks * nkv]),
                DType::F16,
                &dev.allocator_handle(),
                ord,
            )?;
            let scores = RocmStorage::alloc_gpu(
                &Shape::new(vec![nkv * max_blocks]),
                DType::F32,
                &dev.allocator_handle(),
                ord,
            )?;
            let block_ids = RocmStorage::alloc_gpu(
                &Shape::new(vec![nkv * max_blocks]),
                DType::U32,
                &dev.allocator_handle(),
                ord,
            )?;
            let k_keep_dev = RocmStorage::alloc_gpu(
                &Shape::new(vec![64]),
                DType::U32,
                &dev.allocator_handle(),
                ord,
            )?;
            let state = K8v4QuestState {
                k_min_i8,
                k_max_i8,
                k_scale_f16,
                scores,
                block_ids,
                k_keep_dev,
                max_blocks,
            };
            match other {
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    o.insert(state);
                    o.into_mut()
                }
                std::collections::hash_map::Entry::Vacant(v) => v.insert(state),
            }
        }
    };
    Ok((
        st.k_min_i8.device_ptr().unwrap_or(0) as u64,
        st.k_max_i8.device_ptr().unwrap_or(0) as u64,
        st.k_scale_f16.device_ptr().unwrap_or(0) as u64,
        st.scores.device_ptr().unwrap_or(0) as u64,
        st.block_ids.device_ptr().unwrap_or(0) as u64,
        st.k_keep_dev.device_ptr().unwrap_or(0) as u64,
        st.max_blocks,
    ))
}

/// Build per-page (BC=32) int8 K min/max + f16 scale metadata once after `DecodeGraph` adopts `k_arena`.
pub fn build_k8v4_quest_minmax(
    dev: &crate::RocmDevice,
    k_arena: &dyn BackendStorage,
    num_kv_heads: u32,
    total_rows: u32,
    max_ctx: u32,
) -> Result<(), crate::Error> {
    use crate::memory::storage::RocmStorage;
    if total_rows == 0 {
        return Ok(());
    }
    let _dg = crate::DeviceGuard::set(dev.ordinal() as i32);
    let mut k_ptr = k_arena
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("build_k8v4_quest_minmax: k ptr".into()))?;
    let (mut kmin_ptr, mut kmax_ptr, mut kscale_ptr, _, _, _, _) =
        get_or_alloc_k8v4_quest_ptrs(dev, k_ptr as u64, num_kv_heads, max_ctx)?;
    let n_blocks = ((total_rows as usize) + 31) / 32;
    let mut nkv = num_kv_heads as i32;
    let mut tot = total_rows as i32;
    dev.launch_compute_kernel(
        "grim_q81_build_minmax_f16_bc32",
        crate::HipDim3::new(n_blocks as u32, num_kv_heads, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut k_ptr),
            arg(&mut kmin_ptr),
            arg(&mut kmax_ptr),
            arg(&mut kscale_ptr),
            arg(&mut nkv),
            arg(&mut tot),
        ],
    )?;
    Ok(())
}

/// Test/verification wrapper: launch `grim_q81_build_minmax_f16_bc32` into
/// CALLER-OWNED metadata buffers (kernels write raw bytes; dtype is opaque).
/// `total_rows` rows of `k_arena` are treated as valid.
pub fn build_minmax_f16_bc32_into(
    dev: &crate::RocmDevice,
    k_arena: &dyn BackendStorage,
    k_min: &dyn BackendStorage,
    k_max: &dyn BackendStorage,
    k_scale: &dyn BackendStorage,
    num_kv_heads: u32,
    total_rows: u32,
) -> Result<(), crate::Error> {
    use crate::memory::storage::RocmStorage;
    if total_rows == 0 {
        return Ok(());
    }
    let _dg = crate::DeviceGuard::set(dev.ordinal() as i32);
    let mut k_ptr = k_arena
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("build_minmax_into: k ptr".into()))?;
    let mut kmin_ptr = k_min
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("build_minmax_into: kmin ptr".into()))?;
    let mut kmax_ptr = k_max
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("build_minmax_into: kmax ptr".into()))?;
    let mut kscale_ptr = k_scale
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("build_minmax_into: kscale ptr".into()))?;
    let n_blocks = ((total_rows as usize) + 31) / 32;
    let mut nkv = num_kv_heads as i32;
    let mut tot = total_rows as i32;
    dev.launch_compute_kernel(
        "grim_q81_build_minmax_f16_bc32",
        crate::HipDim3::new(n_blocks as u32, num_kv_heads, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut k_ptr),
            arg(&mut kmin_ptr),
            arg(&mut kmax_ptr),
            arg(&mut kscale_ptr),
            arg(&mut nkv),
            arg(&mut tot),
        ],
    )?;
    Ok(())
}

/// Test/verification wrapper: launch the incremental `grim_q81_minmax_update_f16_bc32`
/// refresh into CALLER-OWNED metadata buffers. `total_dev` must hold the
/// PRE-step row count as an i32 bit pattern; `steps` rows are treated as newly
/// appended (span covers at most 2 BC=32 blocks for steps <= 32).
pub fn update_minmax_f16_bc32_rows(
    dev: &crate::RocmDevice,
    k_arena: &dyn BackendStorage,
    k_min: &dyn BackendStorage,
    k_max: &dyn BackendStorage,
    k_scale: &dyn BackendStorage,
    num_kv_heads: u32,
    total_dev: &dyn BackendStorage,
    steps: u32,
) -> Result<(), crate::Error> {
    use crate::memory::storage::RocmStorage;
    let _dg = crate::DeviceGuard::set(dev.ordinal() as i32);
    let mut k_ptr = k_arena
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("update_minmax_rows: k ptr".into()))?;
    let mut kmin_ptr = k_min
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("update_minmax_rows: kmin ptr".into()))?;
    let mut kmax_ptr = k_max
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("update_minmax_rows: kmax ptr".into()))?;
    let mut kscale_ptr = k_scale
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("update_minmax_rows: kscale ptr".into()))?;
    let mut tot_ptr = total_dev
        .as_any()
        .downcast_ref::<RocmStorage>()
        .and_then(|s| s.device_ptr)
        .ok_or_else(|| crate::Error::Backend("update_minmax_rows: tot ptr".into()))?;
    let mut nkv = num_kv_heads as i32;
    let mut steps_i = steps as i32;
    dev.launch_compute_kernel(
        "grim_q81_minmax_update_f16_bc32",
        crate::HipDim3::new(2, num_kv_heads, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut k_ptr),
            arg(&mut kmin_ptr),
            arg(&mut kmax_ptr),
            arg(&mut kscale_ptr),
            arg(&mut nkv),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
        ],
    )?;
    Ok(())
}

/// Graph launcher for `grim_qkv_attention_dev_k8v4_gqa_splitk` (dense or Quest BC=32 sparse).
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_attention_dev_batch_k8v4(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_qkv_attention_dev_batch_splitk_named(
        "grim_qkv_attention_dev_k8v4_gqa_splitk",
        Some("grim_qkv_attention_dev_k8v4_gqa_splitk_sparse"),
        dev,
        q,
        k_arena,
        v_arena,
        out,
        out_max,
        out_sum,
        total_dev,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        steps,
        inv_sqrt_d,
    )
}

/// K6V4 (2026-12-16): graph split-K attention. No Quest-sparse variant yet,
/// so the sparse kernel is None and the dense kernel always runs.
pub fn launch_qkv_attention_dev_batch_k6v4(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let kernel = match head_dim {
        64 => "grim_qkv_attention_dev_k6v4_gqa_splitk_hd64",
        128 => "grim_qkv_attention_dev_k6v4_gqa_splitk_hd128",
        256 => "grim_qkv_attention_dev_k6v4_gqa_splitk_hd256",
        other => {
            return Err(crate::Error::Backend(format!(
                "k6v4 splitk: head_dim {other} not in {{64,128,256}}"
            )));
        }
    };
    launch_qkv_attention_dev_batch_splitk_named(
        kernel,
        None,
        dev,
        q,
        k_arena,
        v_arena,
        out,
        out_max,
        out_sum,
        total_dev,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        steps,
        inv_sqrt_d,
    )
}

fn launch_qkv_attention_dev_batch_splitk_named(
    kernel: &str,
    kernel_sparse: Option<&str>,
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    fn dc<'a>(b: &'a dyn BackendStorage, w: &'static str) -> Result<&'a RocmStorage, crate::Error> {
        b.as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| crate::Error::Backend(format!("splitk: {w}")))
    }
    let mut q_ptr = dc(q, "q")?
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q ptr".into()))?;
    let mut k_ptr = dc(k_arena, "k")?
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k ptr".into()))?;
    let mut v_ptr = dc(v_arena, "v")?
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v ptr".into()))?;
    let mut o_ptr = dc(out, "o")?
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("o ptr".into()))?;
    let mut om_ptr = dc(out_max, "om")?
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("om ptr".into()))?;
    let mut os_ptr = dc(out_sum, "os")?
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("os ptr".into()))?;
    let mut tot_ptr = dc(total_dev, "tot")?
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("tot ptr".into()))?;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut steps_i = steps as i32;
    let mut isd = inv_sqrt_d;
    // GRIM_QSA_SPLITK overrides the 64-split default (clamped to the scratch
    // capacity by the resolver).
    let split_k: usize = crate::device::compute::small_m_policy::qsa_splitk(64);
    let mut split_k_i = split_k as i32;
    let total_h = (seq_len as usize) * (num_heads as usize);
    let mut total_h_i = total_h as i32;
    let (mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr) =
        get_or_alloc_splitk_scratch(dev, num_heads, head_dim)?
            .ok_or_else(|| crate::Error::Backend(format!("{kernel}: scratch alloc failed")))?;

    // grid.z tiles the query rows in 12-slot CTAs (MAX_Q_PER_WAVE=3 x 4 waves).
    // It was hardcoded to 1, so every row past the first 12 was silently dropped:
    // at M=3 (q_per_kv=6 -> n_q=18) the last 6 q rows were never computed and
    // their split-K partials kept stale scratch - the whole-row garbage the M=3
    // soak saw. M=2 (n_q=12) fit exactly.
    let q_tiles = (((num_heads as usize) * (seq_len as usize)) / (num_kv_heads.max(1) as usize))
        .div_ceil(12) as u32;
    // Triangle attention (B1) applies on the dense split-K kernel; skip the
    // Quest block-sparse arm under it so the per-position mask is honored.
    let (tri_sink_i, tri_window_i) = triangle_mask_params();
    let pct = if tri_sink_i > 0 || tri_window_i > 0 {
        0
    } else {
        sparse_decode_pct()
    };
    if pct > 0 && head_dim == 256 && kernel_sparse.is_some() {
        let max_ctx = std::env::var("GRIM_KV_CACHE_LEN")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&n| n >= 64)
            .unwrap_or(4096);
        let (
            mut kmin_ptr,
            mut kmax_ptr,
            mut kscale_ptr,
            mut scores_ptr,
            mut bids_ptr,
            mut kkeep_ptr,
            max_blocks,
        ) = get_or_alloc_k8v4_quest_ptrs(dev, k_ptr as u64, num_kv_heads, max_ctx)?;
        let mut max_b_i = max_blocks as i32;
        let mut pct_i = pct as i32;
        // 1b: refresh min/max for the 1-2 blocks this step appends into (rows
        // [total, total+steps)) so pages past the DecodeGraph adoption position
        // stay indexed for long generations. Launched on the capture stream =>
        // graph-captured and stream-ordered before every score/top-k read.
        // MTP rollback may briefly include rejected draft rows in a block's
        // bound — that WIDENS it (Quest keeps extra blocks, never drops one)
        // and self-corrects on overwrite. See the kernel's doc comment.
        // GRIM_K8V4_MINMAX_UPDATE=0 disables the refresh (A/B parity harness;
        // adoption-time minmax + pinned tail only — the pre-1b behavior).
        let minmax_update_on = !matches!(
            std::env::var("GRIM_K8V4_MINMAX_UPDATE").as_deref(),
            Ok("0" | "false" | "off")
        );
        if minmax_update_on {
            dev.launch_compute_kernel(
                "grim_q81_minmax_update_f16_bc32",
                crate::HipDim3::new(2, num_kv_heads, 1),
                crate::HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut k_ptr),
                    arg(&mut kmin_ptr),
                    arg(&mut kmax_ptr),
                    arg(&mut kscale_ptr),
                    arg(&mut nkv),
                    arg(&mut tot_ptr),
                    arg(&mut steps_i),
                ],
            )?;
        }
        dev.launch_compute_kernel(
            "grim_q81_decode_quest_score_bc32",
            crate::HipDim3::new(max_blocks as u32, num_kv_heads, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut q_ptr),
                arg(&mut kmin_ptr),
                arg(&mut kmax_ptr),
                arg(&mut kscale_ptr),
                arg(&mut scores_ptr),
                arg(&mut tot_ptr),
                arg(&mut steps_i),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut max_b_i),
            ],
        )?;
        dev.launch_compute_kernel(
            "grim_q81_decode_quest_topk_bc32",
            crate::HipDim3::new(num_kv_heads, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut scores_ptr),
                arg(&mut bids_ptr),
                arg(&mut kkeep_ptr),
                arg(&mut tot_ptr),
                arg(&mut steps_i),
                arg(&mut max_b_i),
                arg(&mut pct_i),
            ],
        )?;
        dev.launch_compute_kernel(
            kernel_sparse.unwrap_or(kernel),
            crate::HipDim3::new(split_k as u32, num_kv_heads, q_tiles),
            crate::HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut q_ptr),
                arg(&mut k_ptr),
                arg(&mut v_ptr),
                arg(&mut bids_ptr),
                arg(&mut kkeep_ptr),
                arg(&mut p_out_ptr),
                arg(&mut p_max_ptr),
                arg(&mut p_sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut sl),
                arg(&mut tot_ptr),
                arg(&mut steps_i),
                arg(&mut isd),
                arg(&mut split_k_i),
                arg(&mut max_b_i),
            ],
        )?;
    } else {
        let mut tri_sink = tri_sink_i;
        let mut tri_window = tri_window_i;
        dev.launch_compute_kernel(
            kernel,
            crate::HipDim3::new(split_k as u32, num_kv_heads, q_tiles),
            crate::HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut q_ptr),
                arg(&mut k_ptr),
                arg(&mut v_ptr),
                arg(&mut p_out_ptr),
                arg(&mut p_max_ptr),
                arg(&mut p_sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut sl),
                arg(&mut tot_ptr),
                arg(&mut steps_i),
                arg(&mut isd),
                arg(&mut split_k_i),
                arg(&mut tri_sink),
                arg(&mut tri_window),
            ],
        )?;
    }
    dev.launch_compute_kernel(
        "grim_qkv_attention_splitk_combine",
        crate::HipDim3::new(total_h as u32, 1, 1),
        crate::HipDim3::new(head_dim, 1, 1),
        &mut [
            arg(&mut p_out_ptr),
            arg(&mut p_max_ptr),
            arg(&mut p_sum_ptr),
            arg(&mut o_ptr),
            arg(&mut om_ptr),
            arg(&mut os_ptr),
            arg(&mut total_h_i),
            arg(&mut hd),
            arg(&mut split_k_i),
        ],
    )
}

/// Dequantize a Q8_1 KV arena slot into f16 [kv_seq_len, num_kv_heads, head_dim]
/// for the query-tiled attention. Mirrors `grim_q81_kv_dequant_f16`.
fn q81_arena_dequant_f16(
    dev: &crate::RocmDevice,
    arena: &crate::memory::storage::RocmStorage,
    num_kv_heads: usize,
    head_dim: usize,
    kv_seq_len: usize,
    slot: usize,
    arena_slot_stride: usize,
) -> Result<crate::memory::storage::RocmStorage, crate::Error> {
    let out = crate::memory::storage::RocmStorage::alloc_gpu(
        &grim_tensor::Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]),
        grim_tensor::DType {
            arith: grim_tensor::dtype::ArithType::F16,
            storage: grim_tensor::dtype::Storage::Native,
        },
        &dev.allocator,
        dev.ordinal,
    )?;
    let mut sptr = arena
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q81 dequant: arena has no ptr".into()))?;
    let mut dptr = out
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q81 dequant: out has no ptr".into()))?;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut kv = kv_seq_len as i32;
    let mut sl = slot as i32;
    let mut ass = arena_slot_stride as i32;
    dev.launch_compute_kernel(
        "grim_q81_kv_dequant_f16",
        crate::HipDim3::new((kv_seq_len * num_kv_heads) as u32, 1, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut sptr),
            arg(&mut dptr),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut kv),
            arg(&mut sl),
            arg(&mut ass),
        ],
    )?;
    Ok(out)
}

pub fn launch_qkv_attention_dev_batch_q81(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut cap_rows_i = ring.cap_rows;
    const KERNEL: &str = "grim_qkv_attention_dev_q81";
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    if head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "{KERNEL}: head_dim {head_dim} exceeds kernel cap of 256"
        )));
    }
    if head_dim % 32 != 0 {
        return Err(crate::Error::Backend(format!(
            "{KERNEL}: head_dim {head_dim} must be a multiple of 32"
        )));
    }
    let q_s = q
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{KERNEL}: q must be RocmStorage")))?;
    for (buf, what) in [(k_arena, "k_arena"), (v_arena, "v_arena")] {
        let r = buf.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!("{KERNEL}: {what} must be RocmStorage"))
        })?;
        if r.dtype.arith != ArithType::U8 {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} must be U8, got {:?}",
                r.dtype.arith
            )));
        }
        if !r.device_ptr_is_valid() {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} lacks a valid device pointer"
            )));
        }
    }
    fn dc<'a>(
        b: &'a dyn BackendStorage,
        what: &'static str,
    ) -> Result<&'a RocmStorage, crate::Error> {
        b.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!(
                "grim_qkv_attention_dev_q81: {what} must be RocmStorage"
            ))
        })
    }
    let out_s = dc(out, "out")?;
    let om_s = dc(out_max, "out_max")?;
    let os_s = dc(out_sum, "out_sum")?;
    let total_s = dc(total_dev, "total_dev")?;
    let oproj_s = dc(o_proj_w, "o_proj_w")?;
    let alibi_s = dc(alibi_slopes, "alibi_slopes")?;
    let kq = dc(k_arena, "k_arena")?;
    let vq = dc(v_arena, "v_arena")?;
    let mut q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no ptr".into()))?;
    let mut k_ptr = kq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_arena has no ptr".into()))?;
    let mut v_ptr = vq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_arena has no ptr".into()))?;
    let mut o_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no ptr".into()))?;
    let mut om_ptr = om_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_max has no ptr".into()))?;
    let mut os_ptr = os_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_sum has no ptr".into()))?;
    let mut tot_ptr = total_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("total_dev has no ptr".into()))?;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut steps_i = steps as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut sc = softcap;
    let mut od = o_dim as i32;
    let mut fo = fuse_o as i32;
    let mut asl = alibi_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("alibi_slopes has no ptr".into()))?;
    let mut ha = has_alibi as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = i32::try_from(arena_slot_stride).map_err(|_| {
        crate::Error::Backend(format!("{KERNEL}: arena_slot_stride exceeds i32::MAX"))
    })?;
    let mut opptr = oproj_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("o_proj_w has no ptr".into()))?;
    let q81_splitk_enabled = crate::device::compute::small_m_policy::attn_splitk(
        crate::device::compute::small_m_policy::SplitkArm::Q81,
    );
    // Opt-in (GRIM_Q81_TILED): long-context Q8_1 KV through dequant-once + the
    // query-tiled WMMA attention. Q8_1 has no tiled kernel, so the plain kernel
    // re-reads the whole KV range per query (measured 135-829 ms at M=64..512,
    // 32k KV, vs F16 7-37 ms on the same tiled kernel). The WMMA kernel ignores
    // out_max/out_sum, hence the gate stays opt-in until callers are audited.
    let q81_tiled = matches!(
        std::env::var("GRIM_Q81_TILED").as_deref(),
        Ok("1" | "true" | "on")
    );
    if q81_tiled
        && seq_len >= 64
        && batch <= 1
        && fuse_o == 0
        && softcap <= 0.0
        && has_alibi == 0
        && window_lo <= 0
        && head_dim == 256
    {
        // The launcher gets kv only on the device (total_dev); read the 4-byte
        // scalar back once so the f32 scratch can be sized.
        let mut kv_host: i32 = 0;
        let rc = unsafe {
            crate::hipMemcpy(
                &mut kv_host as *mut i32 as *mut std::ffi::c_void,
                tot_ptr as *const std::ffi::c_void,
                4,
                crate::HipMemcpyKind::DeviceToHost,
            )
        };
        if rc == 0 && kv_host > 0 {
            let kv = kv_host as usize;
            let k_f16 = q81_arena_dequant_f16(
                dev,
                kq,
                num_kv_heads as usize,
                head_dim as usize,
                kv,
                0,
                arena_slot_stride,
            )?;
            let v_f16 = q81_arena_dequant_f16(
                dev,
                vq,
                num_kv_heads as usize,
                head_dim as usize,
                kv,
                0,
                arena_slot_stride,
            )?;
            let mut q_p = q_ptr;
            let mut k_p = k_f16
                .device_ptr
                .ok_or_else(|| crate::Error::Backend("q81 tiled: k_f16 ptr".into()))?;
            let mut v_p = v_f16
                .device_ptr
                .ok_or_else(|| crate::Error::Backend("q81 tiled: v_f16 ptr".into()))?;
            let mut o_p = o_ptr;
            let mut nh2 = num_heads as i32;
            let mut nkv2 = num_kv_heads as i32;
            let mut hd2 = head_dim as i32;
            let mut sl2 = seq_len as i32;
            let mut ksl2 = kv as i32;
            let mut co2 = kv.saturating_sub(seq_len as usize) as i32;
            let q_per_kv = (num_heads / num_kv_heads.max(1)) as u32;
            let mut isd2 = inv_sqrt_d;
            let stream = dev.launch_compute_kernel(
                // The same f16 WMMA kernel the native f16 arm uses at M>=64.
                "grim_qkv_attention_wmma_f16_v4_bc64",
                crate::HipDim3::new((seq_len as usize).div_ceil(16) as u32, num_kv_heads, 1),
                crate::HipDim3::new(q_per_kv * 32, 1, 1),
                &mut [
                    arg(&mut q_p),
                    arg(&mut k_p),
                    arg(&mut v_p),
                    arg(&mut o_p),
                    arg(&mut nh2),
                    arg(&mut nkv2),
                    arg(&mut hd2),
                    arg(&mut sl2),
                    arg(&mut ksl2),
                    arg(&mut co2),
                    arg(&mut isd2),
                ],
            )?;
            return Ok(stream);
        }
    }
    if seq_len >= 1 && seq_len <= 8 && batch <= 1 && fuse_o == 0 && q81_splitk_enabled {
        let gqa_ok = head_dim == 256
            && num_kv_heads > 0
            && num_heads % num_kv_heads == 0
            && (num_heads / num_kv_heads) <= 6
            // grid.z tiles the query rows (MAX_Q_PER_WAVE=3 x 4 waves = 12 per
            // CTA); seq_len<=4 (n_q<=24) is covered across at most two CTAs.
            && seq_len <= 8
            && window_lo <= 0
            && softcap <= 0.0
            && has_alibi == 0
            && cap_rows_i == 0
            && crate::device::compute::small_m_policy::attn_splitk(
                crate::device::compute::small_m_policy::SplitkArm::Gqa,
            );
        let split_k: usize =
            crate::device::compute::small_m_policy::qsa_splitk(if gqa_ok { 64 } else { 8 });
        let total_h = (seq_len as usize) * (num_heads as usize);
        let scratch_ptrs = get_or_alloc_splitk_scratch(dev, num_heads, head_dim)?;
        if let Some((mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr)) = scratch_ptrs {
            let mut split_k_i = split_k as i32;
            if gqa_ok {
                dev.launch_compute_kernel(
                    "grim_qkv_attention_dev_q81_gqa_splitk",
                    crate::HipDim3::new(
                        split_k as u32,
                        nkv as u32,
                        (((nh as usize / nkv.max(1) as usize) * sl as usize).div_ceil(8 * 3)).max(1)
                            as u32,
                    ),
                    crate::HipDim3::new(256, 1, 1),
                    &mut [
                        arg(&mut q_ptr),
                        arg(&mut k_ptr),
                        arg(&mut v_ptr),
                        arg(&mut p_out_ptr),
                        arg(&mut p_max_ptr),
                        arg(&mut p_sum_ptr),
                        arg(&mut nh),
                        arg(&mut nkv),
                        arg(&mut sl),
                        arg(&mut tot_ptr),
                        arg(&mut steps_i),
                        arg(&mut isd),
                        arg(&mut split_k_i),
                    ],
                )?;
                let mut total_h_i = total_h as i32;
                return dev.launch_compute_kernel(
                    "grim_qkv_attention_splitk_combine",
                    crate::HipDim3::new(total_h as u32, 1, 1),
                    crate::HipDim3::new(head_dim, 1, 1),
                    &mut [
                        arg(&mut p_out_ptr),
                        arg(&mut p_max_ptr),
                        arg(&mut p_sum_ptr),
                        arg(&mut o_ptr),
                        arg(&mut om_ptr),
                        arg(&mut os_ptr),
                        arg(&mut total_h_i),
                        arg(&mut hd),
                        arg(&mut split_k_i),
                    ],
                );
            }
            let split_grid = crate::HipDim3::new(split_k as u32, nh as u32, seq_len as u32);
            let split_block = crate::HipDim3::new(128, 1, 1);
            dev.launch_compute_kernel(
                "grim_qkv_attention_dev_q81_splitk",
                split_grid,
                split_block,
                &mut [
                    arg(&mut q_ptr),
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut tot_ptr),
                    arg(&mut steps_i),
                    arg(&mut isd),
                    arg(&mut wl),
                    arg(&mut sc),
                    arg(&mut asl),
                    arg(&mut ha),
                    arg(&mut slot_stride_i),
                    arg(&mut cap_rows_i),
                    arg(&mut split_k_i),
                ],
            )?;
            let mut total_h_i = total_h as i32;
            let comb_grid = crate::HipDim3::new(total_h as u32, 1, 1);
            let comb_block = crate::HipDim3::new(hd as u32, 1, 1);
            return dev.launch_compute_kernel(
                "grim_qkv_attention_splitk_combine",
                comb_grid,
                comb_block,
                &mut [
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut o_ptr),
                    arg(&mut om_ptr),
                    arg(&mut os_ptr),
                    arg(&mut total_h_i),
                    arg(&mut hd),
                    arg(&mut split_k_i),
                ],
            );
        }
    }
    let grid_dim = crate::HipDim3::new(sl as u32, nh as u32, batch.max(1) as u32);
    let block_dim = crate::HipDim3::new(128, 1, 1);
    dev.launch_compute_kernel(
        KERNEL,
        grid_dim,
        block_dim,
        &mut [
            arg(&mut q_ptr),
            arg(&mut k_ptr),
            arg(&mut v_ptr),
            arg(&mut o_ptr),
            arg(&mut om_ptr),
            arg(&mut os_ptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut sc),
            arg(&mut opptr),
            arg(&mut od),
            arg(&mut fo),
            arg(&mut asl),
            arg(&mut ha),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut cap_rows_i),
        ],
    )
}

/// Graph launcher for `grim_qkv_attention_dev_whitecrow`. Same contract as
/// [`launch_qkv_attention_dev_batch_i4`] minus the scale sidecar (WhiteCrow's
/// scale lives inside each 67-byte block) plus a head_dim % 128 check.
/// `arena_slot_stride` is in BYTES (one slot's row-major block region).
pub fn launch_qkv_attention_dev_batch_whitecrow(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    out: &dyn BackendStorage,
    out_max: &dyn BackendStorage,
    out_sum: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut cap_rows_i = ring.cap_rows;
    const KERNEL: &str = "grim_qkv_attention_dev_whitecrow";
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    if head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "{KERNEL}: head_dim {head_dim} exceeds kernel cap of 256"
        )));
    }
    if head_dim % 128 != 0 {
        return Err(crate::Error::Backend(format!(
            "{KERNEL}: head_dim {head_dim} must be a multiple of 128 \
             (WhiteCrow groups are 128 values)"
        )));
    }
    let q_s = q
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| crate::Error::Backend(format!("{KERNEL}: q must be RocmStorage")))?;
    for (buf, what) in [(k_arena, "k_arena"), (v_arena, "v_arena")] {
        let r = buf.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!("{KERNEL}: {what} must be RocmStorage"))
        })?;
        if r.dtype.arith != ArithType::U8 {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} must be U8, got {:?}",
                r.dtype.arith
            )));
        }
        if !r.device_ptr_is_valid() {
            return Err(crate::Error::Backend(format!(
                "{KERNEL}: {what} lacks a valid device pointer"
            )));
        }
    }
    fn dc<'a>(
        b: &'a dyn BackendStorage,
        what: &'static str,
    ) -> Result<&'a RocmStorage, crate::Error> {
        b.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            crate::Error::Backend(format!(
                "grim_qkv_attention_dev_whitecrow: {what} must be RocmStorage"
            ))
        })
    }
    let out_s = dc(out, "out")?;
    let om_s = dc(out_max, "out_max")?;
    let os_s = dc(out_sum, "out_sum")?;
    let total_s = dc(total_dev, "total_dev")?;
    let oproj_s = dc(o_proj_w, "o_proj_w")?;
    let alibi_s = dc(alibi_slopes, "alibi_slopes")?;
    let kq = dc(k_arena, "k_arena")?;
    let vq = dc(v_arena, "v_arena")?;
    let mut q_ptr = q_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("q has no ptr".into()))?;
    let mut k_ptr = kq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("k_arena has no ptr".into()))?;
    let mut v_ptr = vq
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("v_arena has no ptr".into()))?;
    let mut o_ptr = out_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out has no ptr".into()))?;
    let mut om_ptr = om_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_max has no ptr".into()))?;
    let mut os_ptr = os_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("out_sum has no ptr".into()))?;
    let mut tot_ptr = total_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("total_dev has no ptr".into()))?;
    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut steps_i = steps as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut sc = softcap;
    let mut od = o_dim as i32;
    let mut fo = fuse_o as i32;
    let mut asl = alibi_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("alibi_slopes has no ptr".into()))?;
    let mut ha = has_alibi as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = i32::try_from(arena_slot_stride).map_err(|_| {
        crate::Error::Backend(format!("{KERNEL}: arena_slot_stride exceeds i32::MAX"))
    })?;
    let mut opptr = oproj_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("o_proj_w has no ptr".into()))?;
    let q81_splitk_enabled = crate::device::compute::small_m_policy::attn_splitk(
        crate::device::compute::small_m_policy::SplitkArm::Q81,
    );
    if seq_len >= 1 && seq_len <= 3 && batch <= 1 && fuse_o == 0 && q81_splitk_enabled {
        // Unified 64: measured 2.3-3x faster than 8 (32k-131k KV).
        // GRIM_QSA_SPLITK overrides it (clamped to the scratch capacity).
        let split_k: usize = crate::device::compute::small_m_policy::qsa_splitk(64);
        let total_h = (seq_len as usize) * (num_heads as usize);
        let scratch_ptrs = get_or_alloc_splitk_scratch(dev, num_heads, head_dim)?;
        if let Some((mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr)) = scratch_ptrs {
            let mut split_k_i = split_k as i32;
            let split_grid = crate::HipDim3::new(split_k as u32, nh as u32, seq_len as u32);
            let split_block = crate::HipDim3::new(128, 1, 1);
            dev.launch_compute_kernel(
                "grim_qkv_attention_dev_q81_splitk",
                split_grid,
                split_block,
                &mut [
                    arg(&mut q_ptr),
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut tot_ptr),
                    arg(&mut steps_i),
                    arg(&mut isd),
                    arg(&mut wl),
                    arg(&mut sc),
                    arg(&mut asl),
                    arg(&mut ha),
                    arg(&mut slot_stride_i),
                    arg(&mut cap_rows_i),
                    arg(&mut split_k_i),
                ],
            )?;
            let mut total_h_i = total_h as i32;
            let comb_grid = crate::HipDim3::new(total_h as u32, 1, 1);
            let comb_block = crate::HipDim3::new(hd as u32, 1, 1);
            return dev.launch_compute_kernel(
                "grim_qkv_attention_splitk_combine",
                comb_grid,
                comb_block,
                &mut [
                    arg(&mut p_out_ptr),
                    arg(&mut p_max_ptr),
                    arg(&mut p_sum_ptr),
                    arg(&mut o_ptr),
                    arg(&mut om_ptr),
                    arg(&mut os_ptr),
                    arg(&mut total_h_i),
                    arg(&mut hd),
                    arg(&mut split_k_i),
                ],
            );
        }
    }
    let grid_dim = crate::HipDim3::new(sl as u32, nh as u32, batch.max(1) as u32);
    let block_dim = crate::HipDim3::new(128, 1, 1);
    dev.launch_compute_kernel(
        KERNEL,
        grid_dim,
        block_dim,
        &mut [
            // Argument order MUST match `grim_qkv_attention_dev_whitecrow`'s
            // parameter list exactly (see the past-fault note on the i4
            // launcher above: a reordered pointer shifts every later arg).
            arg(&mut q_ptr),
            arg(&mut k_ptr),
            arg(&mut v_ptr),
            arg(&mut o_ptr),
            arg(&mut om_ptr),
            arg(&mut os_ptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut sc),
            arg(&mut opptr),
            arg(&mut od),
            arg(&mut fo),
            arg(&mut asl),
            arg(&mut ha),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut cap_rows_i),
        ],
    )
}

/// Graph-capturable token-parallel split of [`launch_qkv_attention_dev_batch_whitecrow`].
///
/// Two launches, both with FIXED grids (capture-safe):
///   1. `grim_qkv_attention_dev_whitecrow_split` — grid (seq_len, num_heads,
///      batch*max_chunks). Each block computes an online-softmax partial over
///      its token chunk and publishes pm/pl/po. Dead chunks (beyond the
///      device-derived live range) publish l=0, and every partial slot is
///      rewritten every launch — the scratch is never zeroed between replays.
///   2. `grim_qkv_attention_dev_whitecrow_merge` — grid (seq_len, num_heads,
///      batch). Derives the same live chunk count on device, LSE-combines,
///      normalizes, and runs the serial kernel's exact out/fuse_o tail.
///
/// The live chunk count is derived from `total_dev[slot] + steps` and the
/// ring cap inside BOTH kernels, so a captured pair tracks growing contexts
/// with no recapture. `max_chunks` must be >= ceil(cap_rows-or-max_ctx /
/// chunk_len) — the launcher derives it from the ring cap (or max_ctx when
/// uncapped) and errors if the caller's scratch is too small.
///
/// Unlike the serial launcher, `out_max`/`out_sum` are NOT written (the
/// serial dev WhiteCrow kernel never writes them either; the scratch the
/// caller passes is accepted for signature symmetry only).
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_attention_dev_batch_whitecrow_split(
    dev: &crate::RocmDevice,
    q: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    partial_m: &dyn BackendStorage,
    partial_l: &dyn BackendStorage,
    partial_o: &dyn BackendStorage,
    out: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    steps: u32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    o_proj_w: &dyn BackendStorage,
    o_dim: u32,
    fuse_o: u32,
    alibi_slopes: &dyn BackendStorage,
    has_alibi: u32,
    batch: usize,
    arena_slot_stride: usize,
    ring: KvRingPolicy,
    chunk_len: u32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    const SPLIT: &str = "grim_qkv_attention_dev_whitecrow_split";
    const MERGE: &str = "grim_qkv_attention_dev_whitecrow_merge";
    use crate::memory::storage::RocmStorage;
    use grim_tensor::dtype::ArithType;
    if head_dim > 256 {
        return Err(crate::Error::Backend(format!(
            "{SPLIT}: head_dim {head_dim} exceeds kernel cap of 256"
        )));
    }
    if head_dim % 128 != 0 {
        return Err(crate::Error::Backend(format!(
            "{SPLIT}: head_dim {head_dim} must be a multiple of 128 \
             (WhiteCrow groups are 128 values)"
        )));
    }
    if chunk_len == 0 {
        return Err(crate::Error::Backend(format!(
            "{SPLIT}: chunk_len must be > 0"
        )));
    }
    let live_bound: usize = if ring.cap_rows > 0 {
        ring.cap_rows.max(1) as usize
    } else {
        // Uncapped: the arena holds max_ctx rows; derive the bound from the
        // slot stride the caller passes (bytes -> rows).
        let bytes_per_row = (num_kv_heads * (head_dim / 128) * 67) as usize;
        (arena_slot_stride / bytes_per_row.max(1)).max(1)
    };
    let max_chunks = live_bound.div_ceil(chunk_len as usize).max(1);

    let ptr = |b: &dyn BackendStorage, what: &str| -> Result<u64, crate::Error> {
        b.as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| crate::Error::Backend(format!("{SPLIT}: {what} must be RocmStorage")))?
            .device_ptr
            .ok_or_else(|| crate::Error::Backend(format!("{SPLIT}: {what} has no device ptr")))
    };
    for (buf, what) in [(k_arena, "k_arena"), (v_arena, "v_arena")] {
        let r = buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| crate::Error::Backend(format!("{SPLIT}: {what} must be RocmStorage")))?;
        if r.dtype.arith != ArithType::U8 {
            return Err(crate::Error::Backend(format!(
                "{SPLIT}: {what} must be U8, got {:?}",
                r.dtype.arith
            )));
        }
    }
    let mut q_ptr = ptr(q, "q")?;
    let mut k_ptr = ptr(k_arena, "k_arena")?;
    let mut v_ptr = ptr(v_arena, "v_arena")?;
    let mut pm_ptr = ptr(partial_m, "partial_m")?;
    let mut pl_ptr = ptr(partial_l, "partial_l")?;
    let mut po_ptr = ptr(partial_o, "partial_o")?;
    let mut o_ptr = ptr(out, "out")?;
    let mut tot_ptr = ptr(total_dev, "total_dev")?;
    let mut opptr = ptr(o_proj_w, "o_proj_w")?;
    let mut asl = ptr(alibi_slopes, "alibi_slopes")?;

    // Scratch capacity check: pm/pl are [batch*max_chunks*seq_len*num_heads],
    // po adds head_dim. The shapes are opaque here (1-D scratch), so the
    // element count is checked against the worst case the pair will index.
    let need_pm = batch * max_chunks * seq_len as usize * num_heads as usize;
    for (buf, what, need) in [
        (partial_m, "partial_m", need_pm),
        (partial_l, "partial_l", need_pm),
        (partial_o, "partial_o", need_pm * head_dim as usize),
    ] {
        let r = buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| crate::Error::Backend(format!("{SPLIT}: {what} must be RocmStorage")))?;
        let elems = r.shape().dims().iter().product::<usize>().max(1);
        if elems < need {
            return Err(crate::Error::Backend(format!(
                "{SPLIT}: {what} too small: need {need} elems (batch={batch} max_chunks={max_chunks} \
                 seq_len={seq_len} nh={num_heads} hd={head_dim}), have {elems}"
            )));
        }
    }

    let mut nh = num_heads as i32;
    let mut nkv = num_kv_heads as i32;
    let mut hd = head_dim as i32;
    let mut sl = seq_len as i32;
    let mut steps_i = steps as i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut sc = softcap;
    let mut od = o_dim as i32;
    let mut fo = fuse_o as i32;
    let mut ha = has_alibi as i32;
    let mut batch_i = batch.max(1) as i32;
    let mut slot_stride_i = i32::try_from(arena_slot_stride).map_err(|_| {
        crate::Error::Backend(format!("{SPLIT}: arena_slot_stride exceeds i32::MAX"))
    })?;
    let mut cap_rows_i = ring.cap_rows;
    let mut cl = chunk_len as i32;
    let mut mc = max_chunks as i32;

    // Argument order MUST match `grim_qkv_attention_dev_whitecrow_split`'s
    // parameter list exactly.
    dev.launch_compute_kernel(
        SPLIT,
        crate::HipDim3::new(sl as u32, nh as u32, (batch.max(1) * max_chunks) as u32),
        crate::HipDim3::new(128, 1, 1),
        &mut [
            arg(&mut q_ptr),
            arg(&mut k_ptr),
            arg(&mut v_ptr),
            arg(&mut pm_ptr),
            arg(&mut pl_ptr),
            arg(&mut po_ptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut sc),
            arg(&mut asl),
            arg(&mut ha),
            arg(&mut batch_i),
            arg(&mut slot_stride_i),
            arg(&mut cap_rows_i),
            arg(&mut cl),
            arg(&mut mc),
        ],
    )?;

    // Argument order MUST match `grim_qkv_attention_dev_whitecrow_merge`'s
    // parameter list exactly.
    dev.launch_compute_kernel(
        MERGE,
        crate::HipDim3::new(sl as u32, nh as u32, batch.max(1) as u32),
        crate::HipDim3::new(128, 1, 1),
        &mut [
            arg(&mut pm_ptr),
            arg(&mut pl_ptr),
            arg(&mut po_ptr),
            arg(&mut o_ptr),
            arg(&mut nh),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut opptr),
            arg(&mut od),
            arg(&mut fo),
            arg(&mut batch_i),
            arg(&mut cap_rows_i),
            arg(&mut cl),
            arg(&mut mc),
        ],
    )
}

/// Item 3 launcher: `grim_bump_i32`. Increments `*past_dev += steps`. Single
/// thread; the mutable `past_dev` pointer is a graph input so each replay bumps
/// the live counter.
pub fn launch_bump_i32(
    dev: &crate::RocmDevice,
    past_dev: &dyn BackendStorage,
    steps: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    launch_bump_i32_slots(dev, past_dev, steps, 1)
}

/// P3: bump one i32 per batch slot. Grid (batch,1,1), thread b bumps
/// `past_dev[b] += steps`. batch=1 matches the legacy single-thread kernel.
pub fn launch_bump_i32_slots(
    dev: &crate::RocmDevice,
    past_dev: &dyn BackendStorage,
    steps: usize,
    batch: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let past_s = past_dev
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("bump_i32: past_dev must be RocmStorage".into()))?;
    let mut past_ptr = past_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("bump_i32: past_dev has no device ptr".into()))?;
    let mut steps_i = steps as i32;
    let b = batch.max(1) as u32;
    dev.launch_compute_kernel(
        "grim_bump_i32",
        crate::HipDim3::new(b, 1, 1),
        crate::HipDim3::new(1, 1, 1),
        &mut [arg(&mut past_ptr), arg(&mut steps_i)],
    )
}

/// `grim_bump_i32` with a signed delta (negative decrements). Stream-ordered
/// like [`launch_bump_i32_slots`], so a caller can temporarily restore a
/// pre-append device length around an attention launch and re-apply the bump
/// afterwards without any host<->device synchronization.
pub fn launch_bump_i32_slots_signed(
    dev: &crate::RocmDevice,
    past_dev: &dyn BackendStorage,
    delta: i32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let past_s = past_dev
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("bump_i32: past_dev must be RocmStorage".into()))?;
    let mut past_ptr = past_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("bump_i32: past_dev has no device ptr".into()))?;
    let mut steps_i = delta;
    dev.launch_compute_kernel(
        "grim_bump_i32",
        crate::HipDim3::new(1, 1, 1),
        crate::HipDim3::new(1, 1, 1),
        &mut [arg(&mut past_ptr), arg(&mut steps_i)],
    )
}

/// D1: clamp a layer's KV total to the ring capacity (identity when
/// `cap_rows <= 0`). Captured node — launched right after the per-layer bump
/// so the absolute row sequence matches the eager path's post-compaction
/// `current_pos`.
pub fn launch_clamp_layer_total(
    dev: &crate::RocmDevice,
    total_dev: &dyn BackendStorage,
    cap_rows: i32,
    batch: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    if cap_rows <= 0 {
        return Ok(std::ptr::null_mut());
    }
    let tot_s = total_dev
        .as_any()
        .downcast_ref::<crate::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("clamp_total: not RocmStorage".into()))?;
    let mut tp = tot_s
        .device_ptr_u64()
        .ok_or_else(|| crate::Error::Backend("clamp_total: no ptr".into()))?;
    let mut cap = cap_rows;
    let grid = crate::HipDim3::new(batch.max(1) as u32, 1, 1);
    let block = crate::HipDim3::new(1, 1, 1);
    dev.launch_compute_kernel(
        "grim_kv_clamp_total",
        grid,
        block,
        &mut [crate::arg(&mut tp), crate::arg(&mut cap)],
    )
}

/// T2.1: one launch that advances the shared rope position and this layer's
/// KV total, then clamps the total to the ring capacity (`cap_rows <= 0` is
/// the identity). Replaces the bump/bump/clamp triple with a single node.
pub fn launch_advance_pos_kv(
    dev: &crate::RocmDevice,
    pos_dev: &dyn BackendStorage,
    total_dev: &dyn BackendStorage,
    steps: usize,
    cap_rows: i32,
    batch: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let pos_s = pos_dev
        .as_any()
        .downcast_ref::<crate::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("advance_pos_kv: pos_dev not RocmStorage".into()))?;
    let mut pp = pos_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("advance_pos_kv: pos_dev has no device ptr".into()))?;
    let tot_s = total_dev
        .as_any()
        .downcast_ref::<crate::RocmStorage>()
        .ok_or_else(|| crate::Error::Backend("advance_pos_kv: total not RocmStorage".into()))?;
    let mut tp = tot_s
        .device_ptr
        .ok_or_else(|| crate::Error::Backend("advance_pos_kv: total has no device ptr".into()))?;
    let mut steps_i = steps as i32;
    let mut cap = cap_rows;
    let b = batch.max(1) as u32;
    dev.launch_compute_kernel(
        "grim_advance_pos_kv",
        crate::HipDim3::new(b, 1, 1),
        crate::HipDim3::new(1, 1, 1),
        &mut [arg(&mut pp), arg(&mut tp), arg(&mut steps_i), arg(&mut cap)],
    )
}

/// T2.2: Q8_0 x Q8_1 dot4 GEMV writing the fused `Q|gate|K|V` projection into
/// its four destination buffers directly. `n_q` is the Q|gate segment width
/// (Q in its first half, gate in the second), `n_k` the K segment; the V
/// segment is the remaining `n - n_q - n_k` columns. `dst_row` offsets every
/// write by that many rows (per-row launches). The dot-product arithmetic is
/// the v2 GEMV's, so each element is bit-identical to the staged path's.
#[allow(clippy::too_many_arguments)]
pub fn launch_dot4_q80_q81_gemv_qkv4(
    dev: &crate::RocmDevice,
    act_q81: &crate::RocmStorage,
    weights_q80: &crate::RocmStorage,
    out_q: &crate::RocmStorage,
    out_gate: &crate::RocmStorage,
    out_k: &crate::RocmStorage,
    out_v: &crate::RocmStorage,
    m: usize,
    n: usize,
    k: usize,
    n_q: usize,
    n_k: usize,
    dst_row: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    if n_q == 0 || n_q % 2 != 0 || n_q + n_k > n {
        return Err(crate::Error::Backend(format!(
            "gemv_qkv4: bad geometry n={n} n_q={n_q} n_k={n_k}"
        )));
    }
    if k == 0 || k % 32 != 0 {
        return Err(crate::Error::Backend(format!(
            "gemv_qkv4: k must be a non-zero multiple of 32, got {k}"
        )));
    }
    let ptr = |s: &crate::RocmStorage, what: &str| -> Result<u64, crate::Error> {
        s.device_ptr
            .ok_or_else(|| crate::Error::Backend(format!("gemv_qkv4: {what} has no device ptr")))
    };
    let mut ap = ptr(act_q81, "act")?;
    let mut bp = ptr(weights_q80, "weights")?;
    let mut qp = ptr(out_q, "out_q")?;
    let mut gp = ptr(out_gate, "out_gate")?;
    let mut kp = ptr(out_k, "out_k")?;
    let mut vp = ptr(out_v, "out_v")?;
    let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
    let (mut nq, mut nk, mut dr) = (n_q as i32, n_k as i32, dst_row as i32);
    dev.launch_compute_kernel(
        "grim_dot4_q80_q81_gemv_qkv4",
        crate::HipDim3::new((n as u32).div_ceil(4), m as u32, 1),
        crate::HipDim3::new(32, 1, 1),
        &mut [
            arg(&mut ap),
            arg(&mut bp),
            arg(&mut qp),
            arg(&mut gp),
            arg(&mut kp),
            arg(&mut vp),
            arg(&mut mm),
            arg(&mut nn),
            arg(&mut kk),
            arg(&mut nq),
            arg(&mut nk),
            arg(&mut dr),
        ],
    )
}

/// ScytheRing head publish — fully on-device (no pinned staging, no H2D).
/// Writes a single u32 head counter to head_dev. Launched as grid
/// (1,1,1)/block (1,1,1): thread 0 writes the value. HIP-graph capturable.
/// `head_dev_ptr` is the raw device address of the head scalar.
pub fn launch_scythe_publish_head(
    dev: &crate::RocmDevice,
    head_dev_ptr: u64,
    head_value: u32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut hp = head_dev_ptr;
    let mut hv = head_value;
    let handle = dev.launch_compute_kernel(
        "grim_scythe_publish_head",
        crate::HipDim3::new(1, 1, 1),
        crate::HipDim3::new(1, 1, 1),
        &mut [arg(&mut hp), arg(&mut hv)],
    )?;
    crate::device::helpers::check_hip("scythe_publish_head: sync", unsafe {
        crate::hipStreamSynchronize(dev.active_stream())
    })?;
    Ok(handle)
}

/// Publish the ring's head counter WITHOUT a host synchronisation.
///
/// The synchronising variant ([`launch_scythe_publish_head`]) ends with
/// `hipStreamSynchronize`, which makes every enqueue a HOST-visible
/// synchronisation — the opposite of what a ring is for: the ring exists so a
/// step costs ONE launch instead of one per node, and a host sync per node
/// gives that back.
///
/// The publish does not need it. The kernel's store reaches L2 (global stores
/// are not cached in L1 on RDNA) and the kernel's completion makes it visible
/// device-wide; the wave reads the counter with a device-scope atomic, which
/// reads L2. The cross-stream case — the wave parked on the ring's own
/// stream while the publish runs on the caller's — is exactly what
/// `resident_wave_drains_a_node_enqueued_after_it_parked` gates: a node
/// enqueued AFTER the wave parked is still drained, which it cannot be unless
/// the publish reached the wave's stream.
pub fn launch_scythe_publish_head_async(
    dev: &crate::RocmDevice,
    head_dev_ptr: u64,
    head_value: u32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let mut hp = head_dev_ptr;
    let mut hv = head_value;
    dev.launch_compute_kernel(
        "grim_scythe_publish_head",
        crate::HipDim3::new(1, 1, 1),
        crate::HipDim3::new(1, 1, 1),
        &mut [arg(&mut hp), arg(&mut hv)],
    )
}

/// ScytheRing descriptor write — fully on-device (no host pack, no H2D).
/// Writes one 64-byte task descriptor into ring slot `slot_idx`. Launched as
/// grid (1,1,1)/block (1,1,1): thread 0 packs the fields. This is HIP-graph
/// capturable, unlike the legacy pinned-staging + H2D path.
pub fn launch_scythe_write_slot(
    dev: &crate::RocmDevice,
    slots_base: &dyn BackendStorage,
    slot_idx: usize,
    opcode: u32,
    m: u32,
    n: u32,
    k: u32,
    input_ptr: u64,
    weight_ptr: u64,
    output_ptr: u64,
    peer_ptr: u64,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let slots_s = slots_base
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("scythe_write_slot: slots must be RocmStorage".into())
        })?;
    let mut base_ptr = slots_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("scythe_write_slot: slots have no device ptr".into())
    })?;
    let mut slot = slot_idx as u32;
    let mut op = opcode;
    let mut mi = m;
    let mut nn = n;
    let mut kk = k;
    let mut inp = input_ptr;
    let mut wep = weight_ptr;
    let mut outp = output_ptr;
    let mut pep = peer_ptr;
    dev.launch_compute_kernel(
        "grim_scythe_write_slot",
        crate::HipDim3::new(1, 1, 1),
        crate::HipDim3::new(1, 1, 1),
        &mut [
            arg(&mut base_ptr),
            arg(&mut slot),
            arg(&mut op),
            arg(&mut mi),
            arg(&mut nn),
            arg(&mut kk),
            arg(&mut inp),
            arg(&mut wep),
            arg(&mut outp),
            arg(&mut pep),
        ],
    )
}

/// Dynamic MoE on-device enqueue launcher. Binds the MoETaskDescriptor and pushes into ScytheRing
/// fully on-device (HIP-graph capturable, zero host round-trips).
#[allow(clippy::too_many_arguments)]
pub fn launch_scythe_enqueue_dynamic_moe(
    dev: &crate::RocmDevice,
    slots_base: &dyn BackendStorage,
    capacity: u32,
    head_dev_ptr: u64,
    desc_staging_ptr: u64,
    hidden: u32,
    inter: u32,
    num_tokens: u32,
    block_size: u32,
    num_experts: u32,
    top_k: u32,
    quant_mode: u32,
    routed_scaling_factor: f32,
    gate_w_ptr: u64,
    up_w_ptr: u64,
    down_w_ptr: u64,
    token_ids_ptr: u64,
    expert_ids_ptr: u64,
    weights_ptr: u64,
    input_ptr: u64,
    output_ptr: u64,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    let slots_s = slots_base
        .as_any()
        .downcast_ref::<crate::memory::storage::RocmStorage>()
        .ok_or_else(|| {
            crate::Error::Backend("scythe_enqueue_dynamic_moe: slots must be RocmStorage".into())
        })?;
    let mut base_ptr = slots_s.device_ptr.ok_or_else(|| {
        crate::Error::Backend("scythe_enqueue_dynamic_moe: slots have no device ptr".into())
    })?;
    let mut cap = capacity;
    let mut hp = head_dev_ptr;
    let mut dsp = desc_staging_ptr;
    let mut h = hidden;
    let mut it = inter;
    let mut nt = num_tokens;
    let mut bs = block_size;
    let mut ne = num_experts;
    let mut tk = top_k;
    let mut qm = quant_mode;
    let mut rsf = routed_scaling_factor;
    let mut gw = gate_w_ptr;
    let mut uw = up_w_ptr;
    let mut dw = down_w_ptr;
    let mut ti = token_ids_ptr;
    let mut ei = expert_ids_ptr;
    let mut w = weights_ptr;
    let mut inp = input_ptr;
    let mut outp = output_ptr;

    crate::device::routing::moe_arm::note_arm(
        crate::device::routing::moe_arm::Launcher::ScytheEnqueueDynamicMoe,
        crate::device::routing::moe_arm::Arm::ScytheDynamicMoe,
        crate::device::routing::moe_arm::fmt::UNSPECIFIED,
        num_tokens as usize,
    );
    dev.launch_compute_kernel(
        "grim_scythe_enqueue_dynamic_moe",
        crate::HipDim3::new(1, 1, 1),
        crate::HipDim3::new(1, 1, 1),
        &mut [
            arg(&mut base_ptr),
            arg(&mut cap),
            arg(&mut hp),
            arg(&mut dsp),
            arg(&mut h),
            arg(&mut it),
            arg(&mut nt),
            arg(&mut bs),
            arg(&mut ne),
            arg(&mut tk),
            arg(&mut qm),
            arg(&mut rsf),
            arg(&mut gw),
            arg(&mut uw),
            arg(&mut dw),
            arg(&mut ti),
            arg(&mut ei),
            arg(&mut w),
            arg(&mut inp),
            arg(&mut outp),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::dtype::{ArithType, DType, Storage};
    use grim_tensor::{AttentionOps, CoreTensorOps, MemoryOps, Shape};

    /// WS-0: the explicit-format spelling table is the single source of truth.
    /// Every alias must resolve, and an unknown value must NOT silently become
    /// a valid format (it is `None`; callers warn and fall back).
    #[test]
    fn kv_arena_env_aliases_resolve() {
        use KvArenaFormat::*;
        for (s, want) in [
            ("f32", F32),
            ("f16", F16),
            ("int8", Int8),
            ("i8", Int8),
            ("q8", Int8),
            ("int4", Int4),
            ("i4", Int4),
            ("q4", Int4),
        ] {
            assert_eq!(parse_kv_arena_env(s), Some(want), "GRIM_KV_ARENA={s}");
        }
        assert_eq!(parse_kv_arena_env("bogus"), None);
        // Spellings are case-sensitive; an uppercase value is a typo, not f16.
        assert_eq!(parse_kv_arena_env("F16"), None);
        // WS-3A: the asymmetric format resolves as a first-class selector and,
        // as of the K2V4 kernels landing, reports itself implemented.
        assert_eq!(parse_kv_arena_env("int2v4"), Some(KvArenaFormat::Int2V4));
        assert_eq!(parse_kv_arena_env("k2v4"), Some(KvArenaFormat::Int2V4));
        // K8V4 asymmetric (q8_1 K + q4_1 V): every spelling, including the
        // strata `int8v4` alias, resolves to the same first-class format.
        assert_eq!(parse_kv_arena_env("k8v4"), Some(KvArenaFormat::K8V4));
        assert_eq!(parse_kv_arena_env("q8v4"), Some(KvArenaFormat::K8V4));
        assert_eq!(parse_kv_arena_env("int8v4"), Some(KvArenaFormat::K8V4));
        assert!(KvArenaFormat::Int2V4.has_device_kernels());
        for f in [
            KvArenaFormat::F32,
            KvArenaFormat::F16,
            KvArenaFormat::Int8,
            KvArenaFormat::Int4,
        ] {
            assert!(f.has_device_kernels(), "{f:?} should have device kernels");
        }
        // Density: 2-bit K + 4-bit V averages 0.375 B/elem, half of int4's.
        assert!((KvArenaFormat::Int2V4.bytes_per_elem() - 0.375).abs() < 1e-6);
    }

    /// WS-0: the legacy f16 flag and the arena resolver must not drift. The
    /// backend resolver's only two inputs are these strings, so pinning the
    /// pure core pins the public `kv_arena_format`/`kv_f16_enabled` pair.
    #[test]
    fn kv_arena_resolver_is_consistent_with_f16_flag() {
        use KvArenaFormat::*;
        // Unset arena -> driven by the legacy flag, defaulting to Q8_1 on ROCm.
        assert_eq!(resolve_kv_arena_format(None, None), Kv4);
        assert_eq!(resolve_kv_arena_format(None, Some("1")), F16);
        assert_eq!(resolve_kv_arena_format(None, Some("off")), Kv4);
        // Explicit arena wins over the flag, in every spelling.
        assert_eq!(resolve_kv_arena_format(Some("f32"), Some("1")), F32);
        assert_eq!(resolve_kv_arena_format(Some("int8"), Some("1")), Int8);
        assert_eq!(resolve_kv_arena_format(Some("int4"), Some("0")), Int4);
        // Unrecognized explicit value falls back to Q8_1 (with a warning).
        assert_eq!(resolve_kv_arena_format(Some("q7"), None), Kv4);
    }

    /// The f16 flag's disabled spellings are ONE set, not two — this is the
    /// drift that let `GRIM_F16_KV=off` mean f16 to the backend and f32 to the
    /// model before WS-0.
    #[test]
    fn f16_kv_flag_disabled_spellings() {
        for s in ["0", "false", "FALSE", "off", "no", " off "] {
            assert!(
                !parse_f16_kv_env(Some(s)),
                "GRIM_F16_KV={s:?} should disable"
            );
        }
        for s in ["1", "true", "yes", "on", "garbage"] {
            assert!(parse_f16_kv_env(Some(s)), "GRIM_F16_KV={s:?} should enable");
        }
        assert!(!parse_f16_kv_env(None), "unset must not enable f16");
    }

    /// WS-0: for an explicit value the two senses of the flag are exact
    /// complements, so a f16-default model and the f32-default backend can
    /// never disagree about what a spelling means. UNSET is where the two
    /// defaults legitimately differ (backend reads it as f32, a f16-default
    /// model as f16), and there BOTH parsers report false.
    #[test]
    fn f16_kv_flag_senses_are_complements() {
        for v in [
            "0", "false", "off", "no", "1", "true", "yes", "garbage", " off ",
        ] {
            assert_eq!(
                parse_f16_kv_env(Some(v)),
                !f16_kv_explicitly_disabled(Some(v)),
                "GRIM_F16_KV={v:?}"
            );
        }
        assert!(!parse_f16_kv_env(None));
        assert!(!f16_kv_explicitly_disabled(None));
    }

    #[test]
    fn test_wmma_qkv_attention_source_contains_tensor_core_and_fallback() {
        assert!(KERNEL_SOURCE.contains("void grim_qkv_attention_wmma"));
        assert!(KERNEL_SOURCE.contains("void grim_qkv_attention_paged_quant"));
        // Scalar fused-attention fallback still present alongside the tile.
        assert!(KERNEL_SOURCE.contains("for (int dim = 0; dim < 256; ++dim)"));
    }

    /// Structural regression for the attention score path (WI-SB6 follow-up).
    /// History, in order: (1) fragments loaded from single-token vectors with `frag_qk.x[0]` as the score -.
    #[test]
    fn wmma_attention_source_rejects_vector_as_matrix_fragments() {
        // The original one-vector fragment loads and single-lane score read.
        assert!(
            !KERNEL_SOURCE.contains("load_matrix_sync(frag_q, q + q_offset"),
            "matrix_a fragment must not be loaded from a single query vector"
        );
        assert!(
            !KERNEL_SOURCE.contains("load_matrix_sync(frag_k, k_tensor + kv_offset"),
            "matrix_b fragment must not be loaded from a single KV vector"
        );
        assert!(
            !KERNEL_SOURCE.contains("frag_qk.x[0]"),
            "a single accumulator element is not the Q·K dot product"
        );
        // Fragment-based scoring must not return: on gfx1201 it produced an
        // all-zero accumulator instead of an error.
        assert!(
            !KERNEL_SOURCE.contains("load_matrix_sync(frag_"),
            "no fragment loads in the attention kernel"
        );
        // The corrected tiling invariants: full 16x16 score tile staged in
        // shared memory with causal/edge masking into the softmax.
        assert!(
            KERNEL_SOURCE.contains("s_scores[k][r] = acc"),
            "score tile must be filled from explicit dot products"
        );
        assert!(
            KERNEL_SOURCE.contains("-INFINITY"),
            "edge tiles must mask invalid rows/keys out of the softmax"
        );
    }

    // PASSED: 2026-08-20 on gfx1036 (ROCm)
    #[test]
    fn test_wmma_qkv_attention_gpu_parity() {
        if !crate::gpu_test_enabled() {
            return;
        }
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            return;
        };

        let seq_len = 2usize;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 16usize;
        let kv_seq_len = 4usize;

        let q_size = seq_len * num_heads * head_dim;
        let kv_size = kv_seq_len * num_kv_heads * head_dim;

        let q_data: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.1).sin()).collect();
        let k_data: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.15).cos()).collect();
        let v_data: Vec<f32> = (0..kv_size)
            .map(|i| ((i as f32) * 0.08).sin() + 0.5)
            .collect();

        let q_shape = Shape::new(vec![seq_len, num_heads, head_dim]);
        let k_shape = Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]);
        let v_shape = Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]);
        let out_shape = Shape::new(vec![seq_len, num_heads, head_dim]);

        let q_storage = dev.from_cpu(&q_data, &q_shape, DType::F32).unwrap();
        let k_storage = dev.from_cpu(&k_data, &k_shape, DType::F32).unwrap();
        let v_storage = dev.from_cpu(&v_data, &v_shape, DType::F32).unwrap();
        let mut out_wmma_storage = dev.alloc_storage(&out_shape, DType::F32).unwrap();

        // 1. Run WMMA fused QKV attention
        launch_qkv_attention_wmma(
            &dev,
            q_storage.as_ref(),
            k_storage.as_ref(),
            v_storage.as_ref(),
            out_wmma_storage.as_mut(),
            None,
            None,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
            seq_len as u32,
            kv_seq_len as u32,
            0,
            0,
        )
        .unwrap();
        dev.synchronize();

        // 2. Run standard fused QKV attention for baseline comparison
        let (out_ref_storage, handle) = dev
            .qkv_attention(
                q_storage.as_ref(),
                k_storage.as_ref(),
                v_storage.as_ref(),
                num_kv_heads,
                kv_seq_len,
                0,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let wmma_res = out_wmma_storage.to_cpu_vec_f32().unwrap();
        let ref_res = out_ref_storage.to_cpu_vec_f32().unwrap();

        // CPU ground truth (causal softmax + GQA key-head mapping) computed
        // independently of both device paths; see the assertions below.
        let inv_sqrt_d_test = 1.0f32 / (head_dim as f32).sqrt();
        let mut host_exp = vec![0f32; seq_len * num_heads * head_dim];
        for i in 0..seq_len {
            for hh in 0..num_heads {
                let kh = hh / (num_heads / num_kv_heads);
                let scores: Vec<f32> = (0..=i)
                    .map(|j| {
                        let mut s = 0f32;
                        for d in 0..head_dim {
                            s += q_data[(i * num_heads + hh) * head_dim + d]
                                * k_data[(j * num_kv_heads + kh) * head_dim + d];
                        }
                        s * inv_sqrt_d_test
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0f32;
                    for (j, e) in exps.iter().enumerate() {
                        acc += e * v_data[(j * num_kv_heads + kh) * head_dim + d];
                    }
                    host_exp[(i * num_heads + hh) * head_dim + d] = acc / sum;
                }
            }
        }
        // Host ground truth gates BOTH device paths independently: the tiled kernel and the scalar reference must
        // each match this CPU softmax, so a shared regression in one cannot hide behind the other.
        for (i, (w, h)) in wmma_res.iter().zip(&host_exp).enumerate() {
            assert!(
                (w - h).abs() < 1e-4,
                "tiled kernel diverges from host truth at {i}: {w} vs {h}"
            );
        }
        for (i, (r, h)) in ref_res.iter().zip(&host_exp).enumerate() {
            assert!(
                (r - h).abs() < 1e-4,
                "scalar reference diverges from host truth at {i}: {r} vs {h}"
            );
        }

        assert_eq!(wmma_res.len(), ref_res.len());
        for i in 0..wmma_res.len() {
            assert!(
                (wmma_res[i] - ref_res[i]).abs() < 1e-4,
                "Mismatch at index {i}: wmma={}, ref={}",
                wmma_res[i],
                ref_res[i]
            );
        }
    }

    /// Edge-tile companion to `test_wmma_qkv_attention_gpu_parity`: head_dim leaves a scalar tail (48 % 16), seq_len spans two 16-row query tiles, and a nonzero cache_offset shifts the causal horizon.
    /// PASSED first on gfx1201 with the tiled rewrite (2026-08-23).
    #[test]
    fn test_wmma_qkv_attention_gpu_parity_untiled_shapes() {
        if !crate::gpu_test_enabled() {
            return;
        }
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            return;
        };

        let seq_len = 17usize;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 48usize;
        let kv_seq_len = 35usize;
        let cache_offset = 3u32;

        let q_size = seq_len * num_heads * head_dim;
        let kv_size = kv_seq_len * num_kv_heads * head_dim;

        let q_data: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.037).sin()).collect();
        let k_data: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.041).cos()).collect();
        let v_data: Vec<f32> = (0..kv_size)
            .map(|i| ((i as f32) * 0.029).sin() + 0.5)
            .collect();

        let q_shape = Shape::new(vec![seq_len, num_heads, head_dim]);
        let k_shape = Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]);
        let v_shape = Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]);
        let out_shape = Shape::new(vec![seq_len, num_heads, head_dim]);

        let q_storage = dev.from_cpu(&q_data, &q_shape, DType::F32).unwrap();
        let k_storage = dev.from_cpu(&k_data, &k_shape, DType::F32).unwrap();
        let v_storage = dev.from_cpu(&v_data, &v_shape, DType::F32).unwrap();
        let mut out_wmma_storage = dev.alloc_storage(&out_shape, DType::F32).unwrap();

        launch_qkv_attention_wmma(
            &dev,
            q_storage.as_ref(),
            k_storage.as_ref(),
            v_storage.as_ref(),
            out_wmma_storage.as_mut(),
            None,
            None,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
            seq_len as u32,
            kv_seq_len as u32,
            cache_offset,
            0,
        )
        .unwrap();
        dev.synchronize();

        let (out_ref_storage, handle) = dev
            .qkv_attention(
                q_storage.as_ref(),
                k_storage.as_ref(),
                v_storage.as_ref(),
                num_kv_heads,
                kv_seq_len,
                cache_offset,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let wmma_res = out_wmma_storage.to_cpu_vec_f32().unwrap();
        let ref_res = out_ref_storage.to_cpu_vec_f32().unwrap();
        assert_eq!(wmma_res.len(), ref_res.len());
        for i in 0..wmma_res.len() {
            assert!(
                (wmma_res[i] - ref_res[i]).abs() < 1e-4,
                "Mismatch at index {i}: wmma={}, ref={}",
                wmma_res[i],
                ref_res[i]
            );
        }
    }

    // PASSED: 2026-08-20 on gfx1036 (ROCm)
    #[test]
    fn test_paged_attention_quant_formats_gpu() {
        if !crate::gpu_test_enabled() {
            return;
        }
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            return;
        };

        let batch = 1u32;
        let num_heads = 2u32;
        let num_kv_heads = 2u32;
        let head_dim = 16u32;
        let page_size = 4u32;
        let max_blocks = 2u32;
        let kv_seq_len = 4u32;

        let q_data = vec![1.0f32; (batch * num_heads * head_dim) as usize];
        let q_shape = Shape::new(vec![batch as usize, num_heads as usize, head_dim as usize]);
        let q_storage = dev.from_cpu(&q_data, &q_shape, DType::F32).unwrap();

        let block_tables_data = [
            BlockTableEntry {
                block_id: 0,
                page_size,
            },
            BlockTableEntry {
                block_id: 1,
                page_size,
            },
        ];
        let bt_bytes: Vec<u8> = block_tables_data
            .iter()
            .flat_map(|b| {
                let mut v = Vec::new();
                v.extend_from_slice(&b.block_id.to_ne_bytes());
                v.extend_from_slice(&b.page_size.to_ne_bytes());
                v
            })
            .collect();
        let bt_storage = dev
            .from_cpu_bytes(
                &bt_bytes,
                &Shape::new(vec![block_tables_data.len() * 8]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();

        let total_page_elems = (max_blocks * page_size * num_kv_heads * head_dim) as usize;
        let k_bytes = vec![2u8; total_page_elems];
        let v_bytes = vec![3u8; total_page_elems];

        let k_storage = dev
            .from_cpu_bytes(
                &k_bytes,
                &Shape::new(vec![total_page_elems]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();
        let v_storage = dev
            .from_cpu_bytes(
                &v_bytes,
                &Shape::new(vec![total_page_elems]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();

        let out_shape = Shape::new(vec![batch as usize, num_heads as usize, head_dim as usize]);
        let mut out_storage = dev.alloc_storage(&out_shape, DType::F32).unwrap();

        // Verify across INT8, INT4 / W4A16, FP8, FP4, MXFP4, MXFP8, Nutcracker FP4
        for fmt in [
            KvCacheQuantFormat::Int8,
            KvCacheQuantFormat::Int4,
            KvCacheQuantFormat::Fp8E4M3,
            KvCacheQuantFormat::Fp8E5M2,
            KvCacheQuantFormat::Fp4E2M1,
            KvCacheQuantFormat::MxFp4,
            KvCacheQuantFormat::MxFp8,
            KvCacheQuantFormat::NvFp4,
            KvCacheQuantFormat::NutFp4,
        ] {
            launch_paged_attention_quant(
                &dev,
                q_storage.as_ref(),
                bt_storage.as_ref(),
                k_storage.as_ref(),
                v_storage.as_ref(),
                out_storage.as_mut(),
                batch,
                num_heads,
                num_kv_heads,
                head_dim,
                max_blocks,
                page_size,
                kv_seq_len,
                0,
                0,
                fmt,
                0.5f32,
                0.0f32,
                0.5f32,
                0.0f32,
            )
            .unwrap();
            dev.synchronize();

            let out_vec = out_storage.to_cpu_vec_f32().unwrap();
            assert_eq!(out_vec.len(), (batch * num_heads * head_dim) as usize);
            assert!(out_vec[0].is_finite());
        }
    }

    // ── Nutcracker / E2M1 decode guards ───────────────────────────────────

    /// The paged-KV FP4 arms must use the OCP E2M1 subnormal step of 0.5.
    /// This caught a real 2x error on codes 0x1/0x9 (they decoded as +/-0.25).
    #[test]
    fn e2m1_subnormal_step_is_half_not_quarter() {
        // No E2M1 arm may reintroduce the 0.25 step.
        assert!(
            !KERNEL_SOURCE.contains("* 0.25f"),
            "E2M1 subnormal step regressed to 0.25; OCP E2M1 uses 0.5"
        );
        // Pin the corrected step in each of the four 4-bit arms (Fp4E2M1,
        // MxFp4, NvFp4, NutFp4). The subnormal ternary head is the unambiguous
        // marker: the normalized branch also contains "* 0.5f" as a mantissa
        // addend, so a bare substring count double-counts each arm.
        let count = KERNEL_SOURCE.matches("? ((float)mant * 0.5f) :").count();
        assert_eq!(
            count, 4,
            "expected Fp4E2M1, MxFp4, NvFp4 and NutFp4 to use the 0.5 subnormal step"
        );
    }

    /// Every E2M1 decoder in grim must agree on the subnormal step.
    #[test]
    fn e2m1_decoders_agree_with_grim_quant() {
        for code in [0x1u8, 0x9] {
            assert_eq!(
                grim_quant::mxfp4_e2m1_to_f32(code, 127),
                if code & 0x8 != 0 { -0.5 } else { 0.5 },
                "grim-quant E2M1 subnormal step drifted for code {code:#04x}"
            );
        }
    }

    /// Nutcracker is a 4-bit element format, so it must tag as FP4 and not FP8.
    #[test]
    fn nutcracker_kv_tag_is_four_bit() {
        assert_eq!(KvCacheQuantFormat::NvFp4 as i32, 7);
        assert_eq!(KvCacheQuantFormat::NutFp4 as i32, 8);
        assert!(KvCacheQuantFormat::NutFp4 as i32 > KvCacheQuantFormat::NvFp4 as i32);
        // Distinct tag: reusing an existing one would silently decode as that
        // format, since the wire layout is byte-identical to NvFp4.
        let all = [
            KvCacheQuantFormat::Int8,
            KvCacheQuantFormat::Int4,
            KvCacheQuantFormat::Fp8E4M3,
            KvCacheQuantFormat::Fp8E5M2,
            KvCacheQuantFormat::Fp4E2M1,
            KvCacheQuantFormat::MxFp4,
            KvCacheQuantFormat::MxFp8,
            KvCacheQuantFormat::NvFp4,
            KvCacheQuantFormat::NutFp4,
        ];
        let mut seen = std::collections::BTreeSet::new();
        for f in all {
            assert!(
                seen.insert(f as i32),
                "duplicate KvCacheQuantFormat tag {f:?}"
            );
        }
    }

    /// The kernel's Nutcracker arm must keep matching the grim-quant reference.
    ///
    /// There is no GPU in this test path, so this is a two-part guard: the
    /// behavioural check pins the intended semantics against
    /// `grim_quant::nutcracker_e2m1_to_f32`, and the source assertions below
    /// pin the kernel text so the two cannot drift apart silently.
    #[test]
    fn nutcracker_kv_arm_matches_grim_quant_reference() {
        // Transcribe the kernel arm's index math verbatim and check it against
        // the reference decoder for every code x selector pair.
        for sel in 0..4u8 {
            for code in 0u8..16 {
                let scale_byte = (31u8 << 2) | sel; // exp = 31 -> scale 1.0
                let packed = nutcracker_pack_reference(scale_byte, code);

                let sub = 0i32;
                let in_sub = code as i32; // one value per idx, idx < 16
                let blk = &packed[(sub * 9) as usize..];
                let sel_k = blk[0] & 0x3;
                let blk_scale = (2.0f32).powi((blk[0] >> 2) as i32 - 31);
                let code_byte = blk[1 + (in_sub >> 1) as usize];
                let nibble = if in_sub & 1 != 0 {
                    code_byte >> 4
                } else {
                    code_byte & 0x0F
                };

                let kernel_val = if nibble & 0x7 == 0 {
                    let mag = if sel_k & 0x1 != 0 { 2.5f32 } else { 5.0f32 };
                    (if sel_k & 0x2 != 0 { -mag } else { mag }) * blk_scale
                } else {
                    let sign = (nibble >> 3) & 1;
                    let exp = (nibble >> 1) & 0x03;
                    let mant = nibble & 1;
                    let val = if exp == 0 {
                        mant as f32 * 0.5
                    } else {
                        (1.0 + mant as f32 * 0.5) * (2.0f32).powi(exp as i32 - 1)
                    };
                    (if sign != 0 { -val } else { val }) * blk_scale
                };

                assert_eq!(
                    kernel_val,
                    grim_quant::nutcracker_e2m1_to_f32(code, scale_byte),
                    "sel {sel} code {code:#04x} diverged between the KV kernel and grim-quant"
                );
            }
        }
    }

    /// Pin the kernel source literals so the arm cannot be edited in isolation.
    #[test]
    fn nutcracker_kv_arm_source_is_pinned() {
        assert!(KERNEL_SOURCE.contains("quant_format == 8"));
        // Reads its own scale: 9 bytes per 16 values.
        assert!(KERNEL_SOURCE.contains("const unsigned char* blk = data + sub * 9;"));
        // Selector steals the low 2 bits, bias 31, matching grim-quant.
        assert!(KERNEL_SOURCE.contains("int sel = blk[0] & 0x3;"));
        assert!(KERNEL_SOURCE.contains("ldexpf(1.0f, (int)(blk[0] >> 2) - 31)"));
        // Repurposed-zero test keys on the low 3 bits, never the sign.
        assert!(KERNEL_SOURCE.contains("if ((nibble & 0x7) == 0)"));
    }

    /// Regression guards for the two pre-existing paged-KV decode bugs.
    #[test]
    fn mxfp8_uses_a_four_bit_exponent_mask() {
        // E4M3 has 4 exponent bits. This was masked with 0x07, truncating every
        // value >= 2^8 into the wrong binade.
        assert!(
            KERNEL_SOURCE.contains("(b >> 3) & 0x0F"),
            "MXFP8 must mask the exponent with 0x0F (E4M3 has 4 exponent bits)"
        );
        assert!(
            !KERNEL_SOURCE.contains("int exp = (b >> 3) & 0x07;"),
            "MXFP8 regressed to a 3-bit exponent mask"
        );
    }

    #[test]
    fn mxfp4_reads_its_block32_scale() {
        // The arm previously applied only the caller's per-tensor scale, which
        // is not MXFP4. It must read the inline E8M0 byte per 32 values.
        assert!(KERNEL_SOURCE.contains("const int MXFP4_GROUP = 32;"));
        assert!(KERNEL_SOURCE.contains("const int MXFP4_BYTES = 17;"));
        assert!(KERNEL_SOURCE.contains("exp2f((float)(int)g[0] - 127.0f)"));
        assert!(KERNEL_SOURCE.contains("const int MXFP8_GROUP = 32;"));
        assert!(KERNEL_SOURCE.contains("const int MXFP8_BYTES = 33;"));
    }

    /// Page allocation must agree with the decode strides.
    #[test]
    fn packed_bytes_matches_the_kernel_strides() {
        use KvCacheQuantFormat::*;
        for n in [16usize, 32, 64, 100] {
            // 9 bytes per 16 values for the per-16 inline-scale formats.
            assert_eq!(NvFp4.packed_bytes(n), n.div_ceil(2) + n.div_ceil(16));
            assert_eq!(NutFp4.packed_bytes(n), n.div_ceil(2) + n.div_ceil(16));
            // 17 bytes per 32 for MxFp4, 33 per 32 for MxFp8.
            assert_eq!(MxFp4.packed_bytes(n), n.div_ceil(2) + n.div_ceil(32));
            assert_eq!(MxFp8.packed_bytes(n), n + n.div_ceil(32));
            // No inline scale byte for the caller-scaled formats.
            assert_eq!(Fp4E2M1.packed_bytes(n), n.div_ceil(2));
            assert_eq!(Int8.packed_bytes(n), n);
            assert_eq!(Fp8E4M3.packed_bytes(n), n);
        }
    }

    /// Build a 9-byte Nutcracker sub-block carrying a single code at `idx`.
    fn nutcracker_pack_reference(scale_byte: u8, idx: u8) -> [u8; 9] {
        let mut blk = [0u8; 9];
        blk[0] = scale_byte;
        blk[1 + (idx as usize / 2)] = if idx % 2 == 0 { idx & 0x0F } else { idx << 4 };
        blk
    }

    // ── Item 3 parity tests ────────────────────────────────────────────────

    fn as_u8_slice<T>(slice: &[T]) -> &[u8] {
        let len = std::mem::size_of_val(slice);
        unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, len) }
    }

    /// `grim_kv_append` with a device-side past must match the host-offset
    /// `copy_slice_into` result, byte-exact, for past ∈ {0, 17, 500}.
    #[test]
    fn test_kv_append_dev_parity() {
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        use grim_tensor::MemoryOps;
        let kv_stride = 128usize;
        let steps = 1usize;
        let max_past = 600usize;
        let arena_rows = max_past + steps;

        let mut seed = 0xAFF1CEu64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6363136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let k_rot: Vec<f32> = (0..steps * kv_stride).map(|_| rand()).collect();

        for past in [0usize, 17, 500] {
            // Host reference: copy k_rot into a fresh arena at offset past*stride.
            let mut arena_ref = vec![0.0f32; arena_rows * kv_stride];
            arena_ref[past * kv_stride..past * kv_stride + steps * kv_stride]
                .copy_from_slice(&k_rot);

            // Device path: grim_kv_append reads past from device memory.
            let arena_dev = vec![0.0f32; arena_rows * kv_stride];
            let arena_storage = dev
                .from_cpu(
                    &arena_dev,
                    &Shape::new(vec![arena_rows * kv_stride]),
                    DType::F32,
                )
                .unwrap();
            let rot_storage = dev
                .from_cpu(&k_rot, &Shape::new(vec![steps * kv_stride]), DType::F32)
                .unwrap();
            let past_val = past as u32;
            let past_dev = MemoryOps::from_cpu_bytes(
                &dev,
                as_u8_slice(&[past_val]),
                &Shape::new(vec![1]),
                DType::U32,
            )
            .unwrap();
            launch_kv_append(
                &dev,
                arena_storage.as_ref(),
                rot_storage.as_ref(),
                past_dev.as_ref(),
                kv_stride,
                steps,
                KvRingPolicy::UNLIMITED,
            )
            .unwrap();
            dev.synchronize();

            let arena_got = arena_storage.to_cpu_vec_f32().unwrap();
            assert_eq!(
                arena_got, arena_ref,
                "kv_append dev-offset mismatch at past={past}"
            );
        }
    }

    /// `grim_bump_i32` increments a device scalar. After 5 bumps of 1 the value
    /// must read back as 5 (counter contract).
    #[test]
    fn test_bump_monotonic() {
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        use grim_tensor::MemoryOps;
        let steps = 1usize;
        let past_val = 0u32;
        let past_storage = MemoryOps::from_cpu_bytes(
            &dev,
            as_u8_slice(&[past_val]),
            &Shape::new(vec![1]),
            DType::U32,
        )
        .unwrap();
        for _ in 0..5 {
            launch_bump_i32(&dev, past_storage.as_ref(), steps).unwrap();
        }
        dev.synchronize();
        let raw = past_storage
            .as_any()
            .downcast_ref::<crate::memory::storage::RocmStorage>()
            .unwrap()
            .copy_to_host()
            .unwrap();
        let got = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        assert_eq!(got, 5, "past_dev should be 5 after 5 bumps of 1");
    }

    /// T2.1: the fused advance (pos bump + KV-total bump + ring clamp) must be
    /// bit-identical to the former bump/bump/clamp triple for ring wrap,
    /// an unlimited ring (`cap_rows <= 0`) and batch > 1, and must cost
    /// exactly one launch.
    #[test]
    fn test_advance_pos_kv_parity_and_one_launch() {
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        use grim_tensor::MemoryOps;

        let batch = 4usize;
        let pos0: [i32; 4] = [7, 100, 0, 12345];
        // Slot 0 stays under the cap, 1 lands exactly on it, 2 wraps past it,
        // 3 is already far beyond it.
        let tot0: [i32; 4] = [5, 9, 15, 40];
        let steps = 7usize;

        let read_i32 = |s: &dyn grim_tensor::BackendStorage| -> Vec<i32> {
            let raw = s
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .copy_to_host()
                .unwrap();
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        for cap_rows in [16i32, 0, -1] {
            let pos_ref = MemoryOps::from_cpu_bytes(
                &dev,
                as_u8_slice(&pos0),
                &Shape::new(vec![batch]),
                DType::U32,
            )
            .unwrap();
            let tot_ref = MemoryOps::from_cpu_bytes(
                &dev,
                as_u8_slice(&tot0),
                &Shape::new(vec![batch]),
                DType::U32,
            )
            .unwrap();
            // Reference: the exact triple the fused node replaces.
            launch_bump_i32_slots(&dev, pos_ref.as_ref(), steps, batch).unwrap();
            launch_bump_i32_slots(&dev, tot_ref.as_ref(), steps, batch).unwrap();
            launch_clamp_layer_total(&dev, tot_ref.as_ref(), cap_rows, batch).unwrap();

            let pos_fused = MemoryOps::from_cpu_bytes(
                &dev,
                as_u8_slice(&pos0),
                &Shape::new(vec![batch]),
                DType::U32,
            )
            .unwrap();
            let tot_fused = MemoryOps::from_cpu_bytes(
                &dev,
                as_u8_slice(&tot0),
                &Shape::new(vec![batch]),
                DType::U32,
            )
            .unwrap();
            dev.reset_launch_count();
            launch_advance_pos_kv(
                &dev,
                pos_fused.as_ref(),
                tot_fused.as_ref(),
                steps,
                cap_rows,
                batch,
            )
            .unwrap();
            assert_eq!(
                dev.launch_count(),
                1,
                "T2.1 advance must be a single launch (was split?), cap={cap_rows}"
            );
            dev.synchronize();

            assert_eq!(
                read_i32(pos_fused.as_ref()),
                read_i32(pos_ref.as_ref()),
                "pos_dev mismatch at cap={cap_rows}"
            );
            assert_eq!(
                read_i32(tot_fused.as_ref()),
                read_i32(tot_ref.as_ref()),
                "KV total mismatch at cap={cap_rows}"
            );
        }
    }

    /// Pack f32 rows [rows, k] into Q8_0 blocks (34 B: f16 d + 32 i8 codes).
    fn pack_q80_test(w: &[f32], rows: usize, k: usize) -> Vec<u8> {
        let blocks = k / 32;
        let mut out = vec![0u8; rows * blocks * 34];
        for r in 0..rows {
            for b in 0..blocks {
                let off = (r * blocks + b) * 34;
                let mut amax = 0.0f32;
                for e in 0..32 {
                    amax = amax.max(w[r * k + b * 32 + e].abs());
                }
                let d = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                out[off..off + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                for e in 0..32 {
                    let v = w[r * k + b * 32 + e] / d;
                    out[off + 2 + e] = v.round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        out
    }

    /// T2.2: the four-output QKV epilogue must match the staged pipeline
    /// (v2 GEMV -> per-row slice copies -> Q|gate split) bitwise at M=1..4,
    /// and cost one launch where the staged pipeline costs 1+3M+1.
    #[test]
    fn test_gemv_qkv4_parity_and_launch_count() {
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        use grim_tensor::{CoreTensorOps, MemoryOps};

        let k = 1024usize;
        let half = 128usize; // Q half (and gate half)
        let n_q = 2 * half; // Q|gate segment
        let n_k = 64usize;
        let n_v = 64usize;
        let n = n_q + n_k + n_v;

        let mut seed = 0x2B2Bu64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6363136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let w_host: Vec<f32> = (0..n * k).map(|_| rand()).collect();
        let packed = pack_q80_test(&w_host, n, k);
        let q80 = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80),
        };
        let w_st = MemoryOps::from_cpu_bytes(&dev, &packed, &Shape::new(vec![n, k]), q80).unwrap();
        let w = w_st.as_any().downcast_ref::<crate::RocmStorage>().unwrap();

        fn rocm<'a>(s: &'a dyn grim_tensor::BackendStorage) -> &'a crate::RocmStorage {
            s.as_any().downcast_ref::<crate::RocmStorage>().unwrap()
        }
        let read = |s: &dyn grim_tensor::BackendStorage| -> Vec<u32> {
            s.to_cpu_vec_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };

        for m in 1..=4usize {
            let src_host: Vec<f32> = (0..m * k).map(|_| rand()).collect();
            let src = CoreTensorOps::from_cpu(&dev, &src_host, &Shape::new(vec![m, k]), DType::F32)
                .unwrap();
            let act_bytes = m * (k / 32) * 36;
            let act = MemoryOps::from_cpu_bytes(
                &dev,
                &vec![0u8; act_bytes],
                &Shape::new(vec![act_bytes]),
                DType::U8,
            )
            .unwrap();
            dev.launch_quantize_q8_1(rocm(src.as_ref()), rocm(act.as_ref()), m, k)
                .unwrap();

            // Reference: staged GEMV + 3 copies per row + Q|gate split.
            let staged = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * n],
                &Shape::new(vec![m, n]),
                DType::F32,
            )
            .unwrap();
            let q_buf = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * n_q],
                &Shape::new(vec![m, n_q]),
                DType::F32,
            )
            .unwrap();
            let k_buf = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * n_k],
                &Shape::new(vec![m, n_k]),
                DType::F32,
            )
            .unwrap();
            let v_buf = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * n_v],
                &Shape::new(vec![m, n_v]),
                DType::F32,
            )
            .unwrap();
            let q_head_ref = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * half],
                &Shape::new(vec![m, half]),
                DType::F32,
            )
            .unwrap();
            let q_gate_ref = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * half],
                &Shape::new(vec![m, half]),
                DType::F32,
            )
            .unwrap();

            dev.reset_launch_count();
            dev.launch_dot4_q80_q81_gemv(rocm(act.as_ref()), w, rocm(staged.as_ref()), m, n, k)
                .unwrap();
            for t in 0..m {
                dev.copy_slice_range(
                    rocm(q_buf.as_ref()),
                    t * n_q,
                    rocm(staged.as_ref()),
                    t * n,
                    n_q,
                )
                .unwrap();
                dev.copy_slice_range(
                    rocm(k_buf.as_ref()),
                    t * n_k,
                    rocm(staged.as_ref()),
                    t * n + n_q,
                    n_k,
                )
                .unwrap();
                dev.copy_slice_range(
                    rocm(v_buf.as_ref()),
                    t * n_v,
                    rocm(staged.as_ref()),
                    t * n + n_q + n_k,
                    n_v,
                )
                .unwrap();
            }
            dev.launch_split_2d_halves(
                rocm(q_buf.as_ref()),
                rocm(q_head_ref.as_ref()),
                rocm(q_gate_ref.as_ref()),
                m,
                half,
            )
            .unwrap();
            assert_eq!(
                dev.launch_count(),
                2,
                "staged pipeline kernel launches: GEMV + split (m={m})"
            );

            // Fused: one GEMV writes q/gate/k/v directly.
            let q_head = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * half],
                &Shape::new(vec![m, half]),
                DType::F32,
            )
            .unwrap();
            let q_gate = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * half],
                &Shape::new(vec![m, half]),
                DType::F32,
            )
            .unwrap();
            let k_out = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * n_k],
                &Shape::new(vec![m, n_k]),
                DType::F32,
            )
            .unwrap();
            let v_out = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; m * n_v],
                &Shape::new(vec![m, n_v]),
                DType::F32,
            )
            .unwrap();
            dev.reset_launch_count();
            launch_dot4_q80_q81_gemv_qkv4(
                &dev,
                rocm(act.as_ref()),
                w,
                rocm(q_head.as_ref()),
                rocm(q_gate.as_ref()),
                rocm(k_out.as_ref()),
                rocm(v_out.as_ref()),
                m,
                n,
                k,
                n_q,
                n_k,
                0,
            )
            .unwrap();
            assert_eq!(
                dev.launch_count(),
                1,
                "T2.2 QKV epilogue must be a single launch (m={m})"
            );
            dev.synchronize();

            for (name, got, want) in [
                ("q", read(q_head.as_ref()), read(q_head_ref.as_ref())),
                ("gate", read(q_gate.as_ref()), read(q_gate_ref.as_ref())),
                ("k", read(k_out.as_ref()), read(k_buf.as_ref())),
                ("v", read(v_out.as_ref()), read(v_buf.as_ref())),
            ] {
                assert_eq!(got, want, "T2.2 {name} mismatch at m={m}");
            }
        }
    }

    /// T2.3: folding `out *= sigmoid(gate)` into the main attention kernel's
    /// epilogue must be bitwise identical to the separate `grim_sigmoid_mul`
    /// launch, and the launcher must report that it folded the gate.
    #[test]
    fn test_qkv_attention_gate_epilogue_parity() {
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        let _lock = crate::device::util::gpu_test_lock();
        use grim_tensor::Shape;
        use grim_tensor::dtype::DType;

        let num_heads = 24u32;
        let num_kv_heads = 4u32;
        let head_dim = 256u32;
        let kv_len = 517usize;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let q_n = (num_heads * head_dim) as usize;
        let kv_n = kv_len * (num_kv_heads * head_dim) as usize;

        let mut rng = 0x600df00d_1234_5678u64;
        let mut lcg = move || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((((rng >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0) - 1.0
        };
        let q_host: Vec<f32> = (0..q_n).map(|_| lcg() * 4.0).collect();
        let k_host: Vec<f32> = (0..kv_n).map(|_| lcg()).collect();
        let v_host: Vec<f32> = (0..kv_n).map(|_| lcg()).collect();
        let gate_host: Vec<f32> = (0..q_n).map(|_| lcg() * 3.0).collect();

        let q_dev = dev
            .from_cpu(&q_host, &Shape::new(vec![q_n]), DType::F32)
            .unwrap();
        let k_dev = dev
            .from_cpu(&k_host, &Shape::new(vec![kv_n]), DType::F32)
            .unwrap();
        let v_dev = dev
            .from_cpu(&v_host, &Shape::new(vec![kv_n]), DType::F32)
            .unwrap();
        let gate_dev = dev
            .from_cpu(&gate_host, &Shape::new(vec![q_n]), DType::F32)
            .unwrap();
        let tot_dev = dev
            .from_cpu(
                &[f32::from_bits(kv_len as u32)],
                &Shape::new(vec![1]),
                DType::F32,
            )
            .unwrap();
        let dummy = dev
            .from_cpu(&[0.0f32; 4], &Shape::new(vec![4]), DType::F32)
            .unwrap();

        let run = |fused: bool| -> (Vec<f32>, bool, usize) {
            let out_dev = dev
                .from_cpu(&vec![0.0f32; q_n], &Shape::new(vec![q_n]), DType::F32)
                .unwrap();
            let om_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            let os_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            dev.reset_launch_count();
            let folded = if fused {
                launch_qkv_attention_dev_batch_gated(
                    &dev,
                    q_dev.as_ref(),
                    k_dev.as_ref(),
                    v_dev.as_ref(),
                    out_dev.as_ref(),
                    om_dev.as_ref(),
                    os_dev.as_ref(),
                    tot_dev.as_ref(),
                    gate_dev.as_ref(),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    1,
                    0,
                    inv_sqrt_d,
                    0,
                    0.0,
                    dummy.as_ref(),
                    0,
                    0,
                    dummy.as_ref(),
                    0,
                    1,
                    0,
                    KvRingPolicy::UNLIMITED,
                )
                .unwrap()
            } else {
                launch_qkv_attention_dev_batch(
                    &dev,
                    q_dev.as_ref(),
                    k_dev.as_ref(),
                    v_dev.as_ref(),
                    out_dev.as_ref(),
                    om_dev.as_ref(),
                    os_dev.as_ref(),
                    tot_dev.as_ref(),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    1,
                    0,
                    inv_sqrt_d,
                    0,
                    0.0,
                    dummy.as_ref(),
                    0,
                    0,
                    dummy.as_ref(),
                    0,
                    1,
                    0,
                    KvRingPolicy::UNLIMITED,
                )
                .unwrap();
                let out_rocm = out_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap();
                dev.sigmoid_mul_into(gate_dev.as_ref(), out_rocm).unwrap();
                false
            };
            let launches = dev.launch_count();
            dev.synchronize();
            (out_dev.to_cpu_vec_f32().unwrap(), folded, launches)
        };

        let (want, _, launches_split) = run(false);
        let (got, folded, launches_fused) = run(true);
        assert_eq!(
            launches_split, 2,
            "T2.3: attention + sigmoid_mul before folding"
        );
        assert_eq!(
            launches_fused, 1,
            "T2.3: one launch after folding (-1 node)"
        );
        assert!(folded, "T2.3: the main attention arm must fold the gate");
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "T2.3: fused gate must be bitwise identical to grim_sigmoid_mul"
        );
    }

    /// T2.4: the f16 split-K kernel's last-arriver combine must be bitwise
    /// identical to the separate combine kernel over 100 replays with varying
    /// split_k, and the winner must leave the arrival counter at 0 (reported
    /// through the `diag` argument) with no desync detections.
    ///
    /// A graph replay re-runs the captured kernel nodes with frozen arguments;
    /// these 100 direct launches are the same node content, varying split_k
    /// across launches exactly as 100 captures would. The counter reset is
    /// what makes each replay start clean: the winner reports the base it
    /// observed, which must be exactly this launch's last increment index --
    /// a stale counter would shift it and the parity assertion would fail.
    #[test]
    fn test_f16_splitk_last_arriver_combine_replays() {
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        let _lock = crate::device::util::gpu_test_lock();
        use grim_tensor::Shape;
        use grim_tensor::dtype::DType;

        let nh = 4i32;
        let nkv = 2i32;
        let hd = 64i32;
        let seq_len = 1i32;
        let kv_len = 200i32;
        let total_h = (seq_len * nh) as usize;
        let max_split = 64usize;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        let mut rng = 0x5eed_5eed_1234u64;
        let mut lcg = move || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((((rng >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0) - 1.0
        };
        let q_n = seq_len as usize * nh as usize * hd as usize;
        let kv_n = kv_len as usize * nkv as usize * hd as usize;
        let q_host: Vec<f32> = (0..q_n).map(|_| lcg() * 4.0).collect();
        let k_host: Vec<f32> = (0..kv_n).map(|_| lcg()).collect();
        let v_host: Vec<f32> = (0..kv_n).map(|_| lcg()).collect();

        let q_dev = dev
            .from_cpu(&q_host, &Shape::new(vec![q_n]), DType::F32)
            .unwrap();
        let k_dev = dev
            .from_cpu(&k_host, &Shape::new(vec![kv_n]), DType::F16)
            .unwrap();
        let v_dev = dev
            .from_cpu(&v_host, &Shape::new(vec![kv_n]), DType::F16)
            .unwrap();
        let tot_dev = MemoryOps::from_cpu_bytes(
            &dev,
            as_u8_slice(&[kv_len as u32]),
            &Shape::new(vec![1]),
            DType::U32,
        )
        .unwrap();

        let p_out_n = max_split * total_h * hd as usize;
        let p_ms_n = max_split * total_h;
        let p_out = dev
            .from_cpu(
                &vec![0.0f32; p_out_n],
                &Shape::new(vec![p_out_n]),
                DType::F32,
            )
            .unwrap();
        let p_max = dev
            .from_cpu(&vec![0.0f32; p_ms_n], &Shape::new(vec![p_ms_n]), DType::F32)
            .unwrap();
        let p_sum = dev
            .from_cpu(&vec![0.0f32; p_ms_n], &Shape::new(vec![p_ms_n]), DType::F32)
            .unwrap();
        let out_fused = dev
            .from_cpu(
                &vec![0.0f32; total_h * hd as usize],
                &Shape::new(vec![total_h * hd as usize]),
                DType::F32,
            )
            .unwrap();
        let om_fused = dev
            .from_cpu(
                &vec![0.0f32; total_h],
                &Shape::new(vec![total_h]),
                DType::F32,
            )
            .unwrap();
        let os_fused = dev
            .from_cpu(
                &vec![0.0f32; total_h],
                &Shape::new(vec![total_h]),
                DType::F32,
            )
            .unwrap();
        let out_ref = dev
            .from_cpu(
                &vec![0.0f32; total_h * hd as usize],
                &Shape::new(vec![total_h * hd as usize]),
                DType::F32,
            )
            .unwrap();
        let om_ref = dev
            .from_cpu(
                &vec![0.0f32; total_h],
                &Shape::new(vec![total_h]),
                DType::F32,
            )
            .unwrap();
        let os_ref = dev
            .from_cpu(
                &vec![0.0f32; total_h],
                &Shape::new(vec![total_h]),
                DType::F32,
            )
            .unwrap();
        let diag = MemoryOps::from_cpu_bytes(
            &dev,
            as_u8_slice(&[0u32; 3]),
            &Shape::new(vec![3]),
            DType::U32,
        )
        .unwrap();

        fn rocm<'a>(s: &'a dyn grim_tensor::BackendStorage) -> &'a crate::RocmStorage {
            s.as_any().downcast_ref::<crate::RocmStorage>().unwrap()
        }
        let bits = |s: &dyn grim_tensor::BackendStorage| -> Vec<u32> {
            s.to_cpu_vec_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };

        let ptrs = |split_k: i32| {
            (
                rocm(q_dev.as_ref()).device_ptr.unwrap(),
                rocm(k_dev.as_ref()).device_ptr.unwrap(),
                rocm(v_dev.as_ref()).device_ptr.unwrap(),
                rocm(p_out.as_ref()).device_ptr.unwrap(),
                rocm(p_max.as_ref()).device_ptr.unwrap(),
                rocm(p_sum.as_ref()).device_ptr.unwrap(),
                rocm(out_fused.as_ref()).device_ptr.unwrap(),
                rocm(om_fused.as_ref()).device_ptr.unwrap(),
                rocm(os_fused.as_ref()).device_ptr.unwrap(),
                rocm(tot_dev.as_ref()).device_ptr.unwrap(),
                rocm(diag.as_ref()).device_ptr.unwrap(),
                split_k,
            )
        };

        let zero_alibi = 0u64;
        for rep in 0..100usize {
            let split_k = [8usize, 16, 32, 64][rep % 4];
            let (
                mut q_p,
                mut k_p,
                mut v_p,
                mut po_p,
                mut pm_p,
                mut ps_p,
                mut o_p,
                mut om_p,
                mut os_p,
                mut tot_p,
                mut dg_p,
                mut sk_i,
            ) = ptrs(split_k as i32);
            let (mut nh_i, mut nkv_i, mut hd_i, mut sl_i, mut steps_i, mut cap_i) =
                (nh, nkv, hd, seq_len, 0i32, 0i32);
            let (mut isd, mut wl, mut sc, mut asl, mut ha) =
                (inv_sqrt_d, 0i32, 0.0f32, zero_alibi, 0i32);
            dev.launch_compute_kernel(
                "grim_qkv_attention_dev_f16_splitk",
                crate::HipDim3::new(split_k as u32, nh as u32, seq_len as u32),
                crate::HipDim3::new(128, 1, 1),
                &mut [
                    arg(&mut q_p),
                    arg(&mut k_p),
                    arg(&mut v_p),
                    arg(&mut po_p),
                    arg(&mut pm_p),
                    arg(&mut ps_p),
                    arg(&mut o_p),
                    arg(&mut om_p),
                    arg(&mut os_p),
                    arg(&mut nh_i),
                    arg(&mut nkv_i),
                    arg(&mut hd_i),
                    arg(&mut sl_i),
                    arg(&mut tot_p),
                    arg(&mut steps_i),
                    arg(&mut isd),
                    arg(&mut wl),
                    arg(&mut sc),
                    arg(&mut asl),
                    arg(&mut ha),
                    arg(&mut cap_i),
                    arg(&mut sk_i),
                    arg(&mut dg_p),
                ],
            )
            .unwrap();
            // Reference: the separate combine kernel over the same partials.
            let (mut ro_p, mut rm_p, mut rs_p) = (po_p, pm_p, ps_p);
            let (mut ro, mut rom, mut ros) = (
                rocm(out_ref.as_ref()).device_ptr.unwrap(),
                rocm(om_ref.as_ref()).device_ptr.unwrap(),
                rocm(os_ref.as_ref()).device_ptr.unwrap(),
            );
            let (mut th_i, mut hd2_i) = (total_h as i32, hd);
            dev.launch_compute_kernel(
                "grim_qkv_attention_splitk_combine",
                crate::HipDim3::new(total_h as u32, 1, 1),
                crate::HipDim3::new(hd as u32, 1, 1),
                &mut [
                    arg(&mut ro_p),
                    arg(&mut rm_p),
                    arg(&mut rs_p),
                    arg(&mut ro),
                    arg(&mut rom),
                    arg(&mut ros),
                    arg(&mut th_i),
                    arg(&mut hd2_i),
                    arg(&mut sk_i),
                ],
            )
            .unwrap();
            dev.synchronize();

            assert_eq!(
                bits(out_fused.as_ref()),
                bits(out_ref.as_ref()),
                "T2.4 out mismatch at rep {rep} (split_k={split_k})"
            );
            assert_eq!(
                bits(om_fused.as_ref()),
                bits(om_ref.as_ref()),
                "T2.4 out_max mismatch at rep {rep}"
            );
            assert_eq!(
                bits(os_fused.as_ref()),
                bits(os_ref.as_ref()),
                "T2.4 out_sum mismatch at rep {rep}"
            );
            let dg = rocm(diag.as_ref()).copy_to_host().unwrap();
            let rdiag = |i: usize| {
                i32::from_le_bytes([dg[4 * i], dg[4 * i + 1], dg[4 * i + 2], dg[4 * i + 3]])
            };
            let total_blocks = (split_k * nh as usize * seq_len as usize) as i32;
            assert_eq!(
                rdiag(0),
                total_blocks - 1,
                "T2.4 winner must observe the launch's last increment (rep {rep})"
            );
            assert_eq!(rdiag(1), 0, "T2.4 no desync detections (rep {rep})");
            assert_eq!(
                rdiag(2),
                0,
                "T2.4 arrival counter must self-reset (rep {rep})"
            );
        }
    }

    /// `grim_qkv_attention_dev` (device-total attention) must match the
    /// host-scalar `dev.qkv_attention` at the same total KV length, max_diff ≤ 1e-5.
    /// past ∈ {0, 17, 500}: total = past + steps.
    #[test]
    fn test_qkv_attention_dev_parity() {
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        use grim_tensor::{AttentionOps, CoreTensorOps, MemoryOps};
        let num_heads = 4usize;
        let num_kv_heads = 4usize;
        let head_dim = 64usize;
        let steps = 1usize;
        let kv_stride = num_kv_heads * head_dim;

        let mut seed = 0xDECAFEu64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6363136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        for past in [0usize, 17, 500] {
            let total = past + steps;
            // K/V arenas sized to total rows (the appended row occupies [past, total)).
            let k_data: Vec<f32> = (0..total * kv_stride).map(|_| rand()).collect();
            let v_data: Vec<f32> = (0..total * kv_stride).map(|_| rand()).collect();
            let q_data: Vec<f32> = (0..steps * num_heads * head_dim).map(|_| rand()).collect();

            let k_shape = Shape::new(vec![total, num_kv_heads, head_dim]);
            let v_shape = k_shape.clone();
            let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
            let out_shape = Shape::new(vec![steps, num_heads * head_dim]);

            let q_st = dev.from_cpu(&q_data, &q_shape, DType::F32).unwrap();
            let k_st = dev.from_cpu(&k_data, &k_shape, DType::F32).unwrap();
            let v_st = dev.from_cpu(&v_data, &v_shape, DType::F32).unwrap();

            // Reference: host-scalar attention with the same total + cache_offset.
            let (ref_st, _rh) = dev
                .qkv_attention(
                    q_st.as_ref(),
                    k_st.as_ref(),
                    v_st.as_ref(),
                    num_kv_heads,
                    total,
                    past as u32,
                    None,
                    &out_shape,
                    None,
                    None,
                )
                .unwrap();
            let ref_v = ref_st.to_cpu_vec_f32().unwrap();

            // Device path: grim_qkv_attention_dev reads total = *past_dev + steps.
            let out_st = dev.alloc_storage(&out_shape, DType::F32).unwrap();
            let out_max = dev
                .alloc_storage(&Shape::new(vec![num_heads]), DType::F32)
                .unwrap();
            let out_sum = dev
                .alloc_storage(&Shape::new(vec![num_heads]), DType::F32)
                .unwrap();
            let dummy = dev.alloc_storage(&Shape::new(vec![1]), DType::F32).unwrap();
            let past_val = past as u32;
            let past_dev_st = MemoryOps::from_cpu_bytes(
                &dev,
                as_u8_slice(&[past_val]),
                &Shape::new(vec![1]),
                DType::U32,
            )
            .unwrap();
            let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
            let stream = launch_qkv_attention_dev(
                &dev,
                q_st.as_ref(),
                k_st.as_ref(),
                v_st.as_ref(),
                out_st.as_ref(),
                out_max.as_ref(),
                out_sum.as_ref(),
                past_dev_st.as_ref(),
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                steps as u32,
                steps as u32,
                inv_sqrt_d,
                0,
                0.0,
                dummy.as_ref(),
                0,
                0,
                dummy.as_ref(),
                0,
                KvRingPolicy::UNLIMITED,
            )
            .unwrap();
            let _ = stream;
            dev.synchronize();

            let got = out_st.to_cpu_vec_f32().unwrap();
            let diff = got
                .iter()
                .zip(&ref_v)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[qkv-attn-dev-parity] past={past} total={total} max_diff={diff:.8}");
            assert!(
                diff < 1e-5,
                "qkv_attention_dev diverges at past={past}: max_diff={diff}"
            );
        }
    }

    /// T9: the decode-attention launchers must take their split-K factor from
    /// `GRIM_QSA_SPLITK` (via `small_m_policy::qsa_splitk`) instead of a
    /// literal. The partial out/max/sum scratch is sized for 64 splits
    /// (`get_or_alloc_splitk_scratch`), so a hardcoded literal at one site
    /// would make an env sweep silently report the wrong factor as measured.
    #[test]
    fn splitk_launcher_sites_resolve_through_qsa_splitk() {
        let src = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/kernels/qkv_attention.rs"
        ));
        // Built at compile time from two halves so this test's own source text
        // does not count as a call site.
        let needle = concat!("small_m_policy::", "qsa_splitk(");
        assert_eq!(
            src.matches(needle).count(),
            3,
            "dense K8V4 (:15827), Q8_1 (:16190) and WhiteCrow (:16451) split-K sites must all resolve via qsa_splitk"
        );
        assert!(
            !src.contains(concat!("let split_k: usize = ", "64;")),
            "a decode-attention split-K site still hardcodes 64"
        );
        assert!(
            !src.contains(concat!(
                "let split_k: usize = if gqa_ok { ",
                "64 } else { 8 };"
            )),
            "the Q8_1 GQA split-K site still hardcodes its factors"
        );
    }
}

#[cfg(test)]
mod kv_kernel_source_structure_tests {
    use super::KERNEL_SOURCE;

    /// Every `grim_*` kernel in this TU must carry `extern "C" __global__`.
    /// A script-generated duplicate once lost its prefix line: the TU still
    /// parsed (the body became a host function), hiprtc failed every entry
    /// compiled afterwards with `__shared__ not allowed in __host__`, and the
    /// failure surfaced far from its cause. String-level, runs everywhere.
    #[test]
    fn every_kernel_has_global_prefix() {
        for (i, line) in KERNEL_SOURCE.lines().enumerate() {
            let t = line.trim_start();
            if t.starts_with("void grim_") {
                let prev: Vec<&str> = KERNEL_SOURCE.lines().take(i).collect();
                let mut j = prev.len();
                while j > 0 && prev[j - 1].trim().is_empty() {
                    j -= 1;
                }
                let pre = prev[j - 1];
                assert!(
                    pre.contains("__global__"),
                    "kernel without __global__ prefix near TU line {}: {t} (previous: {pre})",
                    i + 1,
                );
            }
        }
    }
}

static SPLITK_SCRATCH_POOL: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<(usize, u64), (u64, u64, u64, usize)>>,
> = std::sync::OnceLock::new();

/// Bytes of split-KV scratch deliberately retained (never freed) because a
/// captured graph may still reference the old pointers. Visibility only -
/// printed under `GRIM_ALLOC_TRACE`; nothing is changed by it.
static SPLITK_SCRATCH_RETAINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn get_or_alloc_splitk_scratch(
    dev: &crate::RocmDevice,
    num_heads: u32,
    head_dim: u32,
) -> Result<Option<(u64, u64, u64)>, crate::Error> {
    const SPLIT_K: usize = 64;
    // Rows the split-K scratch must cover. Fixed at 8 it silently overflowed
    // the partial-slot index (`split_id * total_h + g_h`) once a launch ran more
    // rows - a 14-token prefill faulted on the next agent's VA. The pool
    // re-checks `cap` per call, so raising this reallocates at most once.
    let default_splitk_max: usize = if matches!(
        std::env::var("GRIM_WIDE_SUFFIX_VERIFY").as_deref(),
        Ok("1" | "true" | "on" | "TRUE" | "ON")
    ) {
        if std::env::var("GRIM_TEST_FORCE_SUFFIX_WIDTH").as_deref() == Ok("64") {
            64
        } else {
            32
        }
    } else {
        8
    };
    let max_q_rows: usize = std::env::var("GRIM_SPLITK_MAX_Q_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_splitk_max)
        .max(default_splitk_max);
    let alloc_h = max_q_rows * (num_heads as usize); // rows: max seq_len covered
    let need_out_bytes = SPLIT_K * alloc_h * (head_dim as usize) * std::mem::size_of::<f32>();
    let need_ms_bytes = SPLIT_K * alloc_h * std::mem::size_of::<f32>();
    let alloc_dev = |bytes: usize| -> Result<u64, crate::Error> {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { crate::hipMalloc(&mut ptr, bytes) };
        if rc != 0 {
            return Err(crate::Error::Backend(format!(
                "splitk_scratch: hipMalloc({bytes}) failed: {rc}"
            )));
        }
        Ok(ptr as u64)
    };
    let map =
        SPLITK_SCRATCH_POOL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = map.lock().unwrap();
    let dev_idx = dev.ordinal();
    // E3: key by (device, stream) matching TOT_DEV_POOL/Q81_TOT_DEV_POOL so
    // concurrent streams on the same device never alias split-KV partials.
    let skey = (dev_idx, dev.active_stream() as u64);
    if let Some(&(po, pm, ps, cap)) = guard.get(&skey) {
        if cap >= need_out_bytes {
            return Ok(Some((po, pm, ps)));
        }
    }
    // Capture runs in RELAXED mode (hipStreamBeginCapture mode 2), which
    // explicitly permits hipMalloc; the pool entry is keyed by the capture
    // stream and is never freed, so a captured graph can safely keep the
    // pointer. Failing the launch here aborted the whole graph capture and
    // left the decode step corrupted (token-0 loop from the capture step on).
    let _g = crate::device::util::DeviceGuard::set(dev_idx as i32);
    let po_new = alloc_dev(need_out_bytes)?;
    let pm_new = alloc_dev(need_ms_bytes)?;
    let ps_new = alloc_dev(need_ms_bytes)?;
    // Do not hipFree old pointers: a previously captured graph may still reference them.
    if let Some(&(_, _, _, old_cap)) = guard.get(&skey) {
        let hd = (head_dim as usize).max(1);
        let leaked = old_cap + 2 * (old_cap / hd); // out + max + sum
        let total = SPLITK_SCRATCH_RETAINED
            .fetch_add(leaked as u64, std::sync::atomic::Ordering::Relaxed)
            as u64
            + leaked as u64;
        if std::env::var_os("GRIM_ALLOC_TRACE").is_some() {
            eprintln!(
                "[splitk-scratch] retained {:.1} MB total (kept old {:.1} MB for captured graphs)",
                total as f64 / 1048576.0,
                leaked as f64 / 1048576.0
            );
        }
    }
    guard.insert(skey, (po_new, pm_new, ps_new, need_out_bytes));
    Ok(Some((po_new, pm_new, ps_new)))
}

/// Pre-allocate per-device split-KV scratch (`SPLIT_K=64`, matching the largest
/// launcher) before HIP stream capture so `grim_qkv_attention_dev_{f16,q81}_splitk`
/// never falls back to serial inside a captured decode graph.
pub fn prewarm_splitk_scratch_ordinal(
    dev_idx: usize,
    num_heads: u32,
    head_dim: u32,
) -> Result<(), crate::Error> {
    // Must be at least the largest SPLIT_K any split-KV launcher uses, or
    // `get_or_alloc_splitk_scratch` (sized 64) finds the prewarmed scratch too
    // small and split-K silently falls back to serial inside capture. This was
    // 8 while the eager Q8_1 launcher used 64.
    const SPLIT_K: usize = 64;
    // Rows the split-K scratch must cover. Fixed at 8 it silently overflowed
    // the partial-slot index (`split_id * total_h + g_h`) once a launch ran more
    // rows - a 14-token prefill faulted on the next agent's VA. The pool
    // re-checks `cap` per call, so raising this reallocates at most once.
    let default_splitk_max: usize = if matches!(
        std::env::var("GRIM_WIDE_SUFFIX_VERIFY").as_deref(),
        Ok("1" | "true" | "on" | "TRUE" | "ON")
    ) {
        if std::env::var("GRIM_TEST_FORCE_SUFFIX_WIDTH").as_deref() == Ok("64") {
            64
        } else {
            32
        }
    } else {
        8
    };
    let max_q_rows: usize = std::env::var("GRIM_SPLITK_MAX_Q_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_splitk_max)
        .max(default_splitk_max);
    let alloc_h = max_q_rows * (num_heads as usize); // rows: max seq_len covered
    let need_out_bytes = SPLIT_K * alloc_h * (head_dim as usize) * std::mem::size_of::<f32>();
    let need_ms_bytes = SPLIT_K * alloc_h * std::mem::size_of::<f32>();
    let map =
        SPLITK_SCRATCH_POOL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = map.lock().unwrap();
    let skey = (
        dev_idx,
        crate::RocmDevice::shared(dev_idx).active_stream() as u64,
    );
    if let Some(&(_, _, _, cap)) = guard.get(&skey) {
        if cap >= need_out_bytes {
            return Ok(());
        }
    }
    let _g = crate::device::util::DeviceGuard::set(dev_idx as i32);
    let alloc_dev = |bytes: usize| -> Result<u64, crate::Error> {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { crate::hipMalloc(&mut ptr, bytes) };
        if rc != 0 {
            return Err(crate::Error::Backend(format!(
                "splitk_scratch: hipMalloc({bytes}) failed: {rc}"
            )));
        }
        Ok(ptr as u64)
    };
    let po_new = alloc_dev(need_out_bytes)?;
    let pm_new = alloc_dev(need_ms_bytes)?;
    let ps_new = alloc_dev(need_ms_bytes)?;
    guard.insert(skey, (po_new, pm_new, ps_new, need_out_bytes));
    Ok(())
}

/// Eager `F16` split-KV launcher for `seq_len = 1..=3` (used by `nextn` draft
/// steps and eager `M=1` decode). Reuses the tested `grim_qkv_attention_dev_f16_splitk`
/// kernel (whose last-arriving block combines the splits) with a per-device
/// 4-byte `total_dev` slot.
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_attention_eager_f16_splitk(
    dev: &crate::RocmDevice,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    o_ptr: u64,
    om_ptr: u64,
    os_ptr: u64,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    seq_len: i32,
    kv_seq_len: i32,
    inv_sqrt_d: f32,
    window_lo: i32,
    softcap: f32,
    alibi_ptr: u64,
    has_alibi: i32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    const SPLIT_K: usize = 64; // unified: 64 measured 2.3-3x faster than 8 (32k-131k KV)
    let Some((mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr)) =
        get_or_alloc_splitk_scratch(dev, num_heads as u32, head_dim as u32)?
    else {
        return Err(crate::Error::Backend(
            "eager splitk skipped during capture".into(),
        ));
    };
    static TOT_DEV_POOL: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, u64), u64>>,
    > = std::sync::OnceLock::new();
    let mut tot_ptr = {
        let map =
            TOT_DEV_POOL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut guard = map.lock().unwrap();
        let dev_idx = dev.ordinal();
        // Per (device, stream): see the sibling Q8_1 pool comment - a per-device
        // slot races concurrent callers' H2D against each other's kernels.
        let skey = (dev_idx, dev.active_stream() as u64);
        if let Some(&p) = guard.get(&skey) {
            p
        } else {
            let _g = crate::device::util::DeviceGuard::set(dev_idx as i32);
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe { crate::hipMalloc(&mut ptr, 4) };
            if rc != 0 {
                return Err(crate::Error::Backend(format!(
                    "eager splitk tot hipMalloc failed: {rc}"
                )));
            }
            let p = ptr as u64;
            guard.insert(skey, p);
            p
        }
    };
    let tot_val: i32 = kv_seq_len;
    let _g = crate::device::util::DeviceGuard::set(dev.ordinal() as i32);
    let rc = unsafe {
        crate::hipMemcpyAsync(
            tot_ptr as *mut std::ffi::c_void,
            &tot_val as *const i32 as *const std::ffi::c_void,
            4,
            crate::HipMemcpyKind::HostToDevice,
            dev.active_stream(),
        )
    };
    if rc != 0 {
        return Err(crate::Error::Backend(format!(
            "eager splitk tot H2D failed: {rc}"
        )));
    }
    let mut q_p = q_ptr;
    let mut k_p = k_ptr;
    let mut v_p = v_ptr;
    let mut o_p = o_ptr;
    let mut om_p = om_ptr;
    let mut os_p = os_ptr;
    let mut nh = num_heads;
    let mut nkv = num_kv_heads;
    let mut hd = head_dim;
    let mut sl = seq_len;
    let mut steps_i = 0i32;
    let mut isd = inv_sqrt_d;
    let mut wl = window_lo;
    let mut sc = softcap;
    let mut asl = alibi_ptr;
    let mut ha = has_alibi;
    let mut cap_rows_i = 0i32;
    let gqa_ok = head_dim == 256
        && num_kv_heads > 0
        && num_heads % num_kv_heads == 0
        && (num_heads / num_kv_heads) <= 6
        && seq_len >= 1
        && seq_len <= 8
        && window_lo <= 0
        && softcap <= 0.0
        && has_alibi == 0
        && crate::device::compute::small_m_policy::attn_splitk(
            crate::device::compute::small_m_policy::SplitkArm::Gqa,
        );
    let split_k: usize = if gqa_ok { 64 } else { SPLIT_K };
    let mut split_k_i = split_k as i32;
    let mut null_diag = 0u64;
    let total_h = (seq_len as usize) * (num_heads as usize);
    let mut total_h_i = total_h as i32;
    if gqa_ok {
        // grid.z tiles the query rows: each CTA still holds MAX_Q_PER_WAVE=3
        // slots (4 waves -> 12 rows), and ceil(n_q/12) CTAs cover seq_len>2
        // without raising register pressure (raising it regressed M=1/M=2).
        let q_tiles =
            (((nh as usize / nkv.max(1) as usize) * sl as usize).div_ceil(4 * 3)).max(1) as u32;
        dev.launch_compute_kernel(
            "grim_qkv_attention_dev_f16_gqa_splitk",
            crate::HipDim3::new(split_k as u32, nkv as u32, q_tiles),
            crate::HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut q_p),
                arg(&mut k_p),
                arg(&mut v_p),
                arg(&mut p_out_ptr),
                arg(&mut p_max_ptr),
                arg(&mut p_sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut sl),
                arg(&mut tot_ptr),
                arg(&mut steps_i),
                arg(&mut isd),
                arg(&mut split_k_i),
            ],
        )?;
        return dev.launch_compute_kernel(
            "grim_qkv_attention_splitk_combine",
            crate::HipDim3::new(total_h as u32, 1, 1),
            crate::HipDim3::new(hd as u32, 1, 1),
            &mut [
                arg(&mut p_out_ptr),
                arg(&mut p_max_ptr),
                arg(&mut p_sum_ptr),
                arg(&mut o_p),
                arg(&mut om_p),
                arg(&mut os_p),
                arg(&mut total_h_i),
                arg(&mut hd),
                arg(&mut split_k_i),
            ],
        );
    }
    dev.launch_compute_kernel(
        "grim_qkv_attention_dev_f16_splitk",
        crate::HipDim3::new(SPLIT_K as u32, nh as u32, sl as u32),
        crate::HipDim3::new(128, 1, 1),
        &mut [
            arg(&mut q_p),
            arg(&mut k_p),
            arg(&mut v_p),
            arg(&mut p_out_ptr),
            arg(&mut p_max_ptr),
            arg(&mut p_sum_ptr),
            arg(&mut o_p),
            arg(&mut om_p),
            arg(&mut os_p),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut wl),
            arg(&mut sc),
            arg(&mut asl),
            arg(&mut ha),
            arg(&mut cap_rows_i),
            arg(&mut split_k_i),
            arg(&mut null_diag),
        ],
    )
}

/// Phase 0A: Eager Q8_1 decode safety net routing `seq_len <= 2` through the exact same
/// `grim_qkv_attention_dev_q81_gqa_splitk` + `grim_qkv_attention_splitk_combine` path as `DecodeGraph`.
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_attention_eager_q81_gqa_splitk(
    dev: &crate::RocmDevice,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    o_ptr: u64,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    seq_len: i32,
    kv_seq_len: i32,
    inv_sqrt_d: f32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    // grim_qkv_attention_dev_q81_gqa_splitk hardcodes HD = 256; the batch
    // launcher validates this but the eager one relied on its caller.
    if head_dim != 256 {
        return Err(crate::Error::Backend(format!(
            "eager q81 splitk: head_dim must be 256 (kernel HD=256), got {head_dim}"
        )));
    }
    const SPLIT_K: usize = 64;
    let Some((mut p_out_ptr, mut p_max_ptr, mut p_sum_ptr)) =
        get_or_alloc_splitk_scratch(dev, num_heads as u32, head_dim as u32)?
    else {
        return Err(crate::Error::Backend(
            "eager q81 splitk skipped during capture".into(),
        ));
    };
    static Q81_TOT_DEV_POOL: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, u64), u64>>,
    > = std::sync::OnceLock::new();
    let mut tot_ptr = {
        let map = Q81_TOT_DEV_POOL
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut guard = map.lock().unwrap();
        let dev_idx = dev.ordinal();
        // Key by (device, stream): a per-device slot is shared by every caller,
        // so a second thread's H2D can land between the first's copy and its
        // kernel. Same stream is ordered; different streams need their own.
        let skey = (dev_idx, dev.active_stream() as u64);
        if let Some(&p) = guard.get(&skey) {
            p
        } else {
            let _g = crate::device::util::DeviceGuard::set(dev_idx as i32);
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe { crate::hipMalloc(&mut ptr, 4) };
            if rc != 0 {
                return Err(crate::Error::Backend(format!(
                    "eager q81 splitk tot hipMalloc failed: {rc}"
                )));
            }
            let p = ptr as u64;
            guard.insert(skey, p);
            p
        }
    };
    let tot_val: i32 = kv_seq_len;
    let _g = crate::device::util::DeviceGuard::set(dev.ordinal() as i32);
    let rc = unsafe {
        crate::hipMemcpyAsync(
            tot_ptr as *mut std::ffi::c_void,
            &tot_val as *const i32 as *const std::ffi::c_void,
            4,
            crate::HipMemcpyKind::HostToDevice,
            dev.active_stream(),
        )
    };
    if rc != 0 {
        return Err(crate::Error::Backend(format!(
            "eager q81 splitk tot H2D failed: {rc}"
        )));
    }
    let mut q_p = q_ptr;
    let mut k_p = k_ptr;
    let mut v_p = v_ptr;
    let mut o_p = o_ptr;
    let mut om_p: u64 = 0;
    let mut os_p: u64 = 0;
    let mut nh = num_heads;
    let mut nkv = num_kv_heads;
    let mut hd = head_dim;
    let mut sl = seq_len;
    let mut steps_i = 0i32;
    let mut isd = inv_sqrt_d;
    let mut split_k_i = SPLIT_K as i32;
    let total_h = (seq_len as usize) * (num_heads as usize);
    let mut total_h_i = total_h as i32;
    dev.launch_compute_kernel(
        "grim_qkv_attention_dev_q81_gqa_splitk",
        crate::HipDim3::new(
            SPLIT_K as u32,
            nkv as u32,
            // grid.z tiles the query rows: MAX_Q_PER_WAVE=3 x 8 waves = 24 rows
            // per CTA, so one CTA covers q_per_kv=6 up to seq_len=4. The extra
            // waves do not raise per-thread register pressure (that regressed
            // M=1/M=2 when MAX_Q_PER_WAVE was raised).
            (((nh as usize / nkv.max(1) as usize) * sl as usize).div_ceil(8 * 3)).max(1) as u32,
        ),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut q_p),
            arg(&mut k_p),
            arg(&mut v_p),
            arg(&mut p_out_ptr),
            arg(&mut p_max_ptr),
            arg(&mut p_sum_ptr),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut sl),
            arg(&mut tot_ptr),
            arg(&mut steps_i),
            arg(&mut isd),
            arg(&mut split_k_i),
        ],
    )?;
    dev.launch_compute_kernel(
        "grim_qkv_attention_splitk_combine",
        crate::HipDim3::new(total_h as u32, 1, 1),
        crate::HipDim3::new(hd as u32, 1, 1),
        &mut [
            arg(&mut p_out_ptr),
            arg(&mut p_max_ptr),
            arg(&mut p_sum_ptr),
            arg(&mut o_p),
            arg(&mut om_p),
            arg(&mut os_p),
            arg(&mut total_h_i),
            arg(&mut hd),
            arg(&mut split_k_i),
        ],
    )
}

#[cfg(test)]
mod kv_arena_dtype_tests {
    use super::kv_arena_f16;
    use grim_tensor::dtype::{ArithType, Storage};
    use grim_tensor::{CoreTensorOps, DType, Shape};

    fn gpu_dev() -> Option<crate::RocmDevice> {
        crate::RocmDevice::try_new(0).ok()
    }

    fn arena_of(dev: &crate::RocmDevice, arith: ArithType) -> Box<dyn grim_tensor::BackendStorage> {
        let shape = Shape::new(vec![4, 64]);
        let data = vec![0.5f32; 4 * 64];
        dev.from_cpu(
            &data,
            &shape,
            DType {
                arith,
                storage: Storage::Native,
            },
        )
        .unwrap()
    }

    /// Storage truth: uniform F32 or uniform F16 arenas are accepted
    /// regardless of `GRIM_F16_KV` (no env mutation here, so no races with
    /// parallel tests). Packed/quant storages fail loud — the dense kernels
    /// would reinterpret their bytes.
    #[test]
    fn kv_arena_dtype_storage_truth() {
        let Some(dev) = gpu_dev() else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        assert_eq!(
            kv_arena_f16(arena_of(&dev, ArithType::F32).as_ref(), "m3-test").unwrap(),
            false,
            "F32 arena must take the f32 leg"
        );
        assert_eq!(
            kv_arena_f16(arena_of(&dev, ArithType::F16).as_ref(), "m3-test").unwrap(),
            true,
            "F16 arena must take the f16 leg"
        );
    }

    /// The flag is an allocation hint, not a behavior switch: F32 arenas
    /// keep working with the flag ON, and F16 arenas with it OFF.
    #[test]
    fn kv_arena_dtype_ignores_env() {
        let Some(dev) = gpu_dev() else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        temp_env::with_var("GRIM_F16_KV", Some("1"), || {
            assert_eq!(
                kv_arena_f16(arena_of(&dev, ArithType::F32).as_ref(), "m3-test").unwrap(),
                false
            );
        });
        temp_env::with_var("GRIM_F16_KV", Some("0"), || {
            assert_eq!(
                kv_arena_f16(arena_of(&dev, ArithType::F16).as_ref(), "m3-test").unwrap(),
                true
            );
        });
    }

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }
    use super::{KvRingPolicy, arg, launch_qkv_attention_dev_batch};
    use grim_tensor::MemoryOps;

    #[test]
    fn f16_splitk_matches_serial_and_is_bitwise_deterministic() {
        let Some(dev) = gpu_dev() else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        use grim_tensor::Shape;
        use grim_tensor::dtype::DType;

        let num_heads = 24u32;
        let num_kv_heads = 4u32;
        let head_dim = 256u32;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let f32_dt = || DType::F32;
        let f16_dt = || DType::F16;

        let mut rng = 0x1234_5678_9abc_def0u64;
        for &(seq_len, kv_len) in &[
            (1u32, 19usize),
            (2, 19),
            (3, 19),
            (1, 517),
            (2, 517),
            (3, 517),
        ] {
            let q_n = (seq_len * num_heads * head_dim) as usize;
            let kv_n = kv_len * (num_kv_heads * head_dim) as usize;
            let q_host: Vec<f32> = (0..q_n).map(|_| lcg_f32(&mut rng) * 4.0).collect();
            let k_host: Vec<f32> = (0..kv_n).map(|_| lcg_f32(&mut rng) * 0.5).collect();
            let v_host: Vec<f32> = (0..kv_n).map(|_| lcg_f32(&mut rng) * 0.5).collect();

            let q_dev = dev
                .from_cpu(&q_host, &Shape::new(vec![q_n]), f32_dt())
                .unwrap();
            let k_dev = dev
                .from_cpu(&k_host, &Shape::new(vec![kv_n]), f16_dt())
                .unwrap();
            let v_dev = dev
                .from_cpu(&v_host, &Shape::new(vec![kv_n]), f16_dt())
                .unwrap();
            let tot_dev = dev
                .from_cpu(
                    &[f32::from_bits(kv_len as u32)],
                    &Shape::new(vec![1]),
                    f32_dt(),
                )
                .unwrap();
            let dummy = dev
                .from_cpu(&[0.0f32; 4], &Shape::new(vec![4]), f32_dt())
                .unwrap();
            let ms_n = (seq_len * num_heads) as usize;

            let run_once = |use_splitk: bool| -> Vec<f32> {
                let out_dev = dev
                    .from_cpu(&vec![0.0f32; q_n], &Shape::new(vec![q_n]), f32_dt())
                    .unwrap();
                let om_dev = dev
                    .from_cpu(&vec![0.0f32; ms_n], &Shape::new(vec![ms_n]), f32_dt())
                    .unwrap();
                let os_dev = dev
                    .from_cpu(&vec![0.0f32; ms_n], &Shape::new(vec![ms_n]), f32_dt())
                    .unwrap();
                let mut q_ptr = q_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut k_ptr = k_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut v_ptr = v_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut o_ptr = out_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut om_ptr = om_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut os_ptr = os_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut tot_ptr = tot_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut dum_ptr = dummy
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut nh = num_heads as i32;
                let mut nkv = num_kv_heads as i32;
                let mut hd = head_dim as i32;
                let mut sl = seq_len as i32;
                let mut steps_i = 0i32;
                let mut isd = inv_sqrt_d;
                let mut wl = 0i32;
                let mut sc = 0.0f32;
                let mut ha = 0i32;
                let mut cap = 0i32;
                if use_splitk {
                    launch_qkv_attention_dev_batch(
                        &dev,
                        q_dev.as_ref(),
                        k_dev.as_ref(),
                        v_dev.as_ref(),
                        out_dev.as_ref(),
                        om_dev.as_ref(),
                        os_dev.as_ref(),
                        tot_dev.as_ref(),
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        seq_len,
                        0,
                        inv_sqrt_d,
                        0,
                        0.0,
                        dummy.as_ref(),
                        0,
                        0,
                        dummy.as_ref(),
                        0,
                        1,
                        0,
                        KvRingPolicy::UNLIMITED,
                    )
                    .unwrap();
                } else {
                    let mut od = 0i32;
                    let mut fo = 0i32;
                    let mut batch_i = 1i32;
                    let mut slot_stride_i = 0i32;
                    let mut f16_flag = 1i32;
                    let mut fuse_gate = 0i32;
                    let mut ts = 0i32;
                    let mut tw = 0i32;
                    let grid_dim = crate::HipDim3::new(sl as u32, nh as u32, 1);
                    let block_dim = crate::HipDim3::new(128, 1, 1);
                    dev.launch_compute_kernel(
                        "grim_qkv_attention_dev",
                        grid_dim,
                        block_dim,
                        &mut [
                            arg(&mut q_ptr),
                            arg(&mut k_ptr),
                            arg(&mut v_ptr),
                            arg(&mut o_ptr),
                            arg(&mut om_ptr),
                            arg(&mut os_ptr),
                            arg(&mut nh),
                            arg(&mut nkv),
                            arg(&mut hd),
                            arg(&mut sl),
                            arg(&mut tot_ptr),
                            arg(&mut steps_i),
                            arg(&mut isd),
                            arg(&mut wl),
                            arg(&mut sc),
                            arg(&mut dum_ptr),
                            arg(&mut od),
                            arg(&mut fo),
                            arg(&mut dum_ptr),
                            arg(&mut ha),
                            arg(&mut batch_i),
                            arg(&mut slot_stride_i),
                            arg(&mut f16_flag),
                            arg(&mut cap),
                            // out_gate (unused when fuse_gate == 0) and fuse_gate,
                            // matching the kernel's last two parameters.
                            arg(&mut dum_ptr),
                            arg(&mut fuse_gate),
                            arg(&mut ts),
                            arg(&mut tw),
                        ],
                    )
                    .unwrap();
                }
                dev.synchronize();
                out_dev.to_cpu_vec_f32().unwrap()
            };

            let ref_out = run_once(false);
            let sk_out1 = run_once(true);
            let sk_out2 = run_once(true);
            assert_eq!(
                sk_out1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                sk_out2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "split-KV must be bitwise deterministic (seq_len={seq_len}, kv_len={kv_len})"
            );
            let max_err = ref_out
                .iter()
                .zip(sk_out1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[splitk-parity] seq_len={seq_len} kv_len={kv_len}: max_abs_err={max_err:.3e}"
            );
            assert!(
                max_err <= 1e-5,
                "split-KV vs serial max_abs_err={max_err} > 1e-5 (seq_len={seq_len}, kv_len={kv_len})"
            );
        }
    }

    fn pack_q81_bytes(src: &[f32]) -> Vec<u8> {
        assert!(src.len() % 32 == 0);
        let mut out = Vec::with_capacity((src.len() / 32) * 36);
        for blk in src.chunks(32) {
            let max_abs = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d_f16 = half::f16::from_f32(max_abs / 127.0);
            let d = d_f16.to_f32();
            let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut sum = 0.0f32;
            let mut codes = [0i8; 32];
            for (c, &x) in codes.iter_mut().zip(blk.iter()) {
                let q = (x * inv_d).round().clamp(-127.0, 127.0) as i8;
                *c = q;
                sum += (q as f32) * d;
            }
            out.extend_from_slice(&d_f16.to_bits().to_le_bytes());
            out.extend_from_slice(&half::f16::from_f32(sum).to_bits().to_le_bytes());
            for &c in &codes {
                out.push(c as u8);
            }
        }
        out
    }

    #[test]
    fn q81_splitk_matches_serial_and_is_bitwise_deterministic() {
        let Some(dev) = gpu_dev() else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        use grim_tensor::Shape;
        use grim_tensor::dtype::{ArithType, DType, Storage};

        let num_heads = 24u32;
        let num_kv_heads = 4u32;
        let head_dim = 256u32;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let u8_dt = DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        };

        let mut rng = 0x9876_5432_10fe_dcba_u64;
        for &(seq_len, kv_len) in &[
            (1u32, 19usize),
            (2, 19),
            (3, 19),
            (1, 517),
            (2, 517),
            (3, 517),
        ] {
            let q_n = (seq_len * num_heads * head_dim) as usize;
            let kv_n = kv_len * (num_kv_heads * head_dim) as usize;
            let q_host: Vec<f32> = (0..q_n).map(|_| lcg_f32(&mut rng) * 4.0).collect();
            let k_host: Vec<f32> = (0..kv_n).map(|_| lcg_f32(&mut rng) * 0.5).collect();
            let v_host: Vec<f32> = (0..kv_n).map(|_| lcg_f32(&mut rng) * 0.5).collect();
            let k_bytes = pack_q81_bytes(&k_host);
            let v_bytes = pack_q81_bytes(&v_host);

            let q_dev = dev
                .from_cpu(&q_host, &Shape::new(vec![q_n]), DType::F32)
                .unwrap();
            let k_dev = dev
                .from_cpu_bytes(&k_bytes, &Shape::new(vec![k_bytes.len()]), u8_dt.clone())
                .unwrap();
            let v_dev = dev
                .from_cpu_bytes(&v_bytes, &Shape::new(vec![v_bytes.len()]), u8_dt.clone())
                .unwrap();
            let tot_dev = dev
                .from_cpu(
                    &[f32::from_bits(kv_len as u32)],
                    &Shape::new(vec![1]),
                    DType::F32,
                )
                .unwrap();
            let dummy = dev
                .from_cpu(&[0.0f32; 4], &Shape::new(vec![4]), DType::F32)
                .unwrap();
            let ms_n = (seq_len * num_heads) as usize;

            let run_once = |use_splitk: bool| -> Vec<f32> {
                let out_dev = dev
                    .from_cpu(&vec![0.0f32; q_n], &Shape::new(vec![q_n]), DType::F32)
                    .unwrap();
                let om_dev = dev
                    .from_cpu(&vec![0.0f32; ms_n], &Shape::new(vec![ms_n]), DType::F32)
                    .unwrap();
                let os_dev = dev
                    .from_cpu(&vec![0.0f32; ms_n], &Shape::new(vec![ms_n]), DType::F32)
                    .unwrap();
                let mut q_ptr = q_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut k_ptr = k_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut v_ptr = v_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut o_ptr = out_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut om_ptr = om_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut os_ptr = os_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut tot_ptr = tot_dev
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut dum_ptr = dummy
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .unwrap()
                    .device_ptr
                    .unwrap();
                let mut nh = num_heads as i32;
                let mut nkv = num_kv_heads as i32;
                let mut hd = head_dim as i32;
                let mut sl = seq_len as i32;
                let mut steps_i = 0i32;
                let mut isd = inv_sqrt_d;
                let mut wl = 0i32;
                let mut sc = 0.0f32;
                let mut ha = 0i32;
                let mut slot_stride_i = 0i32;
                let mut cap = 0i32;
                if use_splitk {
                    const SPLIT_K: usize = 8;
                    let total_h = (seq_len * num_heads) as usize;
                    let po_dev = dev
                        .from_cpu(
                            &vec![0.0f32; SPLIT_K * total_h * head_dim as usize],
                            &Shape::new(vec![SPLIT_K * total_h * head_dim as usize]),
                            DType::F32,
                        )
                        .unwrap();
                    let pm_dev = dev
                        .from_cpu(
                            &vec![0.0f32; SPLIT_K * total_h],
                            &Shape::new(vec![SPLIT_K * total_h]),
                            DType::F32,
                        )
                        .unwrap();
                    let ps_dev = dev
                        .from_cpu(
                            &vec![0.0f32; SPLIT_K * total_h],
                            &Shape::new(vec![SPLIT_K * total_h]),
                            DType::F32,
                        )
                        .unwrap();
                    let mut po_ptr = po_dev
                        .as_any()
                        .downcast_ref::<crate::memory::storage::RocmStorage>()
                        .unwrap()
                        .device_ptr
                        .unwrap();
                    let mut pm_ptr = pm_dev
                        .as_any()
                        .downcast_ref::<crate::memory::storage::RocmStorage>()
                        .unwrap()
                        .device_ptr
                        .unwrap();
                    let mut ps_ptr = ps_dev
                        .as_any()
                        .downcast_ref::<crate::memory::storage::RocmStorage>()
                        .unwrap()
                        .device_ptr
                        .unwrap();
                    let mut split_k_i = SPLIT_K as i32;
                    dev.launch_compute_kernel(
                        "grim_qkv_attention_dev_q81_splitk",
                        crate::HipDim3::new(SPLIT_K as u32, nh as u32, seq_len),
                        crate::HipDim3::new(128, 1, 1),
                        &mut [
                            arg(&mut q_ptr),
                            arg(&mut k_ptr),
                            arg(&mut v_ptr),
                            arg(&mut po_ptr),
                            arg(&mut pm_ptr),
                            arg(&mut ps_ptr),
                            arg(&mut nh),
                            arg(&mut nkv),
                            arg(&mut hd),
                            arg(&mut tot_ptr),
                            arg(&mut steps_i),
                            arg(&mut isd),
                            arg(&mut wl),
                            arg(&mut sc),
                            arg(&mut dum_ptr),
                            arg(&mut ha),
                            arg(&mut slot_stride_i),
                            arg(&mut cap),
                            arg(&mut split_k_i),
                        ],
                    )
                    .unwrap();
                    let mut total_h_i = total_h as i32;
                    dev.launch_compute_kernel(
                        "grim_qkv_attention_splitk_combine",
                        crate::HipDim3::new(total_h as u32, 1, 1),
                        crate::HipDim3::new(hd as u32, 1, 1),
                        &mut [
                            arg(&mut po_ptr),
                            arg(&mut pm_ptr),
                            arg(&mut ps_ptr),
                            arg(&mut o_ptr),
                            arg(&mut om_ptr),
                            arg(&mut os_ptr),
                            arg(&mut total_h_i),
                            arg(&mut hd),
                            arg(&mut split_k_i),
                        ],
                    )
                    .unwrap();
                } else {
                    let mut od = 0i32;
                    let mut fo = 0i32;
                    let mut batch_i = 1i32;
                    dev.launch_compute_kernel(
                        "grim_qkv_attention_dev_q81",
                        crate::HipDim3::new(sl as u32, nh as u32, 1),
                        crate::HipDim3::new(128, 1, 1),
                        &mut [
                            arg(&mut q_ptr),
                            arg(&mut k_ptr),
                            arg(&mut v_ptr),
                            arg(&mut o_ptr),
                            arg(&mut om_ptr),
                            arg(&mut os_ptr),
                            arg(&mut nh),
                            arg(&mut nkv),
                            arg(&mut hd),
                            arg(&mut sl),
                            arg(&mut tot_ptr),
                            arg(&mut steps_i),
                            arg(&mut isd),
                            arg(&mut wl),
                            arg(&mut sc),
                            arg(&mut dum_ptr),
                            arg(&mut od),
                            arg(&mut fo),
                            arg(&mut dum_ptr),
                            arg(&mut ha),
                            arg(&mut batch_i),
                            arg(&mut slot_stride_i),
                            arg(&mut cap),
                        ],
                    )
                    .unwrap();
                }
                dev.synchronize();
                out_dev.to_cpu_vec_f32().unwrap()
            };

            let ref_out = run_once(false);
            let sk_out1 = run_once(true);
            let sk_out2 = run_once(true);
            assert_eq!(
                sk_out1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                sk_out2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "Q8_1 split-KV must be bitwise deterministic (seq_len={seq_len}, kv_len={kv_len})"
            );
            let max_err = ref_out
                .iter()
                .zip(sk_out1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[q81-splitk-parity] seq_len={seq_len} kv_len={kv_len}: max_abs_err={max_err:.3e}"
            );
            assert!(
                max_err <= 1e-5,
                "Q8_1 split-KV vs serial max_abs_err={max_err} > 1e-5 (seq_len={seq_len}, kv_len={kv_len})"
            );
        }
    }

    #[test]
    fn kv_f16_vs_q81_real_kernel_against_f32_ref() {
        let Some(dev) = gpu_dev() else {
            eprintln!("[SKIP] requires GPU");
            return;
        };
        // Serialize with the other GPU tests in this binary: without it this
        // test failed only under the parallel suite and passed alone.
        let _lock = crate::device::util::gpu_test_lock();
        use grim_tensor::Shape;
        use grim_tensor::dtype::{ArithType, DType, Storage};

        let num_heads = 24u32;
        let num_kv_heads = 4u32;
        let head_dim = 256u32;
        let kv_len = 517usize;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let u8_dt = DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        };

        let mut rng = 0xfeed_face_cafe_babeu64;
        let q_n = (num_heads * head_dim) as usize;
        let kv_n = kv_len * (num_kv_heads * head_dim) as usize;
        let q_host: Vec<f32> = (0..q_n).map(|_| lcg_f32(&mut rng) * 4.0).collect();
        let mut gen_kv = || -> Vec<f32> {
            (0..kv_n)
                .map(|i| {
                    let v = lcg_f32(&mut rng);
                    if i % 97 == 0 { v * 12.0 } else { v * 0.5 }
                })
                .collect()
        };
        let k_f32_host = gen_kv();
        let v_f32_host = gen_kv();
        let k_q81_bytes = pack_q81_bytes(&k_f32_host);
        let v_q81_bytes = pack_q81_bytes(&v_f32_host);

        let q_dev = dev
            .from_cpu(&q_host, &Shape::new(vec![q_n]), DType::F32)
            .unwrap();
        let tot_dev = dev
            .from_cpu(
                &[f32::from_bits(kv_len as u32)],
                &Shape::new(vec![1]),
                DType::F32,
            )
            .unwrap();
        let dummy = dev
            .from_cpu(&[0.0f32; 4], &Shape::new(vec![4]), DType::F32)
            .unwrap();

        // 1. Reference: real F32 KV kernel (`grim_qkv_attention_dev`, f16_flag=0)
        let ref_out = {
            let k_dev = dev
                .from_cpu(&k_f32_host, &Shape::new(vec![kv_n]), DType::F32)
                .unwrap();
            let v_dev = dev
                .from_cpu(&v_f32_host, &Shape::new(vec![kv_n]), DType::F32)
                .unwrap();
            let out_dev = dev
                .from_cpu(&vec![0.0f32; q_n], &Shape::new(vec![q_n]), DType::F32)
                .unwrap();
            let om_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            let os_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            launch_qkv_attention_dev_batch(
                &dev,
                q_dev.as_ref(),
                k_dev.as_ref(),
                v_dev.as_ref(),
                out_dev.as_ref(),
                om_dev.as_ref(),
                os_dev.as_ref(),
                tot_dev.as_ref(),
                num_heads,
                num_kv_heads,
                head_dim,
                1,
                0,
                inv_sqrt_d,
                0,
                0.0,
                dummy.as_ref(),
                0,
                0,
                dummy.as_ref(),
                0,
                1,
                0,
                KvRingPolicy::UNLIMITED,
            )
            .unwrap();
            dev.synchronize();
            out_dev.to_cpu_vec_f32().unwrap()
        };

        // 2. Real F16 split-KV kernel
        let f16_out = {
            let k_dev = dev
                .from_cpu(&k_f32_host, &Shape::new(vec![kv_n]), DType::F16)
                .unwrap();
            let v_dev = dev
                .from_cpu(&v_f32_host, &Shape::new(vec![kv_n]), DType::F16)
                .unwrap();
            let out_dev = dev
                .from_cpu(&vec![0.0f32; q_n], &Shape::new(vec![q_n]), DType::F32)
                .unwrap();
            let om_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            let os_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            launch_qkv_attention_dev_batch(
                &dev,
                q_dev.as_ref(),
                k_dev.as_ref(),
                v_dev.as_ref(),
                out_dev.as_ref(),
                om_dev.as_ref(),
                os_dev.as_ref(),
                tot_dev.as_ref(),
                num_heads,
                num_kv_heads,
                head_dim,
                1,
                0,
                inv_sqrt_d,
                0,
                0.0,
                dummy.as_ref(),
                0,
                0,
                dummy.as_ref(),
                0,
                1,
                0,
                KvRingPolicy::UNLIMITED,
            )
            .unwrap();
            dev.synchronize();
            out_dev.to_cpu_vec_f32().unwrap()
        };

        // 3. Real Q8_1 split-KV kernel (packed 36-byte Q8_1 blocks decoded on GPU)
        let q81_out = {
            const SPLIT_K: usize = 8;
            let k_dev = dev
                .from_cpu_bytes(
                    &k_q81_bytes,
                    &Shape::new(vec![k_q81_bytes.len()]),
                    u8_dt.clone(),
                )
                .unwrap();
            let v_dev = dev
                .from_cpu_bytes(
                    &v_q81_bytes,
                    &Shape::new(vec![v_q81_bytes.len()]),
                    u8_dt.clone(),
                )
                .unwrap();
            let out_dev = dev
                .from_cpu(&vec![0.0f32; q_n], &Shape::new(vec![q_n]), DType::F32)
                .unwrap();
            let om_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            let os_dev = dev
                .from_cpu(
                    &vec![0.0f32; num_heads as usize],
                    &Shape::new(vec![num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            let po_dev = dev
                .from_cpu(
                    &vec![0.0f32; SPLIT_K * q_n],
                    &Shape::new(vec![SPLIT_K * q_n]),
                    DType::F32,
                )
                .unwrap();
            let pm_dev = dev
                .from_cpu(
                    &vec![0.0f32; SPLIT_K * num_heads as usize],
                    &Shape::new(vec![SPLIT_K * num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            let ps_dev = dev
                .from_cpu(
                    &vec![0.0f32; SPLIT_K * num_heads as usize],
                    &Shape::new(vec![SPLIT_K * num_heads as usize]),
                    DType::F32,
                )
                .unwrap();
            let mut q_ptr = q_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut k_ptr = k_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut v_ptr = v_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut po_ptr = po_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut pm_ptr = pm_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut ps_ptr = ps_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut o_ptr = out_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut om_ptr = om_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut os_ptr = os_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut tot_ptr = tot_dev
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut dum_ptr = dummy
                .as_any()
                .downcast_ref::<crate::memory::storage::RocmStorage>()
                .unwrap()
                .device_ptr
                .unwrap();
            let mut nh = num_heads as i32;
            let mut nkv = num_kv_heads as i32;
            let mut hd = head_dim as i32;
            let mut steps_i = 0i32;
            let mut isd = inv_sqrt_d;
            let mut wl = 0i32;
            let mut sc = 0.0f32;
            let mut ha = 0i32;
            let mut slot_stride_i = 0i32;
            let mut cap = 0i32;
            let mut split_k_i = SPLIT_K as i32;
            dev.launch_compute_kernel(
                "grim_qkv_attention_dev_q81_splitk",
                crate::HipDim3::new(SPLIT_K as u32, nh as u32, 1),
                crate::HipDim3::new(128, 1, 1),
                &mut [
                    arg(&mut q_ptr),
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut po_ptr),
                    arg(&mut pm_ptr),
                    arg(&mut ps_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut tot_ptr),
                    arg(&mut steps_i),
                    arg(&mut isd),
                    arg(&mut wl),
                    arg(&mut sc),
                    arg(&mut dum_ptr),
                    arg(&mut ha),
                    arg(&mut slot_stride_i),
                    arg(&mut cap),
                    arg(&mut split_k_i),
                ],
            )
            .unwrap();
            dev.launch_compute_kernel(
                "grim_qkv_attention_splitk_combine",
                crate::HipDim3::new(nh as u32, 1, 1),
                crate::HipDim3::new(hd as u32, 1, 1),
                &mut [
                    arg(&mut po_ptr),
                    arg(&mut pm_ptr),
                    arg(&mut ps_ptr),
                    arg(&mut o_ptr),
                    arg(&mut om_ptr),
                    arg(&mut os_ptr),
                    arg(&mut nh),
                    arg(&mut hd),
                    arg(&mut split_k_i),
                ],
            )
            .unwrap();
            dev.synchronize();
            out_dev.to_cpu_vec_f32().unwrap()
        };

        let metrics = |out: &[f32]| -> (f64, f32) {
            let mut max_err = 0.0f32;
            let mut mse = 0.0f64;
            for (a, b) in ref_out.iter().zip(out.iter()) {
                let d = (a - b).abs();
                if d > max_err {
                    max_err = d;
                }
                mse += (d as f64) * (d as f64);
            }
            ((mse / ref_out.len() as f64).sqrt(), max_err)
        };
        let (f16_rmse, f16_max) = metrics(&f16_out);
        let (q81_rmse, q81_max) = metrics(&q81_out);
        eprintln!(
            "[kv-f32-ref] F16 split-KV vs F32: rmse={f16_rmse:.6e}  max_abs_err={f16_max:.6e}"
        );
        eprintln!(
            "[kv-f32-ref] Q8_1 split-KV vs F32: rmse={q81_rmse:.6e}  max_abs_err={q81_max:.6e}"
        );
        assert!(f16_rmse < 5e-4, "F16 KV RMSE {f16_rmse} too high vs F32");
        assert!(q81_rmse < 5e-3, "Q8_1 KV RMSE {q81_rmse} too high vs F32");
        assert!(
            f16_rmse < q81_rmse,
            "expected F16 RMSE ({f16_rmse}) < Q8_1 RMSE ({q81_rmse})"
        );
    }

    #[test]
    fn int8_device_total_publishes_lse_inputs() {
        // Guard the tiered-cache prerequisite: the int8 device-total kernel
        // must publish its log-normalizer inputs or an INT8 side region cannot
        // be merged with the main cache.
        assert!(
            crate::kernels::qkv_attention::KERNEL_SOURCE
                .contains("out_max[slot * num_heads + h] = m_final"),
            "int8 attention must publish out_max for LSE merge"
        );
        assert!(
            crate::kernels::qkv_attention::KERNEL_SOURCE
                .contains("out_sum[slot * num_heads + h] = sum_final"),
            "int8 attention must publish out_sum for LSE merge"
        );
    }
}

/// Device-row KV append for decode-graph replay: copies `seq` f32 rows of K and
/// V into the arena at the row held in `scalars[1]` (the stepped cache_offset),
/// so a captured graph appends at the live position instead of the capture-time
/// one. `dst_cap_rows` is only used to validate the target range.
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_append_f32_devidx(
    dev: &crate::RocmDevice,
    k_src: &dyn BackendStorage,
    v_src: &dyn BackendStorage,
    k_dst: &dyn BackendStorage,
    v_dst: &dyn BackendStorage,
    scalars_ptr: u64,
    dst_cap_rows: usize,
    stride: usize,
    seq: usize,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    use crate::memory::storage::RocmStorage;
    let grab = |s: &dyn BackendStorage, name: &str| -> Result<u64, crate::Error> {
        s.as_any()
            .downcast_ref::<RocmStorage>()
            .and_then(|r| r.device_ptr)
            .ok_or_else(|| {
                crate::Error::Backend(format!("kv_append_devidx: {name} not a GPU buffer"))
            })
    };
    if scalars_ptr == 0 {
        return Err(crate::Error::Backend(
            "kv_append_devidx: null scalars".into(),
        ));
    }
    let mut ksp = grab(k_src, "k_src")?;
    let mut vsp = grab(v_src, "v_src")?;
    let mut kdp = grab(k_dst, "k_dst")?;
    let mut vdp = grab(v_dst, "v_dst")?;
    let mut scp = scalars_ptr;
    let mut stride_i = stride as i32;
    let mut seq_i = seq as i32;
    if seq > dst_cap_rows {
        return Err(crate::Error::Backend(format!(
            "kv_append_devidx: seq {seq} exceeds arena cap {dst_cap_rows}"
        )));
    }
    let _dg = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    for (name, p) in [
        ("k_src", ksp),
        ("v_src", vsp),
        ("k_dst", kdp),
        ("v_dst", vdp),
        ("scalars", scp),
    ] {
        crate::device::util::residency_check_raw_ptr(name, p, dev.ordinal as usize)?;
    }
    let grid = crate::HipDim3::new(seq.max(1) as u32, 1, 1);
    let block = crate::HipDim3::new(256, 1, 1);
    dev.launch_compute_kernel(
        "grim_kv_append_f32_devidx",
        grid,
        block,
        &mut [
            arg(&mut ksp),
            arg(&mut vsp),
            arg(&mut kdp),
            arg(&mut vdp),
            arg(&mut scp),
            arg(&mut stride_i),
            arg(&mut seq_i),
        ],
    )
}
