//! openset P1.2: Canonical-order 1024-key chunked online-softmax attention.
//!
//! Keys are partitioned into fixed absolute chunks of `CANONICAL_CHUNK = 1024`
//! and tiles of `CANONICAL_TILE = 32`. Chunk partials `(m, l, O)` are merged
//! strictly in ascending chunk index so single-token decode, k-token verify,
//! and batched prefill produce **bit-identical (0 ULP)** outputs.

pub const CANONICAL_CHUNK: usize = 1024;
pub const CANONICAL_TILE: usize = 32;

#[derive(Debug, Clone)]
pub struct ChunkPartial {
    pub m: f32,
    pub l: f32,
    pub o: Vec<f32>,
}

/// Merge two chunk partials in canonical ascending order.
pub fn merge_chunk_partials(acc: &mut ChunkPartial, next: &ChunkPartial) {
    if next.l == 0.0 {
        return;
    }
    if acc.l == 0.0 {
        *acc = next.clone();
        return;
    }
    let m_new = acc.m.max(next.m);
    let a = (acc.m - m_new).exp();
    let b = (next.m - m_new).exp();
    acc.m = m_new;
    acc.l = acc.l * a + next.l * b;
    for (dst, &src) in acc.o.iter_mut().zip(next.o.iter()) {
        *dst = *dst * a + src * b;
    }
}

/// Compute one canonical chunk `[c_start, c_end)` in fixed `CANONICAL_TILE`-key tiles.
fn eval_chunk(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dk: usize,
    dv: usize,
    scale: f32,
    c_start: usize,
    c_end: usize,
) -> ChunkPartial {
    let mut part = ChunkPartial {
        m: f32::NEG_INFINITY,
        l: 0.0,
        o: vec![0.0f32; dv],
    };
    let mut t_start = c_start;
    while t_start < c_end {
        let t_end = (t_start + CANONICAL_TILE).min(c_end);
        let mut scores = [0.0f32; CANONICAL_TILE];
        let mut tile_m = f32::NEG_INFINITY;
        for (ti, pos) in (t_start..t_end).enumerate() {
            let k_row = &k[pos * dk..(pos + 1) * dk];
            let mut dot = 0.0f32;
            for d in 0..dk {
                dot += q[d] * k_row[d];
            }
            let s = dot * scale;
            scores[ti] = s;
            if s > tile_m {
                tile_m = s;
            }
        }
        let m_new = part.m.max(tile_m);
        let corr = if part.l > 0.0 {
            (part.m - m_new).exp()
        } else {
            0.0
        };
        part.l *= corr;
        for o in &mut part.o {
            *o *= corr;
        }
        for (ti, pos) in (t_start..t_end).enumerate() {
            let p = (scores[ti] - m_new).exp();
            part.l += p;
            let v_row = &v[pos * dv..(pos + 1) * dv];
            for d in 0..dv {
                part.o[d] += p * v_row[d];
            }
        }
        part.m = m_new;
        t_start = t_end;
    }
    part
}

/// Canonical attention for a single query row `q[dk]` over `n_keys` K/V rows.
pub fn canonical_attn_row(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_keys: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Vec<f32> {
    let mut acc = ChunkPartial {
        m: f32::NEG_INFINITY,
        l: 0.0,
        o: vec![0.0f32; dv],
    };
    let mut c_start = 0usize;
    while c_start < n_keys {
        let c_end = (c_start + CANONICAL_CHUNK).min(n_keys);
        let part = eval_chunk(q, k, v, dk, dv, scale, c_start, c_end);
        merge_chunk_partials(&mut acc, &part);
        c_start = c_end;
    }
    if acc.l > 0.0 {
        let inv_l = 1.0 / acc.l;
        for o in &mut acc.o {
            *o *= inv_l;
        }
    }
    acc.o
}

/// Canonical batched attention for `m_queries` rows; every row `r` is bit-identical
/// to `canonical_attn_row(&q[r*dk..(r+1)*dk], ...)`.
pub fn canonical_attn_batch(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    m_queries: usize,
    n_keys: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(m_queries * dv);
    for r in 0..m_queries {
        let row = canonical_attn_row(
            &q[r * dk..(r + 1) * dk],
            k,
            v,
            n_keys,
            dk,
            dv,
            scale,
        );
        out.extend_from_slice(&row);
    }
    out
}
