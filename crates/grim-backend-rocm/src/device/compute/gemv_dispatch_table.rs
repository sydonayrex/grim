//! Measured per-arch GEMV variant dispatch table (astrum P2).
//!
//! Converts the existing GEMV variant zoo into a generated, data-driven dispatch
//! decision. Default OFF: when `GRIM_ASTRUM_GEMV_TABLE` is unset/unloadable, or on
//! any miss, dispatch returns `Plain` so existing heuristics (bit-identical
//! default behavior) run unchanged.
//!
//! Rust-only dispatch — no HIP kernel source is modified by this module.

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// GEMV kernel variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GemvVariant {
    Plain,
    RowsR2,
    Prefetch,
    PrefetchR2,
    KGroupSkip,
    /// Route the matmul to the `mmq_rdna` engine instead of a dot4 GEMV.
    Mmq,
}

/// Bucket an M value for the table: exact up to 16, then the next power of
/// two. Decode shapes are small and few; prefill shapes only need the order of
/// magnitude to classify.
pub fn bucket_tokens(m: usize) -> u32 {
    if m <= 16 {
        m as u32
    } else {
        m.next_power_of_two() as u32
    }
}

/// Class of the K extent in quant blocks: 0 = < 64, 1 = 64..255, 2 = >= 256.
/// The reference PQ/ternary kernels switch their tile at these boundaries.
pub fn k_blocks_class(k: usize, block_elems: usize) -> u32 {
    let blocks = k / block_elems.max(1);
    if blocks < 64 {
        0
    } else if blocks < 256 {
        1
    } else {
        2
    }
}

/// Predicate over a raw K block count: `min`/`max` are inclusive bounds and
/// `multiple_of` requires divisibility. An empty range matches everything.
///
/// Entries in the table may constrain their context with a range instead of a
/// class, so one entry can express "K blocks are a multiple of 8 and at least
/// 64" without enumerating classes.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct KeyRange {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiple_of: Option<u32>,
}

impl KeyRange {
    /// True when `v` satisfies every present constraint.
    ///
    /// `multiple_of = 0` is an impossible constraint (matches nothing) rather
    /// than a division-by-zero or a silent "matches everything".
    pub fn matches(&self, v: u32) -> bool {
        self.min.is_none_or(|min| v >= min)
            && self.max.is_none_or(|max| v <= max)
            && self.multiple_of.is_none_or(|m| m != 0 && v % m == 0)
    }

    /// Exact point range, used when a key's raw value becomes an entry.
    pub fn exactly(v: u32) -> Self {
        Self {
            min: Some(v),
            max: Some(v),
            multiple_of: None,
        }
    }
}

/// Dispatch key for a GEMV call.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemvKey {
    pub quant: String,
    pub arch: String,
    /// Bucketed token count (see [`bucket_tokens`]).
    pub tokens: u32,
    /// Row-count class: 0 = <1024 rows, 1 = >=1024 rows.
    pub rows_class: u32,
    /// Backend the measurement came from ("rocm", "cuda", ...). Empty = any.
    #[serde(default)]
    pub backend: String,
    /// K-blocks class (see [`k_blocks_class`]); `None` = any.
    #[serde(default)]
    pub k_blocks_class: Option<u32>,
    /// Raw K block count; `None` = not constrained. Entries match this with a
    /// [`KeyRange`], the finer successor of `k_blocks_class`.
    #[serde(default)]
    pub k_blocks: Option<u32>,
    /// Occupancy class of the measured kernel (see
    /// [`crate::device::occupancy::occupancy_class`]); `None` = not
    /// constrained.
    #[serde(default)]
    pub waves_class: Option<u32>,
}

impl GemvKey {
    pub fn new(
        quant: impl Into<String>,
        arch: impl Into<String>,
        tokens: u32,
        n_rows: usize,
    ) -> Self {
        Self {
            quant: quant.into(),
            arch: arch.into(),
            tokens: bucket_tokens(tokens as usize),
            rows_class: if n_rows >= 1024 { 1 } else { 0 },
            backend: String::new(),
            k_blocks_class: None,
            k_blocks: None,
            waves_class: None,
        }
    }

    /// Constrain the key to one backend.
    pub fn with_backend(mut self, backend: impl Into<String>) -> Self {
        self.backend = backend.into();
        self
    }

    /// Constrain the key to one K-blocks class and raw K block count.
    pub fn with_k_blocks(mut self, k: usize, block_elems: usize) -> Self {
        self.k_blocks_class = Some(k_blocks_class(k, block_elems));
        self.k_blocks = Some((k / block_elems.max(1)) as u32);
        self
    }

    /// Constrain the key to the occupancy class of a measured kernel.
    pub fn with_residency(mut self, residency: &crate::device::occupancy::Residency) -> Self {
        self.waves_class = Some(crate::device::occupancy::occupancy_class(residency));
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TableEntry {
    quant: String,
    tokens: u32,
    rows_class: u32,
    /// `None` = any backend (older tables had no backend field).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backend: Option<String>,
    /// `None` = any K-blocks class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    k_blocks_class: Option<u32>,
    /// `None` = any K block count. Predicate form of `k_blocks_class`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    k_blocks: Option<KeyRange>,
    /// `None` = any occupancy class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    waves_class: Option<u32>,
    variant: GemvVariant,
    speedup: f64,
    /// False for an entry that records "the default won" rather than a win.
    #[serde(default = "default_measured")]
    measured: bool,
}

fn default_measured() -> bool {
    true
}

/// Measured GEMV dispatch table for one arch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GemvTable {
    pub arch: String,
    #[serde(default)]
    entries: Vec<TableEntry>,
}

impl GemvTable {
    /// Persist the table as JSON (the inverse of [`load_gemv_table`]).
    pub fn save_json(&self, path: &str) -> std::io::Result<()> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, text)
    }

    /// Construct a table (convenience for tests).
    pub fn from_entries(
        arch: impl Into<String>,
        entries: Vec<(GemvKey, GemvVariant, f64)>,
    ) -> Self {
        Self {
            arch: arch.into(),
            entries: entries
                .into_iter()
                .map(|(k, variant, speedup)| TableEntry {
                    quant: k.quant,
                    tokens: k.tokens,
                    rows_class: k.rows_class,
                    backend: if k.backend.is_empty() {
                        None
                    } else {
                        Some(k.backend)
                    },
                    k_blocks_class: k.k_blocks_class,
                    k_blocks: k.k_blocks.map(KeyRange::exactly),
                    waves_class: k.waves_class,
                    variant,
                    speedup,
                    measured: true,
                })
                .collect(),
        }
    }
}

// Allow the tuple-style construction used by the plan's test sketch.
impl GemvTable {
    #[allow(clippy::type_complexity)]
    pub fn new(arch: String, entries: Vec<(GemvKey, GemvVariant, f64)>) -> Self {
        Self::from_entries(arch, entries)
    }
}

// Support `GemvTable { arch, entries: vec![(key, variant, speedup)] }` style by
// implementing From via a helper macro-free path: tests should prefer
// `GemvTable::from_entries`, but keep the struct fields public.
impl From<(GemvKey, GemvVariant, f64)> for TableEntry {
    fn from((k, variant, speedup): (GemvKey, GemvVariant, f64)) -> Self {
        Self {
            quant: k.quant,
            tokens: k.tokens,
            rows_class: k.rows_class,
            backend: if k.backend.is_empty() {
                None
            } else {
                Some(k.backend)
            },
            k_blocks_class: k.k_blocks_class,
            k_blocks: k.k_blocks.map(KeyRange::exactly),
            waves_class: k.waves_class,
            variant,
            speedup,
            measured: true,
        }
    }
}

/// How many context fields an entry constrains. A more specific entry wins
/// over a wildcard one when both match.
fn entry_specificity(e: &TableEntry) -> u32 {
    e.backend.is_some() as u32
        + e.k_blocks_class.is_some() as u32
        + e.k_blocks.is_some() as u32
        + e.waves_class.is_some() as u32
}

/// Lookup a variant in `table` for `key`.
///
/// All matching entries are considered and the most specific one wins (ties
/// keep file order). Any mismatch -> `Plain`.
pub fn lookup_variant(table: &GemvTable, key: &GemvKey) -> GemvVariant {
    if !table.arch.eq_ignore_ascii_case(&key.arch) {
        return GemvVariant::Plain;
    }
    let mut best: Option<&TableEntry> = None;
    for e in &table.entries {
        let matches = e.quant.eq_ignore_ascii_case(&key.quant)
            && e.tokens == key.tokens
            && e.rows_class == key.rows_class
            // An entry without context fields is a wildcard; a key without
            // them accepts any entry.
            && e.backend.as_ref().map_or(true, |b| {
                key.backend.is_empty() || b.eq_ignore_ascii_case(&key.backend)
            })
            && e.k_blocks_class
                .map_or(true, |kc| key.k_blocks_class.is_none_or(|kk| kk == kc))
            && e.k_blocks
                .as_ref()
                .map_or(true, |range| key.k_blocks.is_none_or(|kb| range.matches(kb)))
            && e.waves_class
                .map_or(true, |wc| key.waves_class.is_none_or(|kk| kk == wc));
        if matches && best.is_none_or(|b| entry_specificity(e) > entry_specificity(b)) {
            best = Some(e);
        }
    }
    best.map(|e| e.variant).unwrap_or(GemvVariant::Plain)
}

/// Variant for one call, or `Plain` when no table is loaded.
///
/// `arch` is the device's GCN target string, `rows` the weight row count (the
/// key's rows class). Thin wrapper over [`current_variant`] so every format's
/// launcher builds the same key.
pub fn variant_for(arch: &str, quant: &str, m: usize, rows: usize) -> GemvVariant {
    current_variant(&GemvKey::new(quant, arch, m as u32, rows))
}

/// [`variant_for_k`] with the candidate kernel's occupancy class, so an entry
/// measured in one occupancy regime does not match a call in another.
pub fn variant_for_residency(
    arch: &str,
    quant: &str,
    m: usize,
    rows: usize,
    k: usize,
    block_elems: usize,
    residency: &crate::device::occupancy::Residency,
) -> GemvVariant {
    let mut key = if block_elems == 0 {
        GemvKey::new(quant, arch, m as u32, rows)
    } else {
        GemvKey::new(quant, arch, m as u32, rows).with_k_blocks(k, block_elems)
    };
    key = key.with_residency(residency);
    current_variant(&key)
}

/// [`variant_for`] with the raw K extent, so table entries can match on a
/// [`KeyRange`] over K block counts.
pub fn variant_for_k(
    arch: &str,
    quant: &str,
    m: usize,
    rows: usize,
    k: usize,
    block_elems: usize,
) -> GemvVariant {
    let key = if block_elems == 0 {
        GemvKey::new(quant, arch, m as u32, rows)
    } else {
        GemvKey::new(quant, arch, m as u32, rows).with_k_blocks(k, block_elems)
    };
    current_variant(&key)
}

/// Load a GEMV dispatch table from JSON.
pub fn load_gemv_table(path: &str) -> Option<GemvTable> {
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str::<GemvTable>(&text) {
        Ok(t) => {
            eprintln!(
                "[astrum] gemv dispatch table: {path} (arch={}, {} entries)",
                t.arch,
                t.entries.len()
            );
            Some(t)
        }
        Err(e) => {
            eprintln!("[astrum] gemv dispatch table load failed ({path}): {e}");
            None
        }
    }
}

static GEMV_TABLE: OnceLock<Option<GemvTable>> = OnceLock::new();

/// Env-gated variant lookup. `GRIM_ASTRUM_GEMV_TABLE` unset/unloadable -> `Plain`.
pub fn current_variant(key: &GemvKey) -> GemvVariant {
    let table = GEMV_TABLE.get_or_init(|| {
        let path = std::env::var("GRIM_ASTRUM_GEMV_TABLE").ok()?;
        load_gemv_table(&path)
    });
    match table.as_ref() {
        Some(t) => lookup_variant(t, key),
        None => GemvVariant::Plain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_round_trips_through_json() {
        let table = GemvTable::from_entries(
            "gfx1201",
            vec![
                (
                    GemvKey::new("iq2xxs", "gfx1201", 2, 4096)
                        .with_backend("rocm")
                        .with_k_blocks(4096, 256),
                    GemvVariant::RowsR2,
                    1.4,
                ),
                (
                    GemvKey::new("iq1s", "gfx1201", 2, 4096),
                    GemvVariant::Mmq,
                    2.1,
                ),
                (
                    GemvKey::new("pq2_0", "gfx1201", 4, 4096),
                    GemvVariant::Plain,
                    1.0,
                ),
            ],
        );
        let path =
            std::env::temp_dir().join(format!("gemv_table_test_{}.json", std::process::id()));
        table.save_json(path.to_str().unwrap()).unwrap();
        let back = load_gemv_table(path.to_str().unwrap()).unwrap();
        assert_eq!(
            lookup_variant(&back, &GemvKey::new("iq2xxs", "gfx1201", 2, 4096)),
            GemvVariant::RowsR2
        );
        // Context matching: a constrained entry matches its own key, and a
        // wildcard key accepts a constrained entry.
        assert_eq!(
            lookup_variant(
                &back,
                &GemvKey::new("iq2xxs", "gfx1201", 2, 4096)
                    .with_backend("rocm")
                    .with_k_blocks(4096, 256)
            ),
            GemvVariant::RowsR2
        );
        assert_eq!(
            lookup_variant(
                &back,
                &GemvKey::new("iq2xxs", "gfx1201", 2, 4096).with_backend("cuda")
            ),
            GemvVariant::Plain
        );
        assert_eq!(
            lookup_variant(&back, &GemvKey::new("iq1s", "gfx1201", 2, 4096)),
            GemvVariant::Mmq
        );
        assert_eq!(
            lookup_variant(&back, &GemvKey::new("iq1s", "gfx1201", 4, 4096)),
            GemvVariant::Plain
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn key_range_matches_each_field_and_combination() {
        // Empty range matches everything, including zero.
        let any = KeyRange::default();
        assert!(any.matches(0));
        assert!(any.matches(u32::MAX));

        // Bounds are inclusive.
        let bounded = KeyRange {
            min: Some(64),
            max: Some(255),
            multiple_of: None,
        };
        assert!(!bounded.matches(63));
        assert!(bounded.matches(64));
        assert!(bounded.matches(255));
        assert!(!bounded.matches(256));

        let even = KeyRange {
            min: None,
            max: None,
            multiple_of: Some(2),
        };
        assert!(even.matches(0));
        assert!(even.matches(8));
        assert!(!even.matches(9));

        // Combined constraints are an AND.
        let combined = KeyRange {
            min: Some(64),
            max: Some(255),
            multiple_of: Some(8),
        };
        for v in 0..=300u32 {
            let want = (64..=255).contains(&v) && v % 8 == 0;
            assert_eq!(combined.matches(v), want, "v={v}");
        }

        // Impossible constraints match nothing rather than panicking.
        let impossible = KeyRange {
            min: Some(10),
            max: Some(5),
            multiple_of: None,
        };
        assert!((0..=20u32).all(|v| !impossible.matches(v)));
        let zero_multiple = KeyRange {
            min: None,
            max: None,
            multiple_of: Some(0),
        };
        assert!(!zero_multiple.matches(4));
    }

    #[test]
    fn ranked_lookup_prefers_the_more_specific_entry() {
        // The wildcard entry comes FIRST in file order; a range-constrained
        // entry after it must still win when the key matches both.
        let table = GemvTable::from_entries(
            "gfx1201",
            vec![
                (
                    GemvKey::new("q4k", "gfx1201", 2, 4096),
                    GemvVariant::Mmq,
                    1.1,
                ),
                (
                    GemvKey::new("q4k", "gfx1201", 2, 4096).with_k_blocks(4096, 256),
                    GemvVariant::RowsR2,
                    1.4,
                ),
            ],
        );
        // Key with K: both match, the range entry is more specific.
        assert_eq!(
            lookup_variant(
                &table,
                &GemvKey::new("q4k", "gfx1201", 2, 4096).with_k_blocks(4096, 256)
            ),
            GemvVariant::RowsR2
        );
        // Key without K: the wildcard entry is the only exact-context match,
        // but the range entry is still accepted by the wildcard rules and is
        // more specific, so it wins - the same semantics as backend/class.
        assert_eq!(
            lookup_variant(&table, &GemvKey::new("q4k", "gfx1201", 2, 4096)),
            GemvVariant::RowsR2
        );
        // A different K block count fails the range and falls to the wildcard.
        assert_eq!(
            lookup_variant(
                &table,
                &GemvKey::new("q4k", "gfx1201", 2, 4096).with_k_blocks(1024, 256)
            ),
            GemvVariant::Mmq
        );
    }

    #[test]
    fn legacy_table_json_round_trips_byte_stable() {
        // An entry written before KeyRange existed: no backend, class or range.
        let legacy = r#"{
  "arch": "gfx1201",
  "entries": [
    {
      "quant": "iq2xxs",
      "tokens": 2,
      "rows_class": 1,
      "variant": "RowsR2",
      "speedup": 1.4,
      "measured": true
    }
  ]
}"#;
        let table: GemvTable = serde_json::from_str(legacy).unwrap();
        assert_eq!(table.entries[0].k_blocks, None);
        assert_eq!(table.entries[0].backend, None);
        assert_eq!(serde_json::to_string_pretty(&table).unwrap(), legacy);
    }
}
