//! CPU-only tests for astrum P2 GEMV variant dispatch table.
use grim_backend_rocm::device::compute::gemv_dispatch_table::{
    GemvKey, GemvTable, GemvVariant, current_variant, lookup_variant,
};

fn key(quant: &str, arch: &str) -> GemvKey {
    GemvKey {
        quant: quant.to_string(),
        arch: arch.to_string(),
        tokens: 2,
        rows_class: 1,
        backend: String::new(),
        k_blocks_class: None,
        k_blocks: None,
        waves_class: None,
    }
}

#[test]
fn table_lookup_and_default_off() {
    let t = GemvTable::from_entries(
        "gfx110x",
        vec![(key("q4k", "gfx110x"), GemvVariant::RowsR2, 1.70)],
    );
    assert_eq!(
        lookup_variant(&t, &key("q4k", "gfx110x")),
        GemvVariant::RowsR2
    );
    // any field mismatch -> Plain (bit-identical default)
    assert_eq!(
        lookup_variant(&t, &key("q6k", "gfx110x")),
        GemvVariant::Plain
    );
    assert_eq!(
        lookup_variant(&t, &key("q4k", "gfx1030")),
        GemvVariant::Plain
    );
    // table absent (env unset in this test process) -> Plain
    // SAFETY: integration test binary is single-purpose here; no concurrent env mutation.
    unsafe { std::env::remove_var("GRIM_ASTRUM_GEMV_TABLE") };
    assert_eq!(current_variant(&key("q4k", "gfx110x")), GemvVariant::Plain);
}
