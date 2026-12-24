//! Loop sidecar round trip: grim-format packs it into a `.grim` v2 file and
//! grim-loops reads it back through the loader.

use grim_format::format_v2::{
    GrimFileV2, SidecarEntryV2, loop_sidecar, sidecar_kind,
};

#[test]
fn loop_sidecar_round_trips_into_grim_loops() {
    let path = std::env::temp_dir().join(format!("grim-loop-side{}.grim", std::process::id()));
    let cfg = serde_json::json!({
        "schema": "loopedqwen", "version": 4,
        "core_start": 10, "core_end": 30, "num_passes": 2
    });
    let tensors = vec![(
        "pass0.lora_a".to_string(),
        vec![2u32, 2],
        vec![1.0f32, -2.0, 3.0, -4.0],
    )];
    let side = loop_sidecar(cfg.clone(), &tensors).unwrap();
    let f = GrimFileV2 {
        sidecars: vec![SidecarEntryV2 {
            kind: sidecar_kind::LOOP,
            version: 1,
            inner_magic: u32::from_le_bytes(*b"GSLP"),
            ..Default::default()
        }],
        sidecar_blobs: vec![side.encode().unwrap()],
        ..Default::default()
    };
    {
        let mut w = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        f.write(&mut w).unwrap();
        std::io::Write::flush(&mut w).unwrap();
    }

    let (got_cfg, got_tensors) = grim_loops::loader::read_loop_sidecar(&path).unwrap();
    assert_eq!(got_cfg, cfg, "loop config round-trips");
    let (shape, data) = got_tensors.get("pass0.lora_a").expect("tensor present");
    assert_eq!(shape, &vec![2usize, 2]);
    assert_eq!(data, &vec![1.0f32, -2.0, 3.0, -4.0]);

    std::fs::remove_file(&path).ok();
}
