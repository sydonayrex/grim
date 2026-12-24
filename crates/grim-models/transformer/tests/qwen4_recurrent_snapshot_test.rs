//! D3 (plans/MTP-audit-im.md): the Qwen 4 recurrent snapshot used to omit the
//! host GDN `caches`; after a rejected window on the CPU/fallback path the
//! conv ring and delta-rule state stayed advanced past the accepted frontier.
//! No model and no device: the hooks downcast the raw session state and skip
//! every device branch when the device caches are `None`.

use grim_core::session::RecurrentHooks;
use grim_models_transformer::qwen4exp_flash_next::{
    Qwen38GdnSession, Qwen38RecurrentHooks,
};
use grim_models_transformer::qwen4exp_gdn::Qwen38GdnCache;

fn cache(pos: usize) -> Qwen38GdnCache {
    Qwen38GdnCache {
        conv_state: vec![pos as f32, 1.0, 2.0, 3.0],
        ssm_state: vec![10.0 * pos as f32, 0.5],
        pos,
    }
}

fn fieldwise(a: &Qwen38GdnCache, b: &Qwen38GdnCache) -> bool {
    a.conv_state == b.conv_state && a.ssm_state == b.ssm_state && a.pos == b.pos
}

#[test]
fn recurrent_snapshot_restores_the_host_gdn_caches() {
    let hooks = Qwen38RecurrentHooks;
    let mut s = Qwen38GdnSession::default();
    s.caches = vec![cache(7), cache(7)];
    s.qsa_keys = vec![vec![1.0, 2.0, 3.0]];
    s.kv_k = vec![vec![4.0, 5.0]];
    s.kv_v = vec![vec![6.0, 7.0]];
    let snap = hooks.snapshot_recurrent(&s, 7).unwrap().unwrap();

    // A two-row window advances every piece of recurrent state.
    for c in s.caches.iter_mut() {
        c.conv_state[0] = 99.0;
        c.ssm_state[0] = -1.0;
        c.pos += 2;
    }
    s.qsa_keys[0].push(8.0);
    s.kv_k[0].push(9.0);
    s.kv_v[0].push(9.0);

    let pos = hooks.restore_recurrent(&mut s, snap.as_ref()).unwrap();
    assert_eq!(pos, 7);
    assert_eq!(s.qsa_keys[0].len(), 3, "indexer keys truncated to the snapshot");
    assert_eq!(s.kv_k[0].len(), 2, "K rows truncated to the snapshot");
    assert_eq!(s.kv_v[0].len(), 2, "V rows truncated to the snapshot");
    let want = vec![cache(7), cache(7)];
    for (i, (got, want)) in s.caches.iter().zip(want.iter()).enumerate() {
        assert!(
            fieldwise(got, want),
            "layer {i}: host GDN cache not restored: {got:?}"
        );
    }
}
