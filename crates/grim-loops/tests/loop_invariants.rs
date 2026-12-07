use std::collections::HashMap;

use grim_backend_cpu::cpu_tensor;
use grim_core::error::Result;
use grim_core::session::{Inner, SessionT};
use grim_loops::{
    EchoLockHaltState, GroupedRmsNorm, LayerLoraBank, LoadedLoopAdapter, LoopCdRef, LoopCdRmsMode,
    LoopConfig, LoopLoraTarget, LoopOverrides, LoopRunner, LoopSchema, LoopableBackbone,
    MixerSource, PreFoldedCrossPassMixer, PreFoldedLoraSlice, PreFoldedWorkspaceEntry, SHatMode,
    StreamLayout, ThinkingSpanTracker, apply_loop_cd_hidden, clamp_pass_slot,
    loader::build_adapter_from_tensors, riccati_damp_step, rms_match_grouped_f32,
};
use grim_tensor::{Device, Shape, Tensor};

struct MockBackbone {
    n_layers: usize,
    hc_count: usize,
    hidden: usize,
    dev: Device,
}

impl LoopableBackbone for MockBackbone {
    fn num_physical_layers(&self) -> usize {
        self.n_layers
    }
    fn macro_block_stride(&self) -> usize {
        2
    }
    fn stream_layout(&self) -> StreamLayout {
        StreamLayout {
            hc_count: self.hc_count,
            hidden_size: self.hidden,
        }
    }
    fn layer_device(&self, _phys_layer: usize) -> &Device {
        &self.dev
    }
    fn ensure_virtual_cache_slots(
        &self,
        session: &mut dyn SessionT,
        slot_to_physical: &[usize],
    ) -> Result<()> {
        if session.model_state().is_none() {
            session.set_model_state(Box::new(vec![0usize; slot_to_physical.len()]));
        }
        Ok(())
    }
    fn run_layer(
        &self,
        phys_layer: usize,
        cache_slot: usize,
        h: &Tensor,
        _positions: &[u32],
        session: &mut dyn SessionT,
        pass_loras: Option<&LayerLoraBank>,
    ) -> Result<Tensor> {
        if let Some(counts) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Vec<usize>>())
        {
            counts[cache_slot] += 1;
        }
        let mut v = h.to_vec_f32()?;
        let bias = (phys_layer as f32 + 1.0) * 0.01;
        for x in &mut v {
            *x += bias;
        }
        let base_out = cpu_tensor(v, h.shape().clone());
        match pass_loras {
            Some(bank) => bank.apply_if_present(LoopLoraTarget::MlpDown, h, base_out),
            None => Ok(base_out),
        }
    }
}

fn zero_init_adapter(t: usize, hc: usize, hidden: usize) -> LoadedLoopAdapter {
    let stream_dim = hc * hidden;
    let mut cfg = LoopConfig::default();
    cfg.core_start = 2;
    cfg.core_end = 4;
    cfg.num_passes = t;
    cfg.hc_count = hc;
    cfg.hidden_size = hidden;
    cfg.mixer_layers = vec![2, 3];
    cfg.coda_lora_layers = 2;
    cfg.loop_cd_omega = 0.0;

    let n_extra = t.saturating_sub(1);
    let mut entries = Vec::new();
    let mut mixers = Vec::new();
    for _ in 0..n_extra {
        entries.push(
            PreFoldedWorkspaceEntry::new(
                hc,
                hidden,
                2,
                SHatMode::RmsMatch,
                false,
                GroupedRmsNorm::new(hc, hidden, vec![1.0; stream_dim], 1e-6).unwrap(),
                GroupedRmsNorm::new(hc, hidden, vec![1.0; stream_dim], 1e-6).unwrap(),
                vec![0.1; 2 * stream_dim * 2],
                vec![0.1; 2 * stream_dim],
                &vec![0.0; stream_dim],
                &vec![0.0; stream_dim],
            )
            .unwrap(),
        );
        let mut pm = HashMap::new();
        for lid in 2..4 {
            pm.insert(
                lid,
                PreFoldedCrossPassMixer::new(
                    hc,
                    hidden,
                    2,
                    false,
                    GroupedRmsNorm::new(hc, hidden, vec![1.0; stream_dim], 1e-6).unwrap(),
                    vec![0.1; stream_dim * 2],
                    vec![0.1; 2 * stream_dim],
                    &vec![0.0; stream_dim],
                    &vec![0.0; stream_dim],
                )
                .unwrap(),
            );
        }
        mixers.push(pm);
    }
    LoadedLoopAdapter {
        cfg,
        entries,
        mixers,
        core_loras: vec![HashMap::new(); n_extra],
        coda_loras: HashMap::new(),
    }
}

#[test]
fn zero_init_t1_t2_t3_bit_exact_identity_and_isolated_virtual_slots() {
    let backbone = MockBackbone {
        n_layers: 6,
        hc_count: 1,
        hidden: 4,
        dev: Device::Cpu,
    };
    let x = cpu_tensor(vec![1.0, -2.0, 0.5, 3.0], Shape::new(vec![1, 4]));

    let mut s1 = Inner::new(Device::Cpu);
    let out1 = LoopRunner::run_trunk(&backbone, &zero_init_adapter(1, 1, 4), x.clone(), &[0], &mut s1, None).unwrap();

    let mut s3 = Inner::new(Device::Cpu);
    let out3 = LoopRunner::run_trunk(&backbone, &zero_init_adapter(3, 1, 4), x, &[0], &mut s3, None).unwrap();

    assert_eq!(out1.to_vec_f32().unwrap(), out3.to_vec_f32().unwrap());
    // 2 prelude + 3 * 2 core + 2 coda = 10 isolated virtual slots, each touched exactly once!
    let counts = s3.model_state().unwrap().downcast_ref::<Vec<usize>>().unwrap();
    assert_eq!(counts.len(), 10);
    assert!(counts.iter().all(|&c| c == 1));
}

#[test]
fn attn_q_perm_lora_row_permutation_matches_permuted_interleaved_output() {
    let n_heads = 2;
    let hd = 3;
    let q_dim = n_heads * hd; // 6
    let out_dim = 2 * q_dim; // 12
    let in_dim = 4;
    let rank = 2;

    let mut perm = vec![0usize; out_dim];
    for h in 0..n_heads {
        for d in 0..hd {
            perm[h * hd + d] = h * 2 * hd + d;
            perm[q_dim + h * hd + d] = h * 2 * hd + hd + d;
        }
    }

    let a: Vec<f32> = (0..rank * in_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let b: Vec<f32> = (0..out_dim * rank).map(|i| (i as f32 - 5.0) * 0.05).collect();
    let x = cpu_tensor(vec![0.5, -1.0, 2.0, 0.25], Shape::new(vec![1, in_dim]));
    let zero_out = cpu_tensor(vec![0.0; out_dim], Shape::new(vec![1, out_dim]));

    let raw_slice = PreFoldedLoraSlice::from_raw_f32(&a, &b, rank, in_dim, out_dim, 2.0, None).unwrap();
    let raw_y = raw_slice.apply_onto(&x, &zero_out).unwrap().to_vec_f32().unwrap();

    let mut perm_slice = raw_slice.clone();
    perm_slice.permute_output_rows(&perm).unwrap();
    let perm_y = perm_slice.apply_onto(&x, &zero_out).unwrap().to_vec_f32().unwrap();

    for (dst, &src) in perm.iter().enumerate() {
        assert!((perm_y[dst] - raw_y[src]).abs() < 1e-6);
    }
}

#[test]
fn thinking_span_tracker_gates_loopcd_off_outside_think() {
    let mut tr = ThinkingSpanTracker::new(248_068, 248_069);
    let mask = tr.step(&[10, 248_068, 42, 248_069, 99], &[0, 1, 2, 3, 4]);
    assert_eq!(mask, vec![false, true, true, true, false]);

    let final_h = cpu_tensor(vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], Shape::new(vec![2, 4]));
    let ref_h = cpu_tensor(vec![0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 1.0, 2.0], Shape::new(vec![2, 4]));
    let out = apply_loop_cd_hidden(
        &final_h,
        &ref_h,
        0.25,
        1,
        4,
        true,
        LoopCdRmsMode::PerStream,
        0.0,
        Some(&[false, true]),
    )
    .unwrap()
    .to_vec_f32()
    .unwrap();
    // Row 0 (non-thinking) untouched; Row 1 (thinking) extrapolated + RMS-matched.
    assert_eq!(&out[0..4], &[1.0, 2.0, 3.0, 4.0]);
    assert_ne!(&out[4..8], &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn clamp_pass_slot_and_schema_norm_centering() {
    assert_eq!(clamp_pass_slot(5, 7, Some(2), None), 2);
    assert_eq!(clamp_pass_slot(5, 7, Some(2), Some(1)), 1);

    let mut tensors = HashMap::new();
    let sd = 8; // hc=2, hidden=4
    tensors.insert("workspace_entry.norm_s.weight".into(), (vec![2, 4], vec![0.0; sd]));
    tensors.insert("workspace_entry.norm_a.weight".into(), (vec![2, 4], vec![0.0; sd]));
    tensors.insert("workspace_entry.entry_a".into(), (vec![2, 2 * sd], vec![0.0; 2 * 2 * sd]));
    tensors.insert("workspace_entry.entry_b".into(), (vec![sd, 2], vec![0.0; sd * 2]));
    tensors.insert("workspace_entry.g_state_base".into(), (vec![2, 4], vec![0.0; sd]));
    tensors.insert("workspace_entry.g_mix_base".into(), (vec![2, 4], vec![0.0; sd]));

    let meta = serde_json::json!({
        "core_start": 2,
        "core_end": 4,
        "num_passes": 2,
        "hc_count": 2,
        "hidden_size": 4,
        "mixer_layers": [],
        "s_hat_mode": "rms_match"
    });
    let cfg = LoopConfig::from_metadata_json(&meta, &LoopOverrides::default());
    assert_eq!(cfg.schema, LoopSchema::LoopedQwen4ExpV1);
    assert_eq!(cfg.mixer_source, MixerSource::LayerTap);
    let adapter = build_adapter_from_tensors(cfg, &tensors).unwrap();
    // 0.0-centered qwen4-exp-v1 norms normalized to 1.0-centered internally!
    assert_eq!(adapter.entries[0].norm_s.weight, vec![1.0; sd]);
    assert_eq!(LoopCdRef::Prev, LoopCdRef::default());
}

#[test]
fn rms_match_riccati_and_echolock_invariants() {
    let m = rms_match_grouped_f32(&[1.0, 1.0, 1.0, 1.0], &[2.0, 2.0, 2.0, 2.0], 1, 1, 4, 1e-6);
    for v in m {
        assert!((v - 2.0).abs() < 1e-5);
    }
    let d = riccati_damp_step(&[2.0, 2.0], &[1.0, 1.0], 3, 0.5);
    assert!((d[0] - 1.5).abs() < 1e-6);
    let mut halt = EchoLockHaltState::new(2, 0.05, 1);
    assert!(!halt.should_halt(1, &[1.0], &[1.0]));
    assert!(halt.should_halt(2, &[1.01], &[1.0]));
}
