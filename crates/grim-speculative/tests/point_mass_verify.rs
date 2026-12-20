//! Lane C Task 6: lossless sampled (T>0) MTP via point-mass proposal.
//!
//! A deterministic proposer has `q = delta_d`. Exact verification then
//! accepts `d` with probability `p(d)` and, on reject, samples from `p` with
//! `d` removed and renormalised; when every draft is accepted the bonus token
//! comes from the last target row. The emitted-token marginal must equal the
//! target distribution (the sample-completeness property of speculative
//! sampling without the `q` estimate).

use std::sync::Arc;

use grim_backend_cpu::cpu_tensor;
use grim_core::rng::SimpleRng;
use grim_core::session::Inner;
use grim_models_transformer::{Eagle3, Eagle3Config};
use grim_speculative::draft_backbone::DraftBlock;
use grim_speculative::hooks::verify::{
    point_mass_path, point_mass_verify, verify_dispatch, VerifyRoute,
};
use grim_speculative::tiny_draft_backbone::TinyDraftBackbone;
use grim_speculative::DraftBackbone;
use grim_tensor::{Device, Shape};

#[test]
fn point_mass_marginal_equals_target() {
    let p = vec![vec![0.5, 0.3, 0.15, 0.05], vec![0.25; 4]];
    let mut rng = SimpleRng::new(1234);
    let mut counts = [0usize; 4];
    const N: usize = 400_000;
    for _ in 0..N {
        let u: Vec<f32> = (0..3).map(|_| rng.next_f32()).collect();
        let (_, em) = point_mass_verify(&p, &[0], &u);
        counts[em[0] as usize] += 1; // first emitted token marginal must equal p[0]
    }
    for (i, &c) in counts.iter().enumerate() {
        assert!(
            (c as f64 / N as f64 - p[0][i] as f64).abs() < 0.004,
            "tok {i}: empirical {} vs p {}",
            c as f64 / N as f64,
            p[0][i]
        );
    }
}

#[test]
fn point_mass_never_emits_rejected_draft_on_reject() {
    // p(d) = 0.2: u = 0.9 rejects the draft, so the emitted token must be the
    // residual draw (the only other token with mass), never the draft itself.
    let p = vec![vec![0.2, 0.8], vec![0.5, 0.5]];
    let (acc, em) = point_mass_verify(&p, &[0], &[0.9, 0.0]);
    assert_eq!(acc, 0);
    assert_eq!(em.len(), 1);
    assert_ne!(em[0], 0, "rejected draft must not be emitted");
    assert_eq!(em[0], 1);

    // All accepted: the bonus comes from the last row.
    let (acc, em) = point_mass_verify(&p, &[0], &[0.1, 0.9]);
    assert_eq!(acc, 1);
    assert_eq!(em, vec![0, 1], "accepted draft + bonus from row 1");
}

#[test]
fn point_mass_verify_accepts_whole_draft_chain() {
    // Two drafts, both accepted; bonus from row 2 (u=0.75 lands on token 2).
    let p = vec![
        vec![0.9, 0.1, 0.0],
        vec![0.1, 0.9, 0.0],
        vec![0.0, 0.2, 0.8],
    ];
    let (acc, em) = point_mass_verify(&p, &[0, 1], &[0.5, 0.5, 0.75]);
    assert_eq!(acc, 2);
    assert_eq!(em, vec![0, 1, 2]);

    // Reject at position 1: residual row 1 excludes token 1.
    let (acc, em) = point_mass_verify(&p, &[0, 1], &[0.5, 0.95, 0.0]);
    assert_eq!(acc, 1);
    assert_eq!(em, vec![0, 0], "correction comes from p1 without the draft");
}

#[test]
fn point_mass_path_reads_target_rows() {
    // Row 0 (draft) p = [0.25, 0.75]; row 1 (bonus) p = [0.5, 0.5].
    let logits = cpu_tensor(
        vec![0.25f32.ln(), 0.75f32.ln(), 0.0, 0.0],
        Shape::new(vec![2, 2]),
    );
    let out = point_mass_path(&logits, 0, 2, &[0], 1, &[0.9, 0.0]).unwrap();
    assert_eq!(out.accepted_count, 0);
    assert_eq!(
        out.emitted_tokens,
        vec![1],
        "residual of p0 excludes draft 0"
    );

    let out = point_mass_path(&logits, 0, 2, &[0], 1, &[0.1, 0.9]).unwrap();
    assert_eq!(out.accepted_count, 1);
    assert_eq!(out.emitted_tokens, vec![0, 1], "u=0.9 on the bonus row");
}

#[test]
fn point_mass_blocks_route_to_point_mass_only_when_sampled() {
    let block = DraftBlock {
        tokens: vec![1],
        base_logits: cpu_tensor(vec![0.0; 2], Shape::new(vec![1, 2])),
        confidence: vec![],
        point_mass: true,
    };
    assert_eq!(verify_dispatch(&block, false, false), VerifyRoute::PointMass);
    assert_eq!(
        verify_dispatch(&block, true, false),
        VerifyRoute::Existing,
        "greedy is exact already; it stays on the argmax path"
    );
    let chain = DraftBlock {
        point_mass: false,
        ..block
    };
    assert_eq!(verify_dispatch(&chain, false, false), VerifyRoute::Existing);
}

#[test]
fn argmax_backbones_declare_point_mass() {
    // TinyDraftBackbone proposes argmax per position.
    let bd = TinyDraftBackbone::new(64, 16, 4, 0xDEAD_BEEF_CAFE_F00D);
    let ctx = cpu_tensor(
        (0..16).map(|i| (i as f32 + 1.0) * 0.01).collect(),
        Shape::new(vec![16]),
    );
    let mut sess = Inner::new(Device::Cpu);
    let block = bd.draft_block(&mut sess, &ctx, 4).unwrap();
    assert!(block.point_mass, "TinyDraftBackbone is an argmax proposer");

    // Eagle3Drafter rolls out argmax tokens.
    let cfg = Eagle3Config {
        vocab_size: 50,
        hidden_size: 16,
        target_hidden_size: 32,
        num_heads: 2,
        num_kv_heads: 2,
        head_dim: 8,
        num_layers: 1,
        intermediate_size: 32,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_seq_len: 64,
        num_target_fusion_layers: 3,
    };
    let drafter = grim_speculative::Eagle3Drafter::new(Arc::new(Eagle3::random(Device::Cpu, cfg)));
    let h1 = cpu_tensor(vec![0.5; 32], Shape::new(vec![1, 32]));
    let h2 = cpu_tensor(vec![1.0; 32], Shape::new(vec![1, 32]));
    let h3 = cpu_tensor(vec![1.5; 32], Shape::new(vec![1, 32]));
    let block = drafter
        .draft_block_with_fusion(&[&h1, &h2, &h3], 10, 3)
        .unwrap();
    assert!(block.point_mass, "Eagle3Drafter is an argmax proposer");
}

/// A1b gate: 200k-draw marginal test with non-default SamplingParams
/// (temperature=0.6, top_k=4, top_p=0.92, repeat_penalty=1.15).
/// Verifies emitted frequencies match the target sampler's transformed `p`
/// within 5-sigma binomial bounds, and that plain T=1 softmax mutation fails.
#[test]
fn point_mass_200k_draw_marginal_matches_transformed_target_and_rejects_mutation() {
    use grim_core::sampler::{logits_to_probs_with_params, SamplingParams};
    use grim_speculative::hooks::verify::point_mass_path_with_params;

    let logits_row = vec![2.2f32, 1.7, 1.1, 0.6, 0.1, -0.4];
    let vocab = logits_row.len();
    let params = SamplingParams {
        temperature: 0.6,
        top_p: 0.92,
        top_k: 4,
        repeat_penalty: 1.15,
        ..SamplingParams::default()
    };
    let history = vec![0u32];
    let expected_p = logits_to_probs_with_params(&logits_row, &params, &history);
    let plain_t1_p =
        logits_to_probs_with_params(&logits_row, &SamplingParams::default(), &[]);

    let mut flat = logits_row.clone();
    flat.extend_from_slice(&logits_row);
    let tensor = cpu_tensor(flat, Shape::new(vec![2, vocab]));

    let draws = 200_000usize;
    let mut counts = vec![0usize; vocab];
    let mut state: u64 = 0x517C_C1B7_2722_0A95;
    let mut next_u = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / ((1u32 << 24) as f32)
    };

    let draft = [0u32];
    for _ in 0..draws {
        let u0 = next_u();
        let u1 = next_u();
        let out = point_mass_path_with_params(
            &tensor,
            0,
            vocab,
            &draft,
            1,
            &[u0, u1],
            &params,
            &history,
            None,
        )
        .unwrap();
        counts[out.emitted_tokens[0] as usize] += 1;
    }

    for v in 0..vocab {
        let p = expected_p[v] as f64;
        let obs = counts[v] as f64 / draws as f64;
        let se = (p * (1.0 - p) / draws as f64).sqrt().max(1e-6);
        assert!(
            (obs - p).abs() <= 5.0 * se,
            "200k-draw marginal mismatch at tok {v}: obs={obs:.5} expected={p:.5} (5*se={:.5})",
            5.0 * se
        );
    }

    // Mutation: plain T=1 softmax `p` must fail the 5-sigma band.
    let mutation_fails = (0..vocab).any(|v| {
        let p = plain_t1_p[v] as f64;
        let obs = counts[v] as f64 / draws as f64;
        let se = (p * (1.0 - p) / draws as f64).sqrt().max(1e-6);
        (obs - p).abs() > 5.0 * se
    });
    assert!(
        mutation_fails,
        "mutation (plain T=1 softmax) must fail the 200k-draw marginal gate"
    );
}

/// A1b: rules out the historical comment claiming delta-rule rejects every
/// sampled draft. When the argmax draft is aligned with target `p` (as in
/// `qwen35_mtp_adapter` after fixing `bonus_token = argmax(base_logits)`),
/// point-mass verification accepts at rate `p(d)` (> 0.5 here).
#[test]
fn point_mass_delta_rule_accepts_aligned_argmax_drafts() {
    let p_rows = vec![vec![0.65f32, 0.25, 0.10], vec![0.5, 0.3, 0.2]];
    let mut accepted = 0usize;
    let n = 1000usize;
    for i in 0..n {
        let u = (i as f32 + 0.5) / (n as f32);
        let (acc, _) = point_mass_verify(&p_rows, &[0], &[u, 0.2]);
        accepted += acc;
    }
    let rate = accepted as f64 / n as f64;
    assert!(
        (rate - 0.65).abs() < 0.01,
        "aligned argmax draft must be accepted at rate p(d)=0.65, got {rate:.4}"
    );
}

/// A1b: chained M=2 `q != p` check. Point-mass verification for a deterministic
/// draft token `d` accepts with probability `p(d) < 1.0`, never vacuously 1.0
/// (which passing `batched_logits` as both `p` and `q` would produce).
#[test]
fn chained_m2_point_mass_rejects_vacuous_p_equals_q() {
    use grim_core::sampler::SamplingParams;
    use grim_speculative::hooks::verify::point_mass_path_with_params;

    // Equal logits -> p = [0.25, 0.25, 0.25, 0.25].
    let logits = cpu_tensor(vec![0.0f32; 8], Shape::new(vec![2, 4]));
    let mut accepted = 0usize;
    let n = 400usize;
    for i in 0..n {
        let u = (i as f32 + 0.5) / (n as f32);
        let out = point_mass_path_with_params(
            &logits,
            0,
            4,
            &[0],
            1,
            &[u, 0.5],
            &SamplingParams::default(),
            &[],
            None,
        )
        .unwrap();
        accepted += out.accepted_count;
    }
    let rate = accepted as f64 / n as f64;
    assert!(
        (rate - 0.25).abs() < 0.02,
        "point-mass accept rate must be p(d)=0.25 (not vacuous 1.0 from q==p), got {rate:.4}"
    );
}
