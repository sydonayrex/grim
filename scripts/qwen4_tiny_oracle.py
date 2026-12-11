#!/usr/bin/env python3
"""Generate a tiny Qwen4MoeTextModel numerical oracle fixture.

Runs the installed HF reference on a fixed tiny config and dumps every
parameter plus the final logits to JSON. The Rust test
`qwen4moe_hf_oracle_test` replays the same weights through grim and compares.

Usage: python3 scripts/qwen4_tiny_oracle.py > /tmp/qwen4_tiny.json
"""
import json
import os
import sys

import torch
import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_ref
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM


def main() -> None:
    torch.manual_seed(0)
    # torch.topk's tie order is arbitrary across builds. Force the reference's
    # own deterministic path (stable descending sort, earlier index first) so
    # the fixture is reproducible and matches grim's selection.
    _orig_select = qwen4_ref.select_topk_indices
    qwen4_ref.select_topk_indices = lambda scores, budget, deterministic=False: _orig_select(
        scores, budget, deterministic=True
    )
    variant = os.environ.get("LAYERS", "")
    if variant == "linear":
        n_layers, layer_types = 1, ["linear_attention"]
    elif variant == "full":
        n_layers, layer_types = 1, ["full_attention"]
    else:
        n_layers, layer_types = 3, ["linear_attention", "linear_attention", "full_attention"]
    ple_ids = [] if os.environ.get("NO_PLE") or variant == "full" else ([1] if variant == "linear" else [2])
    qsa = bool(os.environ.get("QSA"))
    cfg = Qwen4MoeTextConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=12,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=1 if os.environ.get("ONE_EXPERT") else 2,
        num_experts_per_tok=1,
        hc_count=2,
        hc_lowrank=4,
        layer_types=layer_types,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
        linear_conv_kernel_dim=2,
        ngram_size=3,
        heads_per_ngram=1,
        ple_layer_ids=ple_ids,
        ple_embed_dim=4,
        ple_conv_kernel_size=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        eos_token_id=1,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        rope_parameters={
            "rope_theta": 1e7,
            "partial_rotary_factor": 1.0 if os.environ.get("FULL_ROT") else 0.5,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
            "rope_type": "default",
        },
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=4 if os.environ.get("FULL_ROT") or os.environ.get("IDX4") or qsa else 2,
        indexer_budget=4 if qsa else 32,
        indexer_compress_ratio=2 if qsa else (1 if os.environ.get("IDX_R1") else 2),
        output_gate_type="silu" if os.environ.get("GATE_SILU") else "sigmoid",
        norm_topk_prob=not os.environ.get("NO_TOPK_RENORM"),
        tie_word_embeddings=False,
    )
    model = Qwen4MoeForCausalLM(cfg)
    model.eval()
    with torch.no_grad():
        # HF zero-inits the PLE short conv and ones-inits the GDN gated norm, so
        # a default fixture cannot catch errors in either. Make both non-trivial.
        for n, prm in model.named_parameters():
            if n.endswith("ple.conv1d.weight"):
                prm.normal_(0.0, 0.1)
            if n.endswith("linear_attn.norm.weight"):
                prm.uniform_(0.5, 1.5)
            # Indexer norms are zero-initialized (effectively all ones); perturb
            # them so a weight-application bug is observable.
            if n.endswith("indexer.q_layernorm.weight") or n.endswith("indexer.k_layernorm.weight"):
                prm.normal_(0.0, 0.2)
    if os.environ.get("QPROJ_ZERO"):
        with torch.no_grad():
            for n, prm in model.named_parameters():
                if n.endswith("self_attn.q_proj.weight"):
                    prm.zero_()
    if os.environ.get("GATE_ZERO"):
        with torch.no_grad():
            for n, prm in model.named_parameters():
                if n.endswith("self_attn.q_proj.weight"):
                    nh, hd = cfg.num_attention_heads, cfg.head_dim
                    v = prm.view(nh, 2 * hd, -1)
                    v[:, hd:, :] = 0.0
    zero_pats = [x for x in os.environ.get("ZERO", "").split(",") if x]
    if zero_pats:
        with torch.no_grad():
            for n, prm in model.named_parameters():
                if any(p in n for p in zero_pats):
                    prm.zero_()
    if os.environ.get("HC_ZERO_MIX"):
        with torch.no_grad():
            for n, prm in model.named_parameters():
                if "input_mix_weight" in n or "block_inject_weight" in n:
                    prm.zero_()

    input_ids = torch.tensor(
        [[5, 9, 3, 17, 1, 8, 12, 6, 14, 2][: int(os.environ.get("SEQ_LEN", "5"))]],
        dtype=torch.long,
    )
    captured = {}

    def pre_hook(_mod, args):
        captured["wide"] = args[0].detach()

    model.model.hyper_connection_mixer.register_forward_pre_hook(pre_hook)
    idx_mods = [m for n, m in model.named_modules() if n.endswith("indexer")]
    if idx_mods:
        def idx_post(_m, _args, out):
            captured["topk"] = out.detach()
        idx_mods[0].register_forward_hook(idx_post)
    attn_mods = [m for n, m in model.named_modules() if n.endswith("self_attn")]
    if attn_mods:
        def attn_pre(_m, args):
            captured["attn_in"] = args[0].detach()
        def attn_post(_m, _args, out):
            captured["attn_out"] = (out[0] if isinstance(out, tuple) else out).detach()
        attn_mods[0].register_forward_pre_hook(attn_pre)
        attn_mods[0].register_forward_hook(attn_post)
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits
    assert logits.shape[:2] == input_ids.shape, logits.shape

    tensors = {}
    for name, p in model.state_dict().items():
        tensors[name] = {
            "shape": list(p.shape),
            "data": p.to(torch.float32).flatten().tolist(),
        }

    ple = model.model.layers[ple_ids[0] - 1].ple if ple_ids else None
    payload = {
        "config": {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
            "num_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "hc_count": cfg.hc_count,
            "hc_lowrank": cfg.hc_lowrank,
            "linear_num_key_heads": cfg.linear_num_key_heads,
            "linear_num_value_heads": cfg.linear_num_value_heads,
            "linear_key_head_dim": cfg.linear_key_head_dim,
            "linear_value_head_dim": cfg.linear_value_head_dim,
            "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
            "ngram_size": cfg.ngram_size,
            "heads_per_ngram": cfg.heads_per_ngram,
            "ple_layer_ids": cfg.ple_layer_ids,
            "ple_embed_dim": cfg.ple_embed_dim,
            "ple_conv_kernel_size": cfg.ple_conv_kernel_size,
            "eos_token_id": cfg.eos_token_id,
            "rms_norm_eps": cfg.rms_norm_eps,
            "rope_theta": cfg.rope_parameters["rope_theta"],
            "partial_rotary_factor": cfg.rope_parameters["partial_rotary_factor"],
            "mrope_section": list(cfg.rope_parameters["mrope_section"]),
            "indexer_n_heads": cfg.indexer_n_heads,
            "indexer_kv_heads": cfg.indexer_kv_heads,
            "indexer_head_dim": cfg.indexer_head_dim,
            "indexer_budget": cfg.indexer_budget,
            "indexer_compress_ratio": cfg.indexer_compress_ratio,
            "qsa_enabled": qsa,
            "norm_topk_prob": cfg.norm_topk_prob,
            "output_gate_type": cfg.output_gate_type,
        },
        "ple": {
            "layer_multipliers": ple.ple_embedding.layer_multipliers.tolist() if ple else [],
            "head_offsets": ple.ple_embedding.ngram_heads_offsets.tolist() if ple else [],
            "head_vocab_sizes": ple.ple_embedding.ngram_heads_vocab_sizes.tolist() if ple else [],
        },
        "input_ids": input_ids.flatten().tolist(),
        "logits": logits.flatten().tolist(),
        "wide_hidden": captured["wide"].flatten().tolist(),
        "attn_in": captured["attn_in"].flatten().tolist() if "attn_in" in captured else [],
        "attn_out": captured["attn_out"].flatten().tolist() if "attn_out" in captured else [],
        "topk": captured["topk"].tolist() if "topk" in captured else [],
        "tensors": tensors,
    }
    json.dump(payload, sys.stdout)


if __name__ == "__main__":
    main()
