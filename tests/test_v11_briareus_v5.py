"""Comprehensive pytest suite for ELENDIL V11 · Briareus V5 (NO notebooks yet)."""

from __future__ import annotations

import torch

from experiments.v10.gauntlet_v10_stress import audit_v10_components, evaluate_v10_gauntlet_stress
from experiments.v11.briareus_v5 import (
    LearnedHypothesisBayesSynthesizer,
    RoPESpanParserV5,
    SurgicalSubspaceProtectorV3,
    build_v11_model,
    compute_v11_loss,
    solve_width_for_scale_v11,
)
from experiments.v11.recipes_v11 import V11_RECIPES
from experiments.v11.worker_v11 import build_v11_optimizer, make_v11_step_batch
from experiments.v11.world_v11 import (
    make_v11_binding_episode,
    make_v11_code_trace_episode,
    make_v11_r3_mod11_episode,
)


def test_v11_meta_width_solving_exact_scales() -> None:
    for rid in ("v11_briareus_v5_unified", "v11_r2_raw_parser", "v11_transformer_unified"):
        rec = V11_RECIPES[rid]
        for scale, target in (("S9", 9_000_000), ("S20", 20_000_000), ("S50", 50_000_000)):
            w = solve_width_for_scale_v11(rec, scale, num_values=16)
            assert w % 8 == 0
            with torch.device("meta"):
                m = build_v11_model(rid, scale=scale, num_values=16, override_width=w)
                n_params = sum(p.numel() for p in m.parameters())
            rel_err = abs(n_params - target) / target
            assert rel_err < 0.08, f"{rid} {scale}: w={w} got {n_params:,} vs {target:,} (err={rel_err:.3f})"


def test_rope_span_parser_v5_exact_leading_noop_invariance() -> None:
    torch.manual_seed(42)
    parser = RoPESpanParserV5(width=32, n_layers=2, n_heads=4).eval()
    raw_clean = torch.tensor([[1, 5, 2, 6, 3, 18, 35, 4, 1, 7, 2, 8, 3, 19, 36, 4]], dtype=torch.long)
    raw_pad16 = torch.cat((torch.zeros(1, 16, dtype=torch.long), raw_clean), dim=1)
    with torch.no_grad():
        h0, _, _, _ = parser.encode_sequence(raw_clean)
        h1, _, _, _ = parser.encode_sequence(raw_pad16)
    diff = (h0 - h1[:, 16:]).abs().max().item()
    assert diff < 1e-4, f"Expected exact leading NOOP_OP=0 invariance, got max diff={diff}"

    # End-to-end model logits must also match exactly under inert_pad=0 vs 16
    m = build_v11_model("v11_r2_raw_parser", scale="tiny", seed=7).eval()
    init = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        o0 = m(init, raw_tokens=raw_clean, steps=2)["final_logits"]
        o1 = m(init, raw_tokens=raw_pad16, steps=2)["final_logits"]
    assert (o0 - o1).abs().max().item() < 1e-4


def test_v11_worlds_and_auxiliary_targets() -> None:
    ep_r2 = make_v11_binding_episode("u1", length=6, all_written=True)
    assert len(set(ep_r2["step_dst"])) == 4 and len(ep_r2["step_trace"]) == 6
    ep_code = make_v11_code_trace_episode("c1", length=6, with_branch=True, with_distractor=True, all_written=True)
    assert len(ep_code["step_branch_taken"]) == 6 and len(ep_code["step_cond_r"]) == 6
    ep_r3 = make_v11_r3_mod11_episode("r1", ambiguous=False)
    assert len(ep_r3["all_unseen_xs"]) == 8 and len(ep_r3["all_unseen_ys"]) == 8


def test_protector_v3_width_scaled_rank() -> None:
    p_s20 = SurgicalSubspaceProtectorV3("csb_gsnp_v3", width=768)
    p_s50 = SurgicalSubspaceProtectorV3("csb_gsnp_v3", width=1216)
    assert p_s20.max_rank == 76
    assert p_s50.max_rank == 121


def test_v11_losses_and_gauntlet_v10_compatibility() -> None:
    for rid in ("v11_r2_raw_parser", "v11_code_trace_briareus", "v11_r3_inducer", "v11_briareus_v5_unified"):
        rec = V11_RECIPES[rid]
        m = build_v11_model(rid, scale="tiny", seed=7)
        opt = build_v11_optimizer(m, main_lr=1e-3, bank_lr=2e-3, bank_wd=0.15)
        job = {"recipe_id": rid, "family": rec.family, "seed": 7, "batch": 4, "updates": 12, "replay_policy": rec.replay_policy, "tiny": True}
        for step in range(3):
            b = make_v11_step_batch(job, step)
            opt.zero_grad(set_to_none=True)
            loss, _ = compute_v11_loss(m, b)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()

    uni = build_v11_model("v11_briareus_v5_unified", scale="tiny", seed=7)
    g = evaluate_v10_gauntlet_stress(uni, {"family": "UNIFIED", "seed": 7, "tiny": True}, include_sealed=True)
    assert g["component_audit"]["all_finite"] is True
    assert g["component_audit"]["weights_restored_exactly"] is True
    aud = audit_v10_components(uni, seed=7, tiny=True)
    assert "disable_parser_cursor" in aud["ablations"]


def test_learned_hypothesis_bayes_invariance() -> None:
    torch.manual_seed(11)
    synth = LearnedHypothesisBayesSynthesizer(width=64, num_values=16).eval()
    demo_h = torch.zeros(2, 64)
    demos_k2 = torch.tensor([[[1, 3], [4, 7]], [[2, 5], [6, 9]]], dtype=torch.long)
    demos_k2_rev = demos_k2.flip(dims=[1])
    demos_k3_dup = torch.cat((demos_k2, demos_k2[:, -1:]), dim=1)

    with torch.no_grad():
        mat_base, ent_base = synth(demo_h, demos_k2)
        mat_rev, ent_rev = synth(demo_h, demos_k2_rev)
        mat_dup, ent_dup = synth(demo_h, demos_k3_dup)

    assert (mat_base - mat_rev).abs().max().item() < 1e-5
    assert (ent_base - ent_rev).abs().max().item() < 1e-5
    assert (mat_base - mat_dup).abs().max().item() < 1e-5
    assert (ent_base - ent_dup).abs().max().item() < 1e-5


def test_shared_symbol_bridge_gradients() -> None:
    rec = V11_RECIPES["v11_r2_raw_parser"]
    m = build_v11_model("v11_r2_raw_parser", scale="tiny", seed=7)
    job = {"recipe_id": "v11_r2_raw_parser", "family": rec.family, "seed": 7, "batch": 4, "updates": 12, "replay_policy": "none", "tiny": True}
    raw_batch = None
    for s in range(20):
        b = make_v11_step_batch(job, s)
        if "raw_tokens" in b:
            raw_batch = b
            break
    assert raw_batch is not None
    m.zero_grad(set_to_none=True)
    loss, _ = compute_v11_loss(m, raw_batch)
    assert torch.isfinite(loss)
    loss.backward()

    for mod_name in ("raw_router_dst", "raw_router_src", "raw_a_head", "raw_b_head", "prog_op_emb", "prog_const_emb"):
        mod = getattr(m, mod_name)
        g = mod.weight.grad
        assert g is not None, f"Missing gradient on {mod_name}.weight"
        assert torch.isfinite(g).all(), f"Non-finite gradient on {mod_name}.weight"
        assert float(g.abs().sum().item()) > 0.0, f"Zero gradient on {mod_name}.weight"
