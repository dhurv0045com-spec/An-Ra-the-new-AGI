"""Comprehensive CPU tests for all VX9.5 Briareus arrangements (R0-R5 + Briareus-DG)."""

import io

import pytest
import torch

from experiments.vx95.briareus import (
    SCALE_PARAM_TARGETS,
    build_briareus,
    compute_briareus_loss,
    solve_width_for_scale,
)
from experiments.vx95.recipes import VX95_RECIPES
from experiments.vx95.world_vx95 import (
    enumerate_consistent_mod11_quadratics,
    make_layout_ladder_panel,
    make_r2_binding_episode,
    make_r3_novel_mod11_episode,
    make_r4_continual_batch,
    public_model_view,
)
from v5_training.optimizer import validate_parameter_ownership


def _sample_batch(with_demos: bool = False):
    eps = [make_r2_binding_episode(f"test-{i}", length=3, slots=4, modulus=7) for i in range(4)]
    batch = {
        "initial": [e["initial"] for e in eps],
        "program": [[list(op[:3]) for op in e["program"]] for e in eps],
        "adj": [e["adj"] for e in eps],
        "final": [e["final"] for e in eps],
        "abstain_target": [0.0, 1.0, 0.0, 1.0],
    }
    if with_demos:
        batch["demos"] = [[[1, 3], [2, 5], [4, 2]] for _ in eps]
    return batch


def test_all_registered_recipes_build_forward_backward_update_and_reload():
    for recipe_id, rec in VX95_RECIPES.items():
        model = build_briareus(recipe_id, scale="tiny", seed=7)
        batch = _sample_batch(with_demos=(model.demo_encoder is not None))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        validate_parameter_ownership(model, opt, allow_frozen=True)

        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        loss, metrics = compute_briareus_loss(model, batch)
        assert torch.isfinite(loss), f"{recipe_id}: non-finite loss"
        assert metrics["total"] >= 0.0

        opt.zero_grad()
        loss.backward()
        nonzero = [
            n for n, p in model.named_parameters()
            if p.grad is not None and float(p.grad.abs().max()) > 0.0
        ]
        assert len(nonzero) > 0, f"{recipe_id}: ZERO nonzero gradients (X6 defect guard!)"
        opt.step()

        changed = [n for n, p in model.named_parameters() if not torch.equal(before[n], p.detach())]
        assert len(changed) > 0, f"{recipe_id}: no parameter updated"

        # Save / reload exact parity
        model.eval()
        inp = torch.tensor(batch["initial"], dtype=torch.long)
        prog = torch.tensor(batch["program"], dtype=torch.long)
        demos = torch.tensor(batch["demos"], dtype=torch.long) if "demos" in batch else None
        with torch.no_grad():
            p1 = model(inp, program=prog, demos=demos)["final_logits"].clone()
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        model.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True), strict=True)
        with torch.no_grad():
            p2 = model(inp, program=prog, demos=demos)["final_logits"]
        assert torch.equal(p1, p2), f"{recipe_id}: save/reload mismatch"


def test_reversible_interventions_change_outputs_on_r5_and_dg():
    m_r5 = build_briareus("r5_integrated_joint", scale="tiny", seed=11)
    m_r5.eval()
    batch = _sample_batch(with_demos=True)
    inp = torch.tensor(batch["initial"], dtype=torch.long)
    prog = torch.tensor(batch["program"], dtype=torch.long)
    adj = torch.tensor(batch["adj"], dtype=torch.float32)
    demos = torch.tensor(batch["demos"], dtype=torch.long)
    with torch.no_grad():
        base_out = m_r5(inp, program=prog, adj=adj, demos=demos)["final_logits"]
        with m_r5.ablate_mechanism("disable_relational"):
            no_rel = m_r5(inp, program=prog, adj=adj, demos=demos)["final_logits"]
        with m_r5.ablate_mechanism("disable_dg"):
            no_dg = m_r5(inp, program=prog, adj=adj, demos=demos)["final_logits"]
        with m_r5.ablate_mechanism("disable_shared"):
            no_shr = m_r5(inp, program=prog, adj=adj, demos=demos)["final_logits"]
        restored = m_r5(inp, program=prog, adj=adj, demos=demos)["final_logits"]
    assert not torch.equal(base_out, no_rel)
    assert not torch.equal(base_out, no_dg)
    assert not torch.equal(base_out, no_shr)
    assert torch.equal(base_out, restored)


def test_subspace_protector_dsr_and_csb_gsnp_project_gradients():
    for rid in ("r4_ab_dsr_n09_noreplay", "r4_ab_csb_gsnp_noreplay", "r4_ab_csb_gsnp_scope_shared_proj"):
        m = build_briareus(rid, scale="tiny", seed=7)
        b_a = make_r4_continual_batch("A", seed=7, step=0, batch_size=4)
        loss_a, _ = compute_briareus_loss(m, b_a)
        m.zero_grad()
        loss_a.backward()
        snap = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        count = m.protector.consolidate(m, snap)
        assert count > 0

        b_b = make_r4_continual_batch("B", seed=7, step=1, batch_size=4)
        loss_b, _ = compute_briareus_loss(m, b_b)
        m.zero_grad()
        loss_b.backward()
        projected = m.protector.project_gradients(m)
        assert projected > 0


def test_novel_mod11_enumerator_and_zero_leakage_view():
    ep_clean = make_r3_novel_mod11_episode("u1", ambiguous=False)
    ep_amb = make_r3_novel_mod11_episode("u2", ambiguous=True)
    # 3 distinct points uniquely pin a quadratic over GF(11)
    assert ep_clean["identifiable"] is True
    # 2 points leave quadratic underdetermined -> abstention expected
    assert ep_amb["identifiable"] is False
    assert ep_amb["abstain_expected"] is True

    view = public_model_view(ep_clean)
    assert "private_coeff" not in view
    assert "abstain_expected" not in view
    assert "identifiable" not in view

    # Verify independent layout ladder inert padding check passes
    ladder = make_layout_ladder_panel(seed=701, per_length=2)
    assert len(ladder) == 12
    check = enumerate_consistent_mod11_quadratics(ep_clean["model_demos"], ep_clean["model_query_x"])
    assert check["identifiable"] is True


def test_real_scale_width_solver_and_direct_n07_paths():
    # S9/S20/S50 width solver must scale genuinely above toy widths (48/64/96)
    rec = VX95_RECIPES["r1_shared"]
    w9 = solve_width_for_scale(rec, "S9")
    w20 = solve_width_for_scale(rec, "S20")
    w50 = solve_width_for_scale(rec, "S50")
    assert w9 > 500
    assert w20 > w9
    assert w50 > w20
    assert SCALE_PARAM_TARGETS["S9"] == 9_000_000

    # Matrix-free direct step for r3_direct_supplied
    m_dir = build_briareus("r3_direct_supplied", scale="tiny", seed=7, modulus=11)
    assert m_dir.demo_bank is None
    assert m_dir.direct_step is not None

    # N07 vs sham residual competence gate
    m_n07 = build_briareus("r3_n07", scale="tiny", seed=7, modulus=11)
    m_sham = build_briareus("r3_n07_sham", scale="tiny", seed=7, modulus=11)
    assert m_n07.n07_gate is not None and m_n07.n07_mode is True
    assert m_sham.n07_gate is not None and m_sham.n07_mode == "sham"


def test_v3_program_reading_step_mask_bayesian_bank_and_padding_invariance():
    from experiments.vx95.briareus import BayesianOperatorBank

    # 1. Model with learned routing (use_supplied=False) MUST respond to 4-col program changes
    m_r0 = build_briareus("r0_pref_plus", scale="tiny", seed=7, modulus=7)
    m_r0.eval()
    init = torch.tensor([[1, 2, 3, 4], [5, 0, 6, 2]], dtype=torch.long)
    prog_a = torch.tensor([
        [[0, 1, 2, 3], [2, 0, 4, 1]],
        [[1, 2, 3, 5], [3, 1, 6, 0]],
    ], dtype=torch.long)
    prog_b = torch.tensor([
        [[3, 2, 5, 4], [1, 3, 2, 6]],
        [[0, 3, 1, 2], [2, 0, 5, 4]],
    ], dtype=torch.long)
    with torch.no_grad():
        out_a = m_r0(init, program=prog_a)["final_logits"]
        out_b = m_r0(init, program=prog_b)["final_logits"]
    assert not torch.equal(out_a, out_b), "BriareusModel must read 4-col program even with learned routing!"

    # 2. step_mask=0 on step 1 MUST perform an exact identity no-op on local_logits
    mask_1 = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
    mask_10 = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        loc_step1 = m_r0(init, program=prog_a[:, :1], step_mask=mask_1)["local_logits"]
        loc_masked = m_r0(init, program=prog_a, step_mask=mask_10)["local_logits"]
    assert torch.allclose(loc_step1, loc_masked, atol=1e-6), "Masked step must leave local_logits unchanged!"

    # 3. BayesianOperatorBank + padding-invariant n_distinct abstention (K=2 unpadded == K=3 duplicate-padded)
    m_r3 = build_briareus("r3_center_learned", scale="tiny", seed=7, modulus=11)
    m_r3_ptr = build_briareus("r3_pointer", scale="tiny", seed=7, modulus=11)
    assert isinstance(m_r3.demo_bank, BayesianOperatorBank)
    assert m_r3.demo_ptr_attn is None
    assert m_r3_ptr.demo_ptr_attn is not None

    m_r3.eval()
    qx = torch.tensor([[2]], dtype=torch.long)
    demos_k2 = torch.tensor([[[1, 3], [4, 5]]], dtype=torch.long)
    demos_k3_dup = torch.tensor([[[1, 3], [4, 5], [4, 5]]], dtype=torch.long)
    with torch.no_grad():
        out_k2 = m_r3(qx, demos=demos_k2, steps=1)
        out_k3 = m_r3(qx, demos=demos_k3_dup, steps=1)
    assert torch.allclose(out_k2["post_ent"], out_k3["post_ent"], atol=1e-5)
    assert torch.allclose(out_k2["inferred_mat"], out_k3["inferred_mat"], atol=1e-5)

    # 4. Multi-batch SubspaceProtector.accumulate_grad captures and consolidates cleanly
    m_r4 = build_briareus("r4_ab_csb_gsnp_primreplay", scale="tiny", seed=7, modulus=7)
    for step in range(3):
        b = make_r4_continual_batch("A", seed=7, step=step, batch_size=4)
        loss, _ = compute_briareus_loss(m_r4, b)
        m_r4.zero_grad()
        loss.backward()
        assert m_r4.protector.accumulate_grad(m_r4) > 0
    snap = {n: p.grad.detach().clone() for n, p in m_r4.named_parameters() if p.grad is not None}
    assert m_r4.protector.consolidate(m_r4, snap) > 0
    assert m_r4.protector.consolidated is True
