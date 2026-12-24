"""Comprehensive pytest suite for ELENDIL V10 · Briareus V4 + Gauntlet V10 Anti-Shortcut Suite."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from anra_v5.palantiri import verify_pinned_notebook_bytes
from experiments.v10.briareus_v4 import (
    RoPESpanParser,
    build_v10_model,
    compute_v10_loss,
    solve_width_for_scale,
)
from experiments.v10.campaign_v10 import run_v10_wave
from experiments.v10.gauntlet_v10_stress import (
    audit_v10_components,
    evaluate_v10_gauntlet_stress,
    run_gauntlet_v10_selfcheck,
)
from experiments.v10.notebook_v10 import build_v10_notebook, emit_all_v10_notebooks
from experiments.v10.recipes import V10_RECIPES
from experiments.v10.registry_v10 import V10_WAVES, build_v10_full_registry, build_v10_wave_jobs
from experiments.v10.worker_v10 import build_v10_optimizer, run_v10_job
from experiments.v10.world_v10 import (
    make_v10_binding_episode,
    make_v10_code_trace_episode,
    make_v10_layout_ladder_panel,
    make_v10_multitask_continual_batch,
    make_v10_r3_in_r2_composed_episode,
    make_v10_r3_mod11_episode,
)


def test_v10_meta_width_solving_exact_scales() -> None:
    for rid in ("v10_briareus_v4_unified", "v10_transformer_unified", "v10_r2_rel_post", "v10_transformer_r2"):
        rec = V10_RECIPES[rid]
        for scale, target in (("S9", 9_000_000), ("S20", 20_000_000), ("S50", 50_000_000)):
            w = solve_width_for_scale(rec, scale, num_values=16)
            assert w % 8 == 0 and 16 <= w <= 2048
            with torch.device("meta"):
                m = build_v10_model(rid, scale=scale, num_values=16, override_width=w)
                n_params = sum(p.numel() for p in m.parameters())
            rel_err = abs(n_params - target) / target
            assert rel_err < 0.08, f"{rid} {scale}: w={w} got {n_params:,} vs {target:,} (err={rel_err:.3f})"


def test_v10_worlds_dual_verified_and_zero_leakage() -> None:
    ep_r2 = make_v10_binding_episode("u1", length=6, slots=4, modulus=7, inert_pad=4, distractor_tokens=3, interleave_pad=True)
    assert len(ep_r2["final"]) == 4 and all(0 <= v < 7 for v in ep_r2["final"])

    ep_r3 = make_v10_r3_mod11_episode("u2", ambiguous=False)
    assert ep_r3["identifiable"] is True and ep_r3["abstain_expected"] is False
    ep_r3_amb = make_v10_r3_mod11_episode("u3", ambiguous=True)
    assert ep_r3_amb["abstain_expected"] is True

    ep_comp = make_v10_r3_in_r2_composed_episode("u4", length=4, slots=4)
    assert len(ep_comp["program"][0]) == 5 and ep_comp["n_induced_steps"] >= 1
    assert all(0 <= v < 11 for v in ep_comp["final"])

    for task in ("A", "B", "C"):
        b = make_v10_multitask_continual_batch(task, seed=7, step=0, batch_size=8)
        assert len(b["final"]) == 8

    for i in range(12):
        ep_code = make_v10_code_trace_episode(f"c{i}", length=6, with_branch=True, with_distractor=True)
        assert len(ep_code["raw_bytes"]) > 10 and all(v > 0 for v in ep_code["raw_bytes"])

    ladder = make_v10_layout_ladder_panel(seed=9, lengths=(4, 16, 32, 64), per_length=2)
    assert len(ladder) == 8


def test_rope_span_parser_extrapolates_and_handles_all_pad() -> None:
    parser = RoPESpanParser(width=32, n_layers=2, n_heads=4)
    raw = torch.zeros(2, 48, dtype=torch.long)
    raw[1, :32] = torch.randint(1, 200, (32,))
    enc_seq, enc_k, pad_mask = parser.encode_sequence(raw)
    assert torch.isfinite(enc_seq).all()
    h = enc_seq.mean(dim=1)
    mu = torch.full((2,), -1.0)
    for t in range(16):
        out = parser.step_cursor(enc_seq, enc_k, pad_mask, h, mu, step_index=t)
        h = out["cursor_h"]
        mu = out["mu_t"]
        assert torch.isfinite(out["span_ctx"]).all() and torch.isfinite(mu).all()


def test_surgical_subspace_protector_v2_multitask_and_anchor() -> None:
    model = build_v10_model("v10_r4_abc_csb_v2_primreplay", scale="tiny", seed=7)
    b_a = make_v10_multitask_continual_batch("A", seed=7, step=0, batch_size=8)
    loss_a, _ = compute_v10_loss(model, b_a)
    loss_a.backward()
    model.protector.accumulate_grad(model, max_batches=4, per_batch_rank=4)
    snap_a = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert model.protector.consolidate(model, snap_a) > 0 and model.protector.consolidated
    assert float(model.protector.subspace_anchor_loss(model).item()) == 0.0

    target_name = next(iter(model.protector._bases))
    param = dict(model.named_parameters())[target_name]
    basis = model.protector._bases[target_name]
    with torch.no_grad():
        v_in = basis[:, 0].reshape(1, -1).expand(param.shape[0], -1).reshape_as(param)
        param.add_(0.5 * v_in)
    assert float(model.protector.subspace_anchor_loss(model).item()) > 0.001

    model.zero_grad(set_to_none=True)
    b_b = make_v10_multitask_continual_batch("B", seed=7, step=1, batch_size=8)
    loss_b, _ = compute_v10_loss(model, b_b)
    loss_b.backward()
    assert model.protector.project_gradients(model) > 0
    model.protector.accumulate_grad(model, max_batches=2, per_batch_rank=2)
    snap_b = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert model.protector.consolidate(model, snap_b) > 0 and model.protector._task_count == 2


def test_factorized_bayesian_bank_unscaled_param_group_and_grads() -> None:
    model = build_v10_model("v10_r3_bayes_v2", scale="tiny", seed=7)
    opt = build_v10_optimizer(model, main_lr=1e-4, bank_lr=1.5e-3)
    groups = {g["group_name"]: g for g in opt.param_groups}
    assert groups["main"]["lr"] == pytest.approx(1e-4)
    assert groups["demo_bank"]["lr"] == pytest.approx(1.5e-3)
    assert groups["demo_bank"]["weight_decay"] == 0.01

    eps = [make_v10_r3_mod11_episode(f"g{i}", ambiguous=(i % 4 == 3)) for i in range(8)]
    max_k = max(len(e["model_demos"]) for e in eps)
    batch = {
        "initial": [[e["model_query_x"]] for e in eps],
        "demos": [e["model_demos"] + [e["model_demos"][-1]] * (max_k - len(e["model_demos"])) for e in eps],
        "final": [[e["model_query_y"]] for e in eps],
        "abstain_target": [1.0 if e["abstain_expected"] else 0.0 for e in eps],
    }
    loss, _ = compute_v10_loss(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.bank_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0


def test_gauntlet_v10_selfcheck_and_component_audit() -> None:
    sc = run_gauntlet_v10_selfcheck()
    assert sc["passed"] is True
    pols = {p["policy"]: p for p in sc["policies"]}
    assert pols["exact_oracle"]["t1_paired_both_correct"] == 1.0
    assert pols["exact_oracle"]["t5_branch_paired_both_correct"] == 1.0
    assert pols["copy_initial"]["shortcut_detected"] is True
    assert pols["random_uniform"]["shortcut_detected"] is True

    # Verify BriareusV4Model + MatchedTransformerBaseline stress + ablation restore weights exactly
    m_b = build_v10_model("v10_briareus_v4_unified", scale="tiny", seed=7)
    out_b = evaluate_v10_gauntlet_stress(m_b, {"family": "UNIFIED", "seed": 7, "tiny": True}, include_sealed=True)
    assert set(("T1_binding_counterfactual", "T2_raw_invariance", "T3_induction_integrity", "T4_continual_integrity", "T5_code_trace_integrity", "sealed_confirm")).issubset(out_b["stress"].keys())
    assert out_b["component_audit"]["weights_restored_exactly"] is True
    assert out_b["component_audit"]["all_finite"] is True
    assert "disable_parser_cursor" in out_b["component_audit"]["ablations"]

    m_t = build_v10_model("v10_transformer_unified", scale="tiny", seed=7)
    aud_t = audit_v10_components(m_t, seed=7, tiny=True)
    assert aud_t["weights_restored_exactly"] is True
    assert aud_t["ablations"]["status"] == "not_applicable_transformer_baseline"


def test_v10_worker_resume_and_gauntlet_cold_rescore(tmp_path: Path) -> None:
    jobs = build_v10_wave_jobs("v10_s20_full_suite", tiny=True)
    uni_job = next(j for j in jobs.values() if j["recipe_id"] == "v10_briareus_v4_unified")
    res1 = run_v10_job(uni_job, tmp_path, device="cpu", stop_after_updates=2, run_gauntlet_eval=False)
    assert res1["status"] == "INTERRUPTED_RESUMABLE" and Path(res1["checkpoint_path"]).is_file()

    res2 = run_v10_job(uni_job, tmp_path, device="cpu", resume_from=res1["checkpoint_path"], run_gauntlet_eval=True)
    assert res2["status"] == "COMPLETE"
    assert res2["updates_done"] == uni_job["updates"]
    assert res2["cold_rescore_verified"] is True
    assert "gauntlet_v10_stress" in res2 and "component_audit" in res2
    assert set(("r2_binding", "raw_layout_ladder", "r3_mod11", "r3_in_r2", "r4_abc", "code_trace")).issubset(res2["native_eval"].keys())


def test_v10_compressed_two_wave_campaign_and_notebooks(tmp_path: Path) -> None:
    reg = build_v10_full_registry(tiny=False)
    assert list(V10_WAVES) == ["v10_s20_full_suite", "v10_s50_sealed_confirm"]
    assert reg["counts_by_wave"]["v10_s20_full_suite"] == 39
    assert reg["counts_by_wave"]["v10_s50_sealed_confirm"] == 15
    assert reg["total_jobs"] == 54

    for wave in V10_WAVES:
        out_dir = tmp_path / wave
        status = run_v10_wave(
            wave=wave,
            source_commit="0" * 40,
            out_dir=out_dir,
            device="cpu",
            tiny=True,
            pilot=True,
            session_minutes=60.0,
        )
        assert status["completion"]["training_complete"] is True
        assert (out_dir / "GAUNTLET_V10_SCORECARD.json").is_file()
        assert Path(status["bundle"]["analysis_zip"]).is_file()

    fake_sha = "b" * 40
    paths = emit_all_v10_notebooks(fake_sha, out_dir=tmp_path / "nbs")
    assert len(paths) == 2
    for w, path in zip(V10_WAVES, paths):
        nb = build_v10_notebook(fake_sha, w)
        assert verify_pinned_notebook_bytes(path, nb)["match"] is True
