"""Unit & contract tests for JANUS NOVA TWO & scaled JANUS NOVA ONE (`S20 / S50 / S100`)."""

from __future__ import annotations

import dataclasses
import json
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge
from gauntlet.ivil.diagnostics import audit_causal_future_mask
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.curriculum import build_gauntlet_stage0_dataset
from janus_nova_two.gauntlet_wiring import (
    build_ivil_subject,
    build_stage0_loss_fns,
    build_v4_adapter,
    weight_digest,
)
from janus_nova_two.nova2_model import _parallel_causal_ssm_scan
from janus_nova_two.nova_tests import run_gauntlet_nova_suite
from janus_nova_two.specs import BYTE_BOS, BYTE_PAD


def test_parameter_matching_across_s20_s50_s100() -> None:
    for tier, target in (("s20", 20_000_000), ("s50", 50_000_000), ("s100", 100_000_000)):
        m1 = JanusNovaOneScaledLM(get_tier_spec(tier, "nova1"))
        m2 = JanusNovaTwoModel(get_tier_spec(tier, "nova2"))
        p1, p2 = m1.parameter_count(), m2.parameter_count()
        assert abs(p1 - target) / target <= 0.05, f"{tier} nova1={p1}"
        assert abs(p2 - target) / target <= 0.05, f"{tier} nova2={p2}"
        assert abs(p2 - p1) / p1 <= 0.025, f"{tier} mismatch: nova1={p1}, nova2={p2}"


def test_strict_causal_zero_leakage_both_models() -> None:
    for cls, arch in ((JanusNovaOneScaledLM, "nova1"), (JanusNovaTwoModel, "nova2")):
        m = cls(get_tier_spec("pilot", arch))
        m.eval()
        res = audit_causal_future_mask(m, seq_len=24, vocab_size=120, device="cpu", seed=31)
        assert float(res.get("max_future_leak", 1.0)) <= 1e-6, f"{arch} leaked future: {res}"


def test_ablations_restore_weights_and_nova_suite_runs() -> None:
    m2 = JanusNovaTwoModel(get_tier_spec("pilot", "nova2"))
    d0 = weight_digest(m2)
    out = run_gauntlet_nova_suite(m2, seed_base=995900, n_per_pillar=4)
    assert out["T6_weights_restored_exact"] is True
    assert weight_digest(m2) == d0
    assert "zero_ssm" in out["T6_ablation_deltas_pp"]
    assert "zero_kv_memory" in out["T6_ablation_deltas_pp"]


def test_sham_mode_matches_parameter_count() -> None:
    spec = get_tier_spec("pilot", "nova2")
    full = JanusNovaTwoModel(spec, sham_mode=False)
    sham = JanusNovaTwoModel(spec, sham_mode=True)
    assert full.parameter_count() == sham.parameter_count()
    _ = GauntletBridge


def _ref_sequential_ssm_scan(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    b, t, d = g.shape
    h = torch.zeros(b, d, device=g.device, dtype=g.dtype)
    ys: list[torch.Tensor] = []
    omg = 1.0 - g
    for step in range(t):
        h = g[:, step] * h + omg[:, step] * u[:, step]
        ys.append(h)
    return torch.stack(ys, dim=1)


def test_parallel_ssm_scan_matches_sequential_and_strictly_causal() -> None:
    for dtype in (torch.float32, torch.float64):
        for seq_len in (1, 17, 32, 80, 224):
            gen = torch.Generator(device="cpu").manual_seed(1234 + seq_len)
            g0 = torch.sigmoid(torch.randn(2, seq_len, 16, generator=gen, dtype=dtype))
            u0 = torch.tanh(torch.randn(2, seq_len, 16, generator=gen, dtype=dtype))

            g_ref = g0.clone().requires_grad_(True)
            u_ref = u0.clone().requires_grad_(True)
            y_ref = _ref_sequential_ssm_scan(g_ref, u_ref)
            y_ref.sum().backward()

            g_par = g0.clone().requires_grad_(True)
            u_par = u0.clone().requires_grad_(True)
            y_par = _parallel_causal_ssm_scan(g_par, u_par, chunk_size=32)
            y_par.sum().backward()

            assert torch.allclose(y_par, y_ref, atol=1e-5, rtol=1e-5), f"val mismatch dtype={dtype} T={seq_len}"
            assert torch.allclose(g_par.grad, g_ref.grad, atol=1e-5, rtol=1e-5), f"g grad mismatch dtype={dtype} T={seq_len}"
            assert torch.allclose(u_par.grad, u_ref.grad, atol=1e-5, rtol=1e-5), f"u grad mismatch dtype={dtype} T={seq_len}"

    # Multi-chunk causal mask test (seq_len=80 > chunk_size=32)
    m2 = JanusNovaTwoModel(get_tier_spec("pilot", "nova2"))
    m2.eval()
    res = audit_causal_future_mask(m2, seq_len=80, vocab_size=120, device="cpu", seed=31)
    assert float(res.get("max_future_leak", 1.0)) <= 1e-6, f"nova2 multi-chunk leaked future: {res}"

    # Float64 central-FD vs autograd cosine > 0.9999 on SSM proj_in and attn qkv
    torch.manual_seed(19)
    m64 = JanusNovaTwoModel(get_tier_spec("pilot", "nova2")).double()
    m64.eval()
    g_in = torch.Generator(device="cpu").manual_seed(42)
    inp = torch.randint(32, 122, (2, 40), generator=g_in)
    inp[:, 0] = BYTE_BOS
    tgt = inp[:, 1:].contiguous()

    def _loss64() -> torch.Tensor:
        logits = m64.forward(inp)
        return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=BYTE_PAD)

    loss = _loss64()
    loss.backward()
    # Use eps=1e-4 since RMSNorm/SSM/KV upcast via .float() (FP32 precision floor)
    eps = 1e-4
    for target_name in ("blocks.0.ssm.proj_in.weight", "blocks.0.attn.qkv.weight"):
        p = dict(m64.named_parameters())[target_name]
        assert p.grad is not None
        g_flat = p.grad.detach().reshape(-1)
        p_flat = p.data.reshape(-1)
        n = g_flat.numel()
        pick = sorted({0, n // 3, (2 * n) // 3, n - 1})
        ag_v, fd_v = [], []
        with torch.no_grad():
            for i in pick:
                orig = p_flat[i].item()
                p_flat[i] = orig + eps
                lp = float(_loss64().item())
                p_flat[i] = orig - eps
                lm = float(_loss64().item())
                p_flat[i] = orig
                ag_v.append(float(g_flat[i].item()))
                fd_v.append((lp - lm) / (2.0 * eps))
        ag_t = torch.tensor(ag_v, dtype=torch.float64)
        fd_t = torch.tensor(fd_v, dtype=torch.float64)
        cos = float(F.cosine_similarity(ag_t.unsqueeze(0), fd_t.unsqueeze(0)).item())
        assert cos > 0.9999, f"float64 FD mismatch for {target_name}: cos={cos:.6f}"


def test_grad_checkpointing_ivil_hooks_and_stage0_pass(tmp_path: Path) -> None:
    s0_ds = build_gauntlet_stage0_dataset(seed=999007)
    for cls, arch in ((JanusNovaOneScaledLM, "nova1"), (JanusNovaTwoModel, "nova2")):
        spec = dataclasses.replace(get_tier_spec("pilot", arch), grad_checkpointing=True)
        model = cls(spec)
        assert model.use_grad_checkpointing is True

        subj = build_ivil_subject(model, subject_id=f"{arch}_gc_test", display_name=f"{arch}_gc_test", source_commit="test", seed=9917)
        hook_check = GauntletBridge.validate_ivil_subject_hooks(subj)
        assert hook_check.get("passed", False) is True, f"{arch} hook check failed: {hook_check}"
        assert model.use_grad_checkpointing is True

        loss_fn, w_loss_fn, step_fn = build_stage0_loss_fns(model, seed=9907)
        v4_adapter = build_v4_adapter(
            model,
            model_id=f"{arch}_gc_test",
            device="cpu",
            training_metadata={"seed": 7, "n_seeds": 1, "effective_batch_size": 8, "attempted_updates": 1, "successful_updates": 0},
        )
        s0 = GauntletBridge.run_v4_stage0_preflight(
            v4_adapter,
            dataset=s0_ds,
            loss_fn=loss_fn,
            weighted_loss_fn=w_loss_fn,
            train_step_fn=step_fn,
            out_dir=tmp_path / f"{arch}_stage0",
            fail_fast=True,
            causal_subject=subj,
            require_causal_mask=True,
        )
        assert s0.get("preflight_passed", False) is True, f"{arch} stage0 failed: {s0.get('counts')}"
        assert s0.get("has_adapter_error", False) is False, f"{arch} stage0 adapter errors: {s0.get('adapter_errors')}"
        assert model.use_grad_checkpointing is True


def test_sham_mode_passes_ivil_hooks_and_stage0_with_grad_checkpointing(tmp_path: Path) -> None:
    s0_ds = build_gauntlet_stage0_dataset(seed=999007)
    spec = dataclasses.replace(get_tier_spec("pilot", "nova2"), grad_checkpointing=True)
    model = JanusNovaTwoModel(spec, sham_mode=True)
    assert model.use_grad_checkpointing is True

    subj = build_ivil_subject(model, subject_id="nova2_sham_gc_test", display_name="nova2_sham_gc_test", source_commit="test", seed=9917)
    hook_check = GauntletBridge.validate_ivil_subject_hooks(subj)
    assert hook_check.get("passed", False) is True, f"sham hook check failed: {hook_check}"
    assert model.use_grad_checkpointing is True

    loss_fn, w_loss_fn, step_fn = build_stage0_loss_fns(model, seed=9907)
    v4_adapter = build_v4_adapter(
        model,
        model_id="nova2_sham_gc_test",
        device="cpu",
        training_metadata={"seed": 7, "n_seeds": 1, "effective_batch_size": 8, "attempted_updates": 1, "successful_updates": 0},
    )
    s0 = GauntletBridge.run_v4_stage0_preflight(
        v4_adapter,
        dataset=s0_ds,
        loss_fn=loss_fn,
        weighted_loss_fn=w_loss_fn,
        train_step_fn=step_fn,
        out_dir=tmp_path / "nova2_sham_stage0",
        fail_fast=True,
        causal_subject=subj,
        require_causal_mask=True,
    )
    assert s0.get("preflight_passed", False) is True, f"sham stage0 failed: {s0.get('counts')}"
    assert s0.get("counts", {}).get("PASS") == 10, f"unexpected sham counts: {s0.get('counts')}"
    assert s0.get("counts", {}).get("FAIL") == 0
    assert s0.get("has_adapter_error", False) is False
    assert s0.get("causal_leakage_gate", {}).get("causal_mask_status") == "PASS"
    assert s0.get("causal_leakage_gate", {}).get("passed") is True
    cm_res = audit_causal_future_mask(model.eval(), seq_len=40, vocab_size=120, device="cpu", seed=31)
    assert float(cm_res.get("max_future_leak", 1.0)) <= 1e-6
    assert model.use_grad_checkpointing is True


def test_restore_prior_resume_jobs_zip_and_unzipped_dir(tmp_path: Path) -> None:
    from janus_nova_two.campaign import CURRICULUM_VERSION, _restore_prior_resume_jobs

    input_root = tmp_path / "kaggle_input"
    out_root = tmp_path / "out"
    input_root.mkdir()
    out_root.mkdir()

    # Case 1: Zipped resume archive with one matching v2 job + one legacy v1 job (must be rejected)
    zip_path = input_root / "BALAH_JANUS_NOVA12_RESUME.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "jobs/nova1_s20_s7/DONE.json",
            json.dumps({"job_id": "nova1_s20_s7", "curriculum_version": CURRICULUM_VERSION}),
        )
        zf.writestr("jobs/nova1_s20_s7/nova1_s20_s7_fp16.pt", b"pt1")
        zf.writestr("jobs/nova1_s20_s19/DONE.json", json.dumps({"job_id": "nova1_s20_s19"}))
        zf.writestr("jobs/nova1_s20_s19/nova1_s20_s19_fp16.pt", b"legacy_pt")

    # Case 2: Auto-unzipped Kaggle Dataset directory (matching v2 + rejected legacy)
    unzipped_job = input_root / "my-resume-dataset" / "jobs" / "nova2_s100_s7"
    unzipped_job.mkdir(parents=True)
    (unzipped_job / "DONE.json").write_text(
        json.dumps({"job_id": "nova2_s100_s7", "curriculum_version": CURRICULUM_VERSION}),
        encoding="utf-8",
    )
    (unzipped_job / "nova2_s100_s7_fp16.pt").write_bytes(b"pt2")

    legacy_dir = input_root / "my-resume-dataset" / "jobs" / "nova2_s50_s7"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "DONE.json").write_text(
        json.dumps({"job_id": "nova2_s50_s7", "curriculum_version": "legacy-v1"}),
        encoding="utf-8",
    )
    (legacy_dir / "nova2_s50_s7_fp16.pt").write_bytes(b"legacy2")

    restored = _restore_prior_resume_jobs(input_root, out_root)
    assert restored == 2
    assert (out_root / "jobs" / "nova1_s20_s7" / "DONE.json").is_file()
    assert (out_root / "jobs" / "nova1_s20_s7" / "nova1_s20_s7_fp16.pt").read_bytes() == b"pt1"
    assert (out_root / "jobs" / "nova2_s100_s7" / "DONE.json").is_file()
    assert (out_root / "jobs" / "nova2_s100_s7" / "nova2_s100_s7_fp16.pt").read_bytes() == b"pt2"
    # Legacy v1 entries must NOT be restored into a v2 deep run
    assert not (out_root / "jobs" / "nova1_s20_s19").exists()
    assert not (out_root / "jobs" / "nova2_s50_s7").exists()

    # Re-running restore is idempotent
    assert _restore_prior_resume_jobs(input_root, out_root) == 0


def test_deep_10pillar_curriculum_surfaces_and_t9_t10() -> None:
    from janus_nova_two.curriculum import PILLARS_PHASE1, PILLARS_PHASE2, make_example

    assert len(PILLARS_PHASE1) == 10
    assert len(PILLARS_PHASE2) == 4
    for fam in PILLARS_PHASE1 + PILLARS_PHASE2:
        for style in (0, 1, 2, 3):
            ex = make_example(fam, 4242 + style, surface_style=style)
            assert ex["family"] == fam
            assert isinstance(ex["prompt"], str) and len(ex["prompt"]) > 20
            assert ex["gold"] in ex["candidates"]
            assert len(ex["candidates"]) >= 2

    m2 = JanusNovaTwoModel(get_tier_spec("pilot", "nova2"))
    d0 = weight_digest(m2)
    out = run_gauntlet_nova_suite(m2, seed_base=995900, n_per_pillar=4)
    assert out["schema"] == "gauntlet-nova-10pillar-v2"
    assert "T9_icl_rule_induction_pct" in out
    assert "T10_belief_rev_and_recall_pct" in out
    assert out["T6_weights_restored_exact"] is True
    assert weight_digest(m2) == d0
