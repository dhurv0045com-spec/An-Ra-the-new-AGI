"""Comprehensive acceptance test suite for V8-X8 (HEXCORE + GAUNTLET + Palantiri Level 7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from anra_v5.palantiri import decode_generated_bytes
from experiments.x7.objectives import _encode
from experiments.x8.data import (
    audit_curator_identifiability,
    build_x8_split_catalog,
    public_oracle_solve,
    verify_x8_split_custody,
    x8_training_batch,
)
from experiments.x8.gauntlet import (
    evaluate_complete_model,
    qualify_pretrain,
    recommend_corrective_action,
    run_negative_discovery_suite,
)
from experiments.x8.models import (
    X8_ALL_ARCHITECTURES,
    X8_HEXCORE_ARCHITECTURES,
    build_x8_model,
    parameter_parity_report,
)
from experiments.x8.notebook import build_x8_notebook, validate_x8_notebook
from experiments.x8.objectives import build_x8_optimizer, compute_x8_loss
from experiments.x8.plan import X8JobSpec, build_x8_registry
from experiments.x8.worker import run_x8_job


def test_gauntlet_negative_discovery_and_invariants_suite():
    res = run_negative_discovery_suite()
    assert res["all_passed"], json.dumps(res, indent=2)
    assert res["passed_count"] == res["total_count"] == 8
    assert res["tests"]["CE14_verifier_residual_stopping"]["gain"] > 0.0
    assert res["tests"]["CE31_N07_router_anti_starvation"]["grad_ratio"] > 50.0
    assert res["tests"]["D02_associative_scan_parity"]["max_forward_abs_error"] <= 1e-4
    assert res["tests"]["D02_associative_scan_parity"]["max_backward_abs_error"] <= 1e-4


def test_curator_identifiability_and_planted_split_leak_rejection():
    audit = audit_curator_identifiability()
    assert audit["full_rank_identifiable"]
    splits = build_x8_split_catalog(per_split=12, seed=80801, trajectory_supervision=True)
    for split_name, rows in splits.items():
        assert len(rows) == 12
        for row in rows:
            assert public_oracle_solve(row["prompt"]) == row["target"]
    clean = verify_x8_split_custody(splits)
    assert clean["passed"]

    # Planted leak must be caught (fail-closed)
    leaked = {k: list(v) for k, v in splits.items()}
    leaked["confirm"].append(leaked["train"][0])
    with pytest.raises(ValueError, match="SPLIT_DISJOINTNESS_VIOLATION"):
        verify_x8_split_custody(leaked)


def test_u0000_all_architectures_smoke_fp16_and_0xB5_decode():
    parity = parameter_parity_report(scale="tiny")
    assert parity["sham_parity_ok"]
    assert parity["sham_parity_delta"] == 0.0

    # Adversarial 0xB5 byte sequence must decode lossily without raising ValueError
    decoded = decode_generated_bytes([65, 0xB5, 66])
    assert isinstance(decoded, dict) and decoded["valid_utf8"] is False and isinstance(decoded["text"], str)

    for arch in X8_ALL_ARCHITECTURES:
        obj = "hexcore-combined" if arch in X8_HEXCORE_ARCHITECTURES else "pure-ce"
        rec = "curator_identifiable" if arch in X8_HEXCORE_ARCHITECTURES else "broad_fresh"
        q = qualify_pretrain(arch, obj, rec, scale="tiny", device="cpu", seed=7)
        assert q["passed"], f"Architecture {arch} failed pretrain qualification: {q['defects']}"
        assert q["fp16_autocast_passed"]


def test_causal_ablations_and_zero_arg_gate4_contract():
    model = build_x8_model("H-INT+", scale="tiny", seed=7)
    cases = x8_training_batch(7, 0, recipe="curator_identifiable", batch_size=4)
    ids, _, pos, mask, ends = _encode(cases, max_length=model.max_ctx, device=torch.device("cpu"))
    base_lp = model(ids, pos, mask, prompt_end_positions=ends)["log_p_unified"].detach()

    # Zero-arg ablate_mechanism() required by Palantiri Gate 4
    with model.ablate_mechanism():
        abl_lp = model(ids, pos, mask, prompt_end_positions=ends)["log_p_unified"].detach()
    assert float((base_lp - abl_lp).abs().max().item()) > 1e-4

    # All explicit C4-01 modes run cleanly
    for mode in ("disable_state_transport", "disable_attention", "invert_router", "disable_contractive", "disable_dsr", "disable_stopping"):
        with model.ablate_mechanism(mode):
            out = model(ids, pos, mask, prompt_end_positions=ends)
            assert torch.isfinite(out["log_p_unified"]).all()


def test_hexcore_muon_v2_and_continual_n09_dsr_job(tmp_path: Path):
    job = X8JobSpec(
        job_id="X8_TEST_DSR_N09_tiny_7",
        partition="X8B",
        stage="R-MEM",
        cohort="R2-DSR-N09",
        architecture="H-MEM+",
        scale="tiny",
        objective="hexcore-dsr-continual",
        recipe="continual_stream",
        seed=7,
        updates=6,
        continual_mode="dsr_n09",
    )
    rec = run_x8_job(
        job,
        output_dir=tmp_path,
        source_commit="a" * 40,
        device="cpu",
        scale_override="tiny",
        updates_override=6,
        batch_size=4,
    )
    assert rec["status"] == "COMPLETED"
    assert (tmp_path / job.job_id / "leaf_model.pt").is_file()
    assert (tmp_path / job.job_id / "GAUNTLET_PRETRAIN.json").is_file()
    assert (tmp_path / job.job_id / "GAUNTLET_POSTTRAIN.json").is_file()
    assert len(rec["dsr_commits"]) >= 2

    # Verify HexCoreMuonV2 executes cleanly on H-INT+
    m = build_x8_model("H-INT+", scale="tiny", seed=7)
    opt = build_x8_optimizer(m, objective="hexcore-combined", lr=1e-4)
    batch = x8_training_batch(7, 0, recipe="curator_identifiable", batch_size=4)
    loss, metrics = compute_x8_loss(m, batch, objective="hexcore-combined")
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    assert metrics["total_loss"] > 0.0


def test_registry_partitions_gauntlet_feedback_and_notebooks():
    all_jobs = build_x8_registry("ALL")
    x8a = build_x8_registry("X8A")
    x8b = build_x8_registry("X8B")
    assert len(all_jobs) == 69
    assert len(x8a) == 39
    assert len(x8b) == 30
    # Mandatory 9 original S50 fits + 6 HEXCORE S50 fits
    orig_s50 = [j for j in all_jobs if j.stage == "M1-S50"]
    hex_s50 = [j for j in all_jobs if j.stage == "S50-H"]
    assert len(orig_s50) == 9
    assert len(hex_s50) == 6

    # GAUNTLET feedback routing rules
    dec_collapse = recommend_corrective_action([{"flags": ["ROUTER_COLLAPSE"]}])
    assert dec_collapse["decision"]["corrective_arm"] == "G-N07-RESCUE"
    assert dec_collapse["auto_promoted_confirm"] is False

    dec_forget = recommend_corrective_action([{"flags": ["CATASTROPHIC_FORGETTING"]}])
    assert dec_forget["decision"]["corrective_arm"] == "G-N09-DSR-RESCUE"

    dec_traj = recommend_corrective_action([{"flags": ["TERMINAL_UNIDENTIFIABILITY"]}])
    assert dec_traj["decision"]["corrective_arm"] == "G-N08-TRAJSUP-CURATOR"

    # Both X8A and X8B notebooks compile & pass gate validation
    for part in ("X8A", "X8B"):
        nb = build_x8_notebook("b" * 40, partition=part)
        validate_x8_notebook(nb)


def test_confirm_lock_unlock_and_compatible_receipt_recovery(tmp_path: Path):
    import hashlib
    from anra_v5.palantiri import ConfirmLock
    from experiments.x8.launch import COMPATIBLE_SOURCE_COMMITS, discover_prior_receipts

    all_jobs = build_x8_registry("ALL")
    req_ids = [j.job_id for j in all_jobs]
    lock = ConfirmLock(tmp_path / "CONFIRM_LOCK.json")
    lock.seal(req_ids, protocol_sha256="p" * 64, source_commit="c" * 40)

    # Partial cohort must stay sealed
    partial = lock.unlock_if_ready(req_ids[:-1])
    assert partial["unlocked"] is False
    assert len(partial["pending_confirm_jobs"]) == 1

    # Complete cohort must unlock cleanly
    full = lock.unlock_if_ready(req_ids, reason="ALL_69_X8_JOBS_VERIFIED")
    assert full["unlocked"] is True
    assert full["pending_confirm_jobs"] == []

    # Prior receipts from compatible commit 15234f6e must be recovered without retraining
    prev_commit = next(iter(COMPATIBLE_SOURCE_COMMITS))
    j0 = all_jobs[0]
    jdir = tmp_path / "prior" / j0.job_id
    jdir.mkdir(parents=True)
    ckpt = jdir / "leaf_model.pt"
    ckpt.write_bytes(b"fake-checkpoint-bytes")
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    (jdir / "receipt.json").write_text(
        json.dumps(
            {
                "job_id": j0.job_id,
                "status": "COMPLETED",
                "source_commit": prev_commit,
                "checkpoint_path": "leaf_model.pt",
                "checkpoint_sha256": sha,
            }
        ),
        encoding="utf-8",
    )
    recovered = discover_prior_receipts([tmp_path / "prior"], all_jobs, "f" * 40)
    assert j0.job_id in recovered
