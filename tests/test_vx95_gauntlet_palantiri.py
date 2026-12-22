"""End-to-end integration tests: Gauntlet V9.5 + Palantiri V9.5 + Briareus + Importer."""

import json
from pathlib import Path

import pytest
import torch

from anra_v5.palantiri import restore_exact_training_snapshot
from experiments.vx95.briareus import build_briareus
from experiments.vx95.campaign import run_wave, validate_session_budget
from experiments.vx95.importer import compute_factorial_interaction, import_vx95_bundle
from experiments.vx95.judge import evaluate_briareus_with_gauntlet
from experiments.vx95.registry import build_wave_jobs
from experiments.vx95.worker import run_job
from gauntlet.v95 import CaseStatus, build_v95_benchmark_suite, cold_rescore_bundle


def test_session_budget_rejects_11h_uncheckpointed_run():
    assert validate_session_budget(480.0, 25.0) == 455.0
    assert validate_session_budget(600.0, 25.0) == 575.0
    with pytest.raises(ValueError, match="un-checkpointed"):
        validate_session_budget(660.0, 25.0)
    with pytest.raises(ValueError, match="export_reserve_minutes"):
        validate_session_budget(480.0, 10.0)


def test_interrupted_and_resumed_matches_uninterrupted_bitwise(tmp_path: Path):
    job = next(iter(build_wave_jobs("wave2_briareus_core", tiny=True).values()))
    job["updates"] = 4

    # Uninterrupted run
    r_full = run_job(job, tmp_path / "full", device="cpu", run_gauntlet_eval=True)
    assert r_full["status"] == "COMPLETE"
    assert r_full["cold_rescore_verified"] is True

    # Interrupted after update 2, then resumed to 4
    r_mid = run_job(job, tmp_path / "resumed", device="cpu", stop_after_updates=2, run_gauntlet_eval=False)
    assert r_mid["status"] == "INTERRUPTED_RESUMABLE"
    assert r_mid["updates_done"] == 2

    r_res = run_job(
        job,
        tmp_path / "resumed",
        device="cpu",
        resume_from=r_mid["checkpoint_path"],
        run_gauntlet_eval=True,
    )
    assert r_res["status"] == "COMPLETE"
    assert r_res["param_sha256"] == r_full["param_sha256"], "Resumed weights must match uninterrupted bitwise on CPU!"
    # Completed optimizer states are pruned to avoid Kaggle 20 GB /kaggle/working ENOSPC
    assert r_res["checkpoint_path"] is None
    assert not Path(r_mid["checkpoint_path"]).exists()


def test_corrupt_and_mismatched_checkpoint_fails_closed(tmp_path: Path):
    job = next(iter(build_wave_jobs("wave2_briareus_core", tiny=True).values()))
    r_mid = run_job(job, tmp_path / "ok", device="cpu", stop_after_updates=2, run_gauntlet_eval=False)
    ckpt = Path(r_mid["checkpoint_path"])

    model = build_briareus(job["recipe_id"], scale=job["scale"], seed=job["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"])

    # Wrong parent_id must fail closed
    with pytest.raises(Exception):
        restore_exact_training_snapshot(
            ckpt,
            model=model,
            optimizer=opt,
            expected_parent_id="WRONG-PARENT",
            expected_planned_updates=job["updates"],
            expected_effective_batch_size=job["batch"],
        )

    # Tampered checkpoint bytes must fail closed
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"corrupted-checkpoint-bytes")
    with pytest.raises(Exception):
        restore_exact_training_snapshot(
            bad,
            model=model,
            optimizer=opt,
            expected_parent_id=f"vx95-{job['recipe_id']}-{job['scale']}-{job['seed']}",
            expected_planned_updates=job["updates"],
            expected_effective_batch_size=job["batch"],
        )


def test_deliberately_wrong_answer_fails_gauntlet_cold_rescore(tmp_path: Path):
    model = build_briareus("r5_integrated_joint", scale="tiny", seed=7)
    eval_dir = tmp_path / "gauntlet_eval"
    cases = build_v95_benchmark_suite(include_sealed=False)
    res = evaluate_briareus_with_gauntlet(model, subject_id="r5_test", seed=7, out_dir=eval_dir, cases=cases)
    assert res["cold_rescore"]["digest_verified"] is True

    # Tamper a prediction in RAW_PREDICTIONS.json -> cold rescore MUST detect mismatch
    raw_file = eval_dir / "RAW_PREDICTIONS.json"
    doc = json.loads(raw_file.read_text(encoding="utf-8"))
    doc["predictions"][0]["answer"] = "WRONG_DELIBERATE_ANSWER"
    raw_file.write_text(json.dumps(doc), encoding="utf-8")
    tampered = cold_rescore_bundle(eval_dir, cases)
    assert tampered["digest_verified"] is False


def test_campaign_export_only_never_trains_and_importer_verifies(tmp_path: Path):
    out = tmp_path / "wave1"
    run = run_wave(
        wave="wave1_audit_anchors",
        out_dir=out,
        source_commit="a" * 40,
        tiny=True,
        pilot_only=True,
    )
    assert run["training_invoked"] is True
    assert run["exported"]["bundle"]["resume_zip"]

    resume_zip = Path(run["exported"]["bundle"]["resume_zip"])
    analysis_zip = Path(run["exported"]["bundle"]["analysis_zip"])
    imp = import_vx95_bundle(resume_zip, analysis_zip=analysis_zip, extract_dir=tmp_path / "extract")
    assert imp["verified"] is True
    assert imp["total_manifest_jobs"] == 2

    # Export-only must NOT invoke training
    exp = run_wave(
        wave="wave1_audit_anchors",
        out_dir=out,
        source_commit="a" * 40,
        tiny=True,
        pilot_only=True,
        export_only=True,
    )
    assert exp["training_invoked"] is False

    # Verify interaction formula helper
    assert compute_factorial_interaction(score_ab=0.90, score_a=0.80, score_b=0.75, score_neither=0.60) == -0.05
