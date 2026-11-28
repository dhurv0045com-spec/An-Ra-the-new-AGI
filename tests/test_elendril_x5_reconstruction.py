"""Comprehensive CPU verification & acceptance tests for AN-RA V8-X5."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from anra_v5.palantiri import batched_rollout, verify_full_mode_dispatch
from experiments.x4.models import X4CognitiveModel, build_x4_backbone_spec
from experiments.x5 import (
    PublicOracleX5Decoder,
    X5EnvironmentKernel,
    X5_22_FAMILIES,
    X5_ARCHITECTURES,
    X5_OBJECTIVES,
    X5_SEMANTIC_EDIT_TYPES,
    analyze_b1_factorial_grid,
    audit_b1_realized_exposure,
    build_b1_cell_schedule,
    build_semantic_group,
    build_x5_campaign_ledger,
    build_x5_model,
    build_x5_split,
    evaluate_rec_difficulty_crosswalk,
    evaluate_x5_five_learning_modes,
    evaluate_x5_l0_l5_profile,
    evaluate_x5_trajectory_case,
    infer_x5_public_bound,
    make_case,
    run_x5_campaign,
    run_x5_end_to_end_canary,
    run_x5_resume_and_fault_suite,
    run_x5_stage_a_qualification,
    verify_x5_split_disjointness,
)


def test_stage_a_full_instrument_qualification_22_families() -> None:
    rep = run_x5_stage_a_qualification(canary=False)
    assert rep["all_passed"], f"Stage A qualification failed: {rep}"
    assert rep["split_disjointness"]["passed"]
    assert rep["shortcut_audit"]["oracle_accuracy"] == 1.0
    assert rep["shortcut_audit"]["public_oracle_gold_isolated"]
    assert rep["shortcut_audit"]["all_shortcuts_blocked"]
    assert rep["frozen_query_answer_dp"]["passed"]
    assert rep["frozen_query_answer_dp"]["bellman_residual"] < 1e-8
    assert rep["x4_crosswalk"]["passed"]
    assert rep["b30_grammar_norm"]["passed"]
    assert len(X5_22_FAMILIES) == 22


def test_b1_production_16384_schedule_and_realized_exposure_parity() -> None:
    # Full B1 S20 production schedule size: 1,024 steps * 16 = 16,384 presentations = 8,192 parent groups
    cells = [
        build_b1_cell_schedule(coverage=cov, exposure=exp, init_seed=7, steps=1024, batch_size=16, repeated_parent_groups=512)
        for cov in ("narrow", "broad")
        for exp in ("repeated", "fresh")
    ]
    for c in cells:
        assert c["total_presentations"] == 16384
        assert c["parent_group_visits"] == 8192
        assert len(c["presentations_by_family"]) == 22
        assert min(c["presentations_by_family"].values()) >= 700
        if c["exposure"] == "repeated":
            assert c["unique_parent_groups"] == 512
            assert c["min_group_visits"] == 16
            assert c["max_group_visits"] == 16
        else:
            assert c["unique_parent_groups"] == 8192
    audit = audit_b1_realized_exposure(cells)
    assert audit["passed"], f"Production B1 realized exposure audit failed: {audit}"


def test_b1_immutable_x4_rref_and_seed_state_parity() -> None:
    m_x4 = X4CognitiveModel("R-Ref", build_x4_backbone_spec("tiny"), seed=7)
    m_x5 = build_x5_model("R-Ref", "tiny", seed=7)
    sd4 = m_x4.state_dict()
    sd5 = m_x5.state_dict()
    assert list(sd4.keys()) == list(sd5.keys())
    for k in sd4:
        assert torch.equal(sd4[k], sd5[k]), f"R-Ref weight mismatch on {k}"


def test_public_oracle_and_batched_rollout_serial_parity() -> None:
    kern = X5EnvironmentKernel()
    oracle = PublicOracleX5Decoder()
    worlds = build_x5_split(split="dev", per_family=1, rng_namespace="br")
    for w in worlds:
        traj = evaluate_x5_trajectory_case(oracle, w, kernel=kern)
        assert traj["supported_exact"], f"Oracle failed trajectory on {w['family']}: {traj}"
        assert traj["bellman_regret"] < 1e-8

    res = batched_rollout(oracle, kern, worlds[:6], batch_size=2, verify_serial_parity_n=2)
    assert all(r["correct"] for r in res)


def test_ledger_down_retention_and_learning_diagnostics() -> None:
    ledger = build_x5_campaign_ledger(source_commit="a" * 40, canary=False)
    assert ledger["b1_factorial_job_count"] == 12
    assert ledger["b1_total_job_count"] == 14  # 12 core + 2 seed-7 noise-quant dups
    stages_seen = {j["stage"] for j in ledger["jobs"]}
    for req in ("B1", "B1-MH", "B-TWINS", "B2", "B3", "C0", "C1", "C2", "D1", "D2"):
        assert req in stages_seen

    m = build_x5_model("C-MEM", "tiny", seed=7)
    tr_c = build_x5_split(split="train", per_family=1)
    dv_c = build_x5_split(split="dev", per_family=1)
    lprof = evaluate_x5_l0_l5_profile(m, train_sample_cases=tr_c, dev_cases=dv_c, batch_size=4)
    assert len(lprof) == 6
    modes = evaluate_x5_five_learning_modes(m)
    assert "mode2_state_adapt_acc" in modes
    recs = evaluate_rec_difficulty_crosswalk(m)
    assert set(recs) == {"REC03", "REC04", "REC08", "REC09", "REC10"}


def test_fault_injection_and_resume_custody(tmp_path: Path) -> None:
    rep = run_x5_resume_and_fault_suite(tmp_path)
    assert rep["all_passed"], f"Fault/resume suite failed: {rep}"


def test_end_to_end_stage_a_b1_canary_and_cli_roundtrip(tmp_path: Path) -> None:
    # 1. End-to-end Stage A + B1 canary through CampaignOrchestrator + rescore
    can = run_x5_end_to_end_canary(tmp_path / "e2e", source_commit="b" * 40)
    assert can["passed"], f"Canary campaign failed: {can}"

    # 2. Fresh-subprocess Palantiri CLI init -> validate -> run -> verify-bundle -> replay-bundle
    cli_dir = tmp_path / "cli"
    cli_dir.mkdir(parents=True, exist_ok=True)
    spec_p = cli_dir / "x5_spec.json"
    env = dict(os.environ)
    env["PLANTHIR_BACKEND_MODULES"] = "experiments.x5.module"
    for cmd in (
        [sys.executable, "-m", "anra_v5.palantiri", "init", "--backend", "elendril_x5", "--out", str(spec_p)],
        [sys.executable, "-m", "anra_v5.palantiri", "validate", "--spec", str(spec_p), "--canary"],
        [sys.executable, "-m", "anra_v5.palantiri", "run", "--spec", str(spec_p), "--work-root", str(cli_dir / "run"), "--canary", "--device", "cpu"],
        [sys.executable, "-m", "anra_v5.palantiri", "verify-bundle", "--bundle-dir", str(cli_dir / "run" / "result_bundle")],
        [sys.executable, "-m", "anra_v5.palantiri", "replay-bundle", "--bundle-dir", str(cli_dir / "run" / "result_bundle"), "--output", str(cli_dir / "REPLAY.json")],
    ):
        subprocess.run(cmd, env=env, check=True)
    replay_doc = json.loads((cli_dir / "REPLAY.json").read_text(encoding="utf-8"))
    assert replay_doc["status"] == "REPLAY_VERIFIED"
    assert replay_doc["verified"] is True


def test_semantic_edits_a_through_e_and_objectives() -> None:
    for fam in ("X01", "X04", "X05", "C06_OPEN_WORLD_DEDUCTION", "C10_LANGUAGE_MATH_TRANSFER"):
        for et in X5_SEMANTIC_EDIT_TYPES:
            ca, cb = build_semantic_group(fam, motif_id=0, instance_index=17, split="dev", edit_type=et)
            if et == "A":
                assert isinstance(cb["entity_map"]["forward"], dict)
                if ca["entity_map"]:
                    assert cb["prompt"] != ca["prompt"]
            elif et == "B":
                assert ca["private_gold"]["resolved_answer"] != cb["private_gold"]["resolved_answer"]
            elif et == "C":
                assert ca["private_gold"]["typed_target"] == cb["private_gold"]["typed_target"]
                assert ca["prompt"] != cb["prompt"]
    assert "B1-PureCE" in X5_OBJECTIVES
    assert len(X5_ARCHITECTURES) >= 12


def test_dual_gpu_full_dispatch_deferral_and_resume(tmp_path: Path) -> None:
    # Verify 2-GPU wave dispatch, full B1 12-fit parity, first-slice deferral & next-slice completion!
    from anra_v5.palantiri import CampaignOrchestrator, SessionJob, dump_json_safe

    ledger = build_x5_campaign_ledger(source_commit="d" * 40, canary=False)
    b1_core = [j for j in ledger["jobs"] if j["stage"] == "B1" and j["role"] == "factorial"]
    assert len(b1_core) == 12

    def _dispatch(run_root: Path, *, session_minutes: float, resume_input: Path | str | None = None) -> dict:
        sjobs = [
            SessionJob(
                job_id=str(j["job_id"]),
                architecture=str(j["architecture"]),
                init_seed=int(j["init_seed"]),
                order_seed=int(j["order_seed"]),
                updates=int(j["updates"]),
                device="cuda:0" if idx % 2 == 0 else "cuda:1",
                session=str(j["stage"]),
                extra=dict(j),
            )
            for idx, j in enumerate(b1_core)
        ]

        def _mock_runner(job: SessionJob, wroot: Path, dev: str) -> dict:
            jdir = run_root / "jobs" / job.job_id
            jdir.mkdir(parents=True, exist_ok=True)
            rec = {
                "job_id": job.job_id,
                "source_commit": "d" * 40,
                "spec_sha256": str(job.extra["spec_sha256"]),
                "completed_updates": int(job.updates),
                "eval_rows": 16,
                "device": dev,
                "status": "COMPLETE",
            }
            (jdir / "JOB_RECEIPT.json").write_text(dump_json_safe(rec) + "\n", encoding="utf-8")
            return rec

        orch = CampaignOrchestrator(
            campaign_id="X5-MOCK-DUAL-GPU",
            source_commit="d" * 40,
            work_dir=run_root,
            max_minutes=float(session_minutes),
            reserve_minutes=5.0,
        )
        return orch.run_registered_plan(
            sjobs,
            job_runner=_mock_runner,
            devices=("cuda:0", "cuda:1"),
            resume_input=resume_input,
            measured_seconds_per_update=0.25,
            per_job_disk_bytes=1024,
            export_dir=run_root / "exports",
            write_full_zip=False,
        )

    rep = verify_full_mode_dispatch(
        _dispatch,
        expected_job_ids=[str(j["job_id"]) for j in b1_core],
        expected_seeds=(7, 19, 41),
        required_devices=("cuda:0", "cuda:1"),
        tight_session_minutes=20.0,
        full_session_minutes=300.0,
        work_root=tmp_path / "dispatch",
        require_multi_session_resume=True,
    )
    assert rep["passed"], f"Full-mode dual-GPU dispatch failed: {rep}"


def test_notebook_builder_roundtrip_and_check(tmp_path: Path) -> None:
    nb_p = tmp_path / "x5.ipynb"
    sha = "c" * 40
    subprocess.run([sys.executable, "tools/build_elendril_x5_notebook.py", "--source-commit", sha, "--out", str(nb_p)], check=True)
    subprocess.run([sys.executable, "tools/build_elendril_x5_notebook.py", "--source-commit", sha, "--out", str(nb_p), "--check"], check=True)
