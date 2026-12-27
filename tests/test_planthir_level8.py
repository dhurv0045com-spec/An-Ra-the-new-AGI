"""Level-8 scientific research platform qualification & GAUNTLET integration suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import pytest
import torch
import torch.nn as nn

import anra_v5.palantiri as pal
import anra_v5.planter as plt_pkg
import anra_v5.planthir as pla
from anra_v5.elendril.foundation_training import TokenSample
from anra_v5.elendril.representation import UTF8
from anra_v5.planthir import (
    CHECKPOINT_TYPES,
    PLANTHIR_LEVEL,
    PLANTHIR_LEVEL_NAME,
    CampaignOrchestrator,
    CampaignTimingLedger,
    CheckpointCatalog,
    ConfirmLock,
    DynamicLaneScheduler,
    EvaluationCache,
    GauntletBridge,
    GenericExperimentTrainer,
    GenericModelSpec,
    GenericTrainRecipe,
    ObligationKind,
    ObligationStatus,
    Palantiri,
    PreregisteredCorrectiveRule,
    ScientificObligation,
    ScientificObligationLedger,
    SessionJob,
    ShardedEvaluationRunner,
    StaticPromptKernel,
    WorkerJobSpec,
    assert_exact_resume_capable,
    audit_matched_exposure,
    batched_candidate_score,
    batched_greedy_generate,
    batched_rollout,
    build_pinned_kaggle_notebook,
    build_runtime_optimizer_receipt,
    inspect_checkpoint_type,
    level_info,
    plan_notebook_sessions,
    planthir_doctor,
    prune_completed_job_artifacts,
    run_level8_scientific_shield_suite,
    verify_pinned_notebook_bytes,
    write_typed_checkpoint_manifest,
)
from v5_contracts.model_spec import ModelSpec
from v5_training.checkpoint import CheckpointStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(args: list[str], *, expect_rc: int = 0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expect_rc, (
        f"CLI failed args={args}\nrc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    return proc


def test_level8_facade_doctor_cli_and_scientific_shield(tmp_path: Path) -> None:
    assert PLANTHIR_LEVEL == 10
    assert Palantiri.level == 10
    assert "Level 10" in PLANTHIR_LEVEL_NAME
    assert list(pal.__all__) == list(pla.__all__) == list(plt_pkg.__all__)

    info = level_info()
    assert info["schema"] == "anra-planthir-level10-v1"
    assert info["level"] == 10
    assert {"gauntlet_bridge", "obligations"}.issubset(set(info["subsystems"]))
    assert {
        "native_gauntlet_bridge",
        "scientific_obligation_ledger",
        "dynamic_first_completed_gpu_scheduling",
        "six_phase_timing_and_notebook_planner",
        "batched_generation_and_sharded_eval",
        "honest_runtime_optimizer_receipt",
        "typed_checkpoints_and_exact_resume_guard",
        "matched_exposure_s20_s50_audit",
        "execution_bound_independent_confirmation",
        "level8_scientific_shield_suite",
        "gauntlet_v2_rating_profiles_and_cohorts",
        "dynamic_optimizer_migration_and_partial_freeze",
    }.issubset(set(info["capabilities"]))

    sh8 = run_level8_scientific_shield_suite()
    assert sh8["passed"] is True and sh8["status"] == "LEVEL8_SHIELD_PASS"
    assert sh8["total_shields"] == sh8["passed_shields"] == 10
    assert Palantiri.scientific_shield()["passed_shields"] == 10

    doc = planthir_doctor()
    assert doc["platform_level"] == 10 and doc["green_signal"] is True
    assert doc["checks"]["level7_runtime_shield"]["passed_shields"] == 5
    assert doc["checks"]["level8_scientific_shield"]["passed_shields"] == 10
    assert doc["checks"]["gauntlet_integration"]["passed"] is True
    assert doc["checks"]["gauntlet_integration"]["registered_testers"] >= 61
    assert doc["checks"]["gauntlet_integration"]["gauntlet_version"] == "2.0.0"

    lvl = json.loads(_run_cli(["level"]).stdout)
    assert lvl["level"] == 10 and lvl["schema"] == "anra-planthir-level10-v1"
    sc8_cli = json.loads(_run_cli(["scientific-shield"]).stdout)
    assert sc8_cli["status"] == "LEVEL8_SHIELD_PASS" and sc8_cli["passed_shields"] == 10
    sh_flag = json.loads(_run_cli(["shield", "--level", "8"]).stdout)
    assert sh_flag["status"] == "LEVEL8_SHIELD_PASS"
    gd = json.loads(_run_cli(["gauntlet-discover", "--category", "architecture"]).stdout)
    assert gd["matched_count"] >= 10
    pn = json.loads(_run_cli(["plan-notebooks", "--num-jobs", "20", "--updates", "1024", "--seconds-per-update", "2.0", "--session-minutes", "300"]).stdout)
    assert pn["recommended_notebooks"] >= 2 and pn["single_notebook_feasible"] is False

    scaf = json.loads(
        _run_cli(["scaffold", "--name", "demo_l8_mod", "--out-dir", str(tmp_path / "scaf"), "--include-verify-module"]).stdout
    )
    assert len(scaf["created_files"]) == 4


def test_level8_gauntlet_bridge_qualify_evaluate_compare_diagnose_and_planted_defects(tmp_path: Path) -> None:
    from gauntlet.adapters.models import X7ModelAdapter
    from gauntlet.adapters.reference_model import build_gauntlet_model
    from gauntlet.fixtures.defects import build_disconnected_mechanism_adapter, build_fp16_overflow_adapter

    disc = GauntletBridge.discover_testers(tier="T1", subject_kind="architecture")
    assert disc["matched_count"] >= 2

    # Planted defects MUST fail pre-training qualification
    bad_mech = build_disconnected_mechanism_adapter()
    v_mech = GauntletBridge.qualify_before_training(
        bad_mech,
        out_dir=tmp_path / "qual_bad_mech",
        profile="quick",
        max_tier="T2",
        requested_tests=("I01", "A01", "A03"),
    )
    assert v_mech.verdict == "REJECTED"
    assert any("A03" in f for f in v_mech.blocking_failures)

    bad_fp16 = build_fp16_overflow_adapter()
    v_fp16 = GauntletBridge.qualify_before_training(
        bad_fp16,
        out_dir=tmp_path / "qual_bad_fp16",
        profile="quick",
        max_tier="T1",
        requested_tests=("I01", "A12"),
    )
    assert v_fp16.verdict == "REJECTED"
    assert any("A12" in f for f in v_fp16.blocking_failures)

    # Healthy tiny model passes pre-training qualification and preserves training mode during intermediate checkpoint eval
    m_a = build_gauntlet_model("Base", scale="tiny", seed=7)
    ad_a = X7ModelAdapter(m_a, subject_id="base_s7", is_fixture=True, training_exposure={"verified": True, "updates": 16})
    m_a.train()  # note: X7ModelAdapter.__init__ calls model.eval(); set train() before bridge call
    v_ok = GauntletBridge.qualify_before_training(
        ad_a,
        out_dir=tmp_path / "qual_ok",
        profile="quick",
        max_tier="T1",
        requested_tests=("I01", "A01", "A12"),
    )
    assert v_ok.verdict == "QUALIFIED"
    assert v_ok.gauntlet_version == "2.0.0"
    assert len(v_ok.rating_profiles) == 9
    assert not (tmp_path / "qual_ok" / "VERIFICATION_RECEIPT.json").is_file()
    assert m_a.training is True

    ev_a = GauntletBridge.evaluate_checkpoint(
        ad_a,
        out_dir=tmp_path / "eval_a",
        stage="intermediate",
        profile="standard",
        max_tier="T2",
        requested_tests=("I01", "C01", "C09"),
    )
    assert ev_a["passed"] is True and ev_a["weights_mutated"] is False
    assert ev_a["gauntlet_version"] == "2.0.0" and len(ev_a["rating_profiles"]) == 9
    assert ev_a["verdict"]["verdict"] == "QUALIFIED"
    assert not (tmp_path / "eval_a" / "VERIFICATION_RECEIPT.json").is_file()
    assert m_a.training is True  # Restored automatically for intermediate training hooks

    m_b = build_gauntlet_model("P-Ref+", scale="tiny", seed=19)
    ad_b = X7ModelAdapter(m_b, subject_id="pref_s19", is_fixture=True, training_exposure={"verified": True, "updates": 16})
    ev_b = GauntletBridge.evaluate_checkpoint(
        ad_b,
        out_dir=tmp_path / "eval_b",
        stage="final",
        profile="standard",
        max_tier="T2",
        requested_tests=("I01", "C01", "C09"),
    )
    assert ev_b["passed"] is True

    # Matched exposure passes comparison; unequal exposure fails closed
    cmp_ok = GauntletBridge.compare_subjects(
        [tmp_path / "eval_a", tmp_path / "eval_b"],
        out_dir=tmp_path / "cmp_ok",
        require_compatible=True,
        exposure_by_run={
            "base_s7": {"attempted_updates": 16, "successful_updates": 16, "effective_batch_size": 8},
            "pref_s19": {"attempted_updates": 16, "successful_updates": 16, "effective_batch_size": 8},
        },
        csv_path=tmp_path / "cmp_ok" / "cmp.csv",
    )
    assert cmp_ok["compatible"] is True and (tmp_path / "cmp_ok" / "cmp.csv").is_file()

    with pytest.raises(ValueError, match="MATCHED_EXPOSURE_VIOLATION"):
        GauntletBridge.compare_subjects(
            [tmp_path / "eval_a", tmp_path / "eval_b"],
            require_compatible=True,
            exposure_by_run={
                "base_s7": {"attempted_updates": 2048, "successful_updates": 2048, "effective_batch_size": 16},
                "pref_s19": {"attempted_updates": 2048, "successful_updates": 1500, "effective_batch_size": 16},
            },
        )

    # Cohort comparison (GAUNTLET v2.0.0 compare_cohorts + matched exposure)
    cohort_cmp = Palantiri.gauntlet_compare_cohorts(
        [tmp_path / "eval_a"],
        [tmp_path / "eval_b"],
        out_dir=tmp_path / "cohort_cmp",
        require_compatible=True,
        exposure_by_run={
            "base_s7": {"attempted_updates": 16, "successful_updates": 16, "effective_batch_size": 8},
            "pref_s19": {"attempted_updates": 16, "successful_updates": 16, "effective_batch_size": 8},
        },
    )
    assert cohort_cmp["compatible"] is True
    assert (tmp_path / "cohort_cmp" / "GAUNTLET_COHORT_COMPARISON.json").is_file()

    # Diagnostic routing preserves OBSERVED_LIMITATION_CAUSE_UNKNOWN and routes preregistered v1 + v2 rules
    diag_payload = {
        "findings": [
            {
                "finding_id": "DIAG-001",
                "epistemic_status": "OBSERVED_LIMITATION_CAUSE_UNKNOWN",
                "symptom": "Low accuracy without lesion trace",
                "evidence_ids": ["C01"],
                "target_layer": "unknown",
                "blocking": False,
                "action_code": "INVESTIGATE",
            },
            {
                "finding_id": "DIAG-002",
                "epistemic_status": "CONFIRMED_DEFECT",
                "symptom": "Attention projection drift",
                "evidence_ids": ["A03"],
                "target_layer": "architecture",
                "blocking": True,
                "action_code": "FIX_MECHANISM_WIRING",
            },
        ]
    }
    rules = [
        PreregisteredCorrectiveRule(
            rule_id="RULE_FIX_WIRING",
            action_id="ENABLE_ORTHO_PROJ",
            trigger_test_ids=("A03",),
            trigger_epistemic_statuses=("CONFIRMED_DEFECT",),
            trigger_action_codes=("FIX_MECHANISM_WIRING",),
            trigger_target_layers=("architecture",),
            require_blocking=True,
            job_patch={"architecture": "ORTHO_TRT", "updates": 4, "extra": {"objective": "ortho_ce"}},
            rationale="Switch to orthogonalized wiring on A03 failure",
        )
    ]
    routed = GauntletBridge.route_corrective_action(diag_payload, rules=rules)
    assert routed["matched_count"] == 1
    assert routed["matched_actions"][0]["action_id"] == "ENABLE_ORTHO_PROJ"
    assert len(routed["unknown_cause_findings"]) == 1


def test_level8_obligation_ledger_cross_version_and_69_job_trap(tmp_path: Path) -> None:
    # 1. X7 ledger with 2 obligations -> 1 completed, 1 unresolved
    x7_path = tmp_path / "x7_obligations.json"
    x7 = ScientificObligationLedger(x7_path, program="X7", source_commit="a" * 40)
    x7.register_many(
        [
            ScientificObligation(
                obligation_id="OB-S2-GRAMMAR",
                program="X7",
                title="Grammar CE baseline vs P-Ref+",
                kind=ObligationKind.PRIMARY_HYPOTHESIS.value,
                status=ObligationStatus.COMPLETED.value,
                required_job_ids=("j_done",),
                resolution_note="Completed in X7 wave 0",
            ),
            ScientificObligation(
                obligation_id="OB-S2-BELIEF-CE",
                program="X7",
                title="Unreached belief-ce matched control",
                kind=ObligationKind.CONTROL_ARM.value,
                status=ObligationStatus.PENDING.value,
                required_job_ids=("j_belief",),
            ),
            ScientificObligation(
                obligation_id="OB-S5-CONFIRM",
                program="X7",
                title="Held-out sealed confirmation",
                kind=ObligationKind.CONFIRMATION_EVALUATION.value,
                status=ObligationStatus.PENDING.value,
                required_job_ids=("j_done", "j_belief"),
            ),
        ]
    )

    # 2. Carrying forward into X8 with an incomplete crosswalk must fail closed
    x8_bad = ScientificObligationLedger(tmp_path / "x8_bad.json", program="X8")
    with pytest.raises(ValueError, match="UNMAPPED_PRIOR_OBLIGATIONS"):
        x8_bad.carry_forward_from(
            x7_path,
            new_program="X8",
            crosswalk={"OB-S2-BELIEF-CE": {"status": "PENDING"}},
            fail_on_unmapped=True,
        )

    # 3. REPLACED without justification must fail
    with pytest.raises(ValueError, match="replacement_justification"):
        ScientificObligation(
            obligation_id="BAD-REP",
            program="X8",
            title="Invalid replacement",
            status=ObligationStatus.REPLACED.value,
            replacement_obligation_id="OB-NEW",
            replacement_justification="",
        )

    # 4. Valid carry-forward into X8, then verify 69 completed jobs != scientifically complete if 1 obligation remains open
    x8_path = tmp_path / "x8_obligations.json"
    x8 = ScientificObligationLedger(x8_path, program="X8", source_commit="b" * 40)
    cw_res = x8.carry_forward_from(x7_path, new_program="X8")
    assert set(cw_res["carried_ids"]) == {"OB-S2-BELIEF-CE", "OB-S5-CONFIRM"}
    jobs_69 = [f"job_{i:02d}" for i in range(67)] + ["j_done", "j_belief"]
    x8.transition("OB-S2-BELIEF-CE", ObligationStatus.COMPLETED, note="Matched belief-ce executed in X8")

    rep_69 = x8.evaluate_completion(
        completed_job_ids=jobs_69,
        total_registered_jobs=69,
        confirmed_job_ids=(),
        confirmation_executed=False,
    )
    assert rep_69["training_complete"] is True
    assert rep_69["scientifically_complete"] is False
    assert rep_69["unresolved_obligation_ids"] == ["OB-S5-CONFIRM"]

    # CLI reflects incomplete science with exit code 1
    _run_cli(
        ["obligations", "--ledger", str(x8_path), "--total-jobs", "69", *[a for j in jobs_69 for a in ("--completed-job", j)]],
        expect_rc=1,
    )

    # Resolve confirmation obligation and re-check with confirmation_executed=True
    x8.transition(
        "OB-S5-CONFIRM",
        ObligationStatus.COMPLETED,
        evidence_sha256="e" * 64,
        note="Cold-rescored sealed confirmation",
    )
    rep_ok = x8.evaluate_completion(
        completed_job_ids=jobs_69,
        total_registered_jobs=69,
        confirmed_job_ids=("j_done", "j_belief"),
        confirmation_executed=True,
    )
    assert rep_ok["training_complete"] is True and rep_ok["scientifically_complete"] is True
    cli_ok = json.loads(
        _run_cli(
            [
                "obligations",
                "--ledger",
                str(x8_path),
                "--total-jobs",
                "69",
                "--confirmation-executed",
                *[a for j in jobs_69 for a in ("--completed-job", j)],
            ]
        ).stdout
    )
    assert cli_ok["scientifically_complete"] is True


def test_level8_actual_confirmation_execution_cold_rescore_and_tamper_detection(tmp_path: Path) -> None:
    from gauntlet.adapters.models import X7ModelAdapter
    from gauntlet.adapters.reference_model import build_gauntlet_model

    custody_dir = tmp_path / "confirm_custody"
    lock = ConfirmLock(custody_dir / "CONFIRM_LOCK.json")
    lock.seal(["ctrl_s7", "trt_s7"], source_commit="c" * 40)

    # Unlocking without confirmation evidence when require_confirmation_evidence=True must fail closed
    refused = lock.unlock_if_ready(["ctrl_s7", "trt_s7"], require_confirmation_evidence=True)
    assert refused["unlocked"] is False and "CONFIRMATION_EVIDENCE_REQUIRED" in refused["defects"]

    # Legacy unlock_if_ready without evidence still works for backwards compat, but honestly reports confirmation_executed=False
    legacy_lock = ConfirmLock(tmp_path / "legacy_confirm" / "CONFIRM_LOCK.json")
    legacy_lock.seal(["ctrl_s7"])
    leg_rep = legacy_lock.unlock_if_ready(["ctrl_s7"])
    assert leg_rep["unlocked"] is True and leg_rep["confirmation_executed"] is False

    # Prepare two frozen checkpoints on disk
    ckpt_paths: dict[str, Path] = {}
    for jid, arch, seed in (("ctrl_s7", "Base", 7), ("trt_s7", "P-Ref+", 7)):
        p = tmp_path / "ckpts" / f"{jid}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        m = build_gauntlet_model(arch, scale="tiny", seed=seed)
        torch.save({"architecture": arch, "model_state_dict": m.state_dict(), "global_update": 8}, p)
        ckpt_paths[jid] = p

    def _loader(jid: str, p: Path) -> X7ModelAdapter:
        raw = torch.load(p, map_location="cpu", weights_only=False)
        m = build_gauntlet_model(str(raw["architecture"]), scale="tiny", seed=7)
        m.load_state_dict(raw["model_state_dict"])
        return X7ModelAdapter(m, subject_id=jid, is_fixture=True)

    receipt = GauntletBridge.execute_independent_confirmation(
        campaign_id="X8-CONF",
        cohort_id="cohort_v1",
        custody_dir=custody_dir,
        required_job_ids=["ctrl_s7", "trt_s7"],
        checkpoint_paths=ckpt_paths,
        checkpoint_loader=_loader,
        completed_job_ids=["ctrl_s7", "trt_s7"],
        panel_id="sealed_confirm_v1",
        parents_per_family=1,
        families=("X01", "C01_NOVEL_OP_INDUCTION"),
        control_arm="Base",
        treatment_arm="P-Ref+",
        job_arms={"ctrl_s7": "Base", "trt_s7": "P-Ref+"},
        job_seeds={"ctrl_s7": (7, 7), "trt_s7": (7, 7)},
        source_commit="c" * 40,
        out_dir=tmp_path / "confirm_out",
    )
    assert receipt.status == "CONFIRMED"
    assert receipt.cold_rescore_verified is True
    assert receipt.weights_mutated is False
    assert receipt.evidence_path is not None and Path(receipt.evidence_path).is_file()
    assert (tmp_path / "confirm_out" / "CONFIRMATION_REPORT.md").is_file()
    assert "mcnemar_by_seed" in receipt.paired_statistics
    assert lock.inspect(["ctrl_s7", "trt_s7"])["confirmation_executed"] is True
    assert lock.inspect(["ctrl_s7", "trt_s7"])["access_count"] == 1

    # Second unpermitted access to sealed panel is blocked as SEALED_REPEATED_ACCESS
    rep2 = GauntletBridge.execute_independent_confirmation(
        campaign_id="X8-CONF",
        cohort_id="cohort_v1",
        custody_dir=custody_dir,
        required_job_ids=["ctrl_s7", "trt_s7"],
        checkpoint_paths=ckpt_paths,
        checkpoint_loader=_loader,
        completed_job_ids=["ctrl_s7", "trt_s7"],
        panel_id="sealed_confirm_v1",
        parents_per_family=1,
        families=("X01",),
        out_dir=tmp_path / "confirm_out_2",
    )
    assert rep2.status == "SEALED_REPEATED_ACCESS"

    # Mutating weights during evaluation triggers DEFECTS_DETECTED
    def _mutating_eval(jid: str, subj: X7ModelAdapter, cases: Sequence[Any]) -> list[str]:
        with torch.no_grad():
            for param in subj.model.parameters():
                param.add_(1.0)
                break
        return [subj.generate_batch([cases[0].public_prompt])[0].raw_text for _ in cases]

    bad_mut = GauntletBridge.execute_independent_confirmation(
        campaign_id="X8-CONF-MUT",
        cohort_id="cohort_mut",
        custody_dir=tmp_path / "mut_custody",
        required_job_ids=["ctrl_s7"],
        checkpoint_paths={"ctrl_s7": ckpt_paths["ctrl_s7"]},
        checkpoint_loader=_loader,
        completed_job_ids=["ctrl_s7"],
        panel_id="sealed_confirm_v1",
        parents_per_family=1,
        families=("X01",),
        evaluator_fn=_mutating_eval,
        source_commit="c" * 40,
        out_dir=tmp_path / "confirm_mut_out",
    )
    assert bad_mut.status == "DEFECTS_DETECTED" and bad_mut.weights_mutated is True
    assert ConfirmLock(tmp_path / "mut_custody" / "CONFIRM_LOCK.json").inspect(["ctrl_s7"])["confirmation_executed"] is False


def test_level8_trainer_honest_optimizer_exposure_exact_resume_and_migration(tmp_path: Path) -> None:
    class _ToyModel(nn.Module):
        def __init__(self, width: int = 4) -> None:
            super().__init__()
            torch.manual_seed(7)
            self.fc = nn.Linear(width, 2, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    def _loss(m: nn.Module, chunk: Sequence[Mapping[str, Any]], _r: Any) -> torch.Tensor:
        w = next(m.parameters()).shape[1]
        x = torch.stack([torch.as_tensor(it["x"], dtype=torch.float32)[:w] for it in chunk], dim=0)
        return m(x).pow(2).mean()

    items = [{"x": [float(i + 1), -0.5, 0.25, 0.1], "target_tokens": 5 + (i % 3)} for i in range(8)]
    spec = GenericModelSpec("TOY", {"w": 4}, 8, "l8_test")

    # 1. Explicit SGD with weight_decay must NEVER be mislabeled as AdamW
    rec_sgd = GenericTrainRecipe(
        seed=7,
        total_updates=4,
        batch_size=4,
        micro_batch_size=2,
        lr=0.05,
        optimizer_name="sgd",
        optimizer_kwargs={"momentum": 0.9, "weight_decay": 0.01},
        matched_effective_batch_size=4,
    )
    m_sgd = _ToyModel(4)
    tr_sgd = GenericExperimentTrainer(
        backend_id="l8_test",
        model=m_sgd,
        model_spec=spec,
        recipe=rec_sgd,
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "toy"},
        order_seed=11,
        source_commit="d" * 40,
        root=tmp_path / "sgd_store",
        lineage="m",
        device="cpu",
        cpu_canary=True,
    )
    tr_sgd.train_loop(total_updates=4, save_final=True)
    rt = tr_sgd.actual_runtime_receipt()
    assert rt["optimizer"]["optimizer_class"] == "SGD"
    assert rt["optimizer"]["declared_name"] == "sgd"
    assert rt["optimizer"]["groups"][0]["hyperparameters"]["weight_decay"] == 0.01
    assert rt["attempted_updates"] == 4 and rt["successful_updates"] == 4
    assert rt["grad_accum_steps"] == 2 and rt["effective_batch_size"] == 4
    assert rt["cumulative_target_tokens"] > 0

    # Custom optimizer_factory WITH weight_decay also gets true optimizer receipt
    opt_rec_custom = build_runtime_optimizer_receipt(m_sgd, torch.optim.RMSprop(m_sgd.parameters(), lr=0.01, weight_decay=0.02))
    assert opt_rec_custom["optimizer_class"] == "RMSprop"

    # Mismatched effective batch fails closed
    with pytest.raises(ValueError, match="MATCHED_EFFECTIVE_BATCH_MISMATCH"):
        GenericTrainRecipe(batch_size=4, micro_batch_size=2, matched_effective_batch_size=8).validate()

    # 2. Exact resume parity vs uninterrupted (including mechanism_state_fn + full RNG + cursor)
    rec_res = GenericTrainRecipe(seed=7, total_updates=4, batch_size=2, micro_batch_size=2, lr=0.05)
    mech_full = {"gate_counter": 0}

    def _step_mech(tr: GenericExperimentTrainer, meta: Mapping[str, Any]) -> None:
        mech_full["gate_counter"] += int(meta["update"])

    m_full = _ToyModel(4)
    tr_full = GenericExperimentTrainer(
        backend_id="l8_test",
        model=m_full,
        model_spec=spec,
        recipe=rec_res,
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "toy"},
        order_seed=11,
        source_commit="d" * 40,
        root=tmp_path / "full_store",
        lineage="m",
        device="cpu",
        cpu_canary=True,
        post_step_hook=_step_mech,
    )
    tr_full.train_loop(total_updates=4, save_final=True)

    mech_split = {"gate_counter": 0}
    m_s1 = _ToyModel(4)
    tr_s1 = GenericExperimentTrainer(
        backend_id="l8_test",
        model=m_s1,
        model_spec=spec,
        recipe=rec_res,
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "toy"},
        order_seed=11,
        source_commit="d" * 40,
        root=tmp_path / "split_store",
        lineage="m",
        device="cpu",
        cpu_canary=True,
        capture_full_rng_state=True,
        sampler_cursor_fn=lambda tr: {"upd": tr.state.global_update},
        mechanism_state_fn=lambda _tr: dict(mech_split),
        post_step_hook=lambda tr, meta: mech_split.__setitem__("gate_counter", mech_split["gate_counter"] + int(meta["update"])),
    )
    tr_s1.train_loop(total_updates=2, save_final=True)
    # Inspect exact_resume type manifest created on save()
    tinfo = inspect_checkpoint_type(tmp_path / "split_store" / "m")
    assert tinfo["checkpoint_type"] == "exact_resume" and tinfo["exact_resume_capable"] is True

    m_s2 = _ToyModel(4)
    tr_s2 = GenericExperimentTrainer(
        backend_id="l8_test",
        model=m_s2,
        model_spec=spec,
        recipe=rec_res,
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "toy"},
        order_seed=11,
        source_commit="d" * 40,
        root=tmp_path / "split_store",
        lineage="m",
        device="cpu",
        cpu_canary=True,
        resume=True,
        capture_full_rng_state=True,
        sampler_cursor_fn=lambda tr: {"upd": tr.state.global_update},
        mechanism_state_fn=lambda _tr: dict(mech_split),
        restore_mechanism_state_fn=lambda _tr, st: mech_split.update(st),
        post_step_hook=lambda tr, meta: mech_split.__setitem__("gate_counter", mech_split["gate_counter"] + int(meta["update"])),
    )
    tr_s2.train_loop(total_updates=4, save_final=True)
    assert torch.allclose(m_s2.fc.weight, m_full.fc.weight, atol=1e-6)
    assert mech_split["gate_counter"] == mech_full["gate_counter"]

    # 3. Inference-only / compacted checkpoint CANNOT be used for exact training continuation
    assert set(CHECKPOINT_TYPES) == {
        "inference_only",
        "exact_resume",
        "parent_init",
        "adaptation",
        "architecture_migration",
    }
    ms_dir = tr_s2.save_inference_milestone_weights(tmp_path / "milestones", update=4)
    assert inspect_checkpoint_type(ms_dir)["checkpoint_type"] == "inference_only"
    with pytest.raises(ValueError, match="WEIGHTS_ONLY_CANNOT_EXACT_RESUME"):
        assert_exact_resume_capable(ms_dir)

    prune_completed_job_artifacts(
        tmp_path / "split_store",
        strip_final_optimizer=True,
        preserve_final_optimizer=False,
    )
    assert inspect_checkpoint_type(tmp_path / "split_store" / "m")["checkpoint_type"] == "inference_only"
    with pytest.raises(ValueError, match="WEIGHTS_ONLY_CANNOT_EXACT_RESUME"):
        GenericExperimentTrainer(
            backend_id="l8_test",
            model=_ToyModel(4),
            model_spec=spec,
            recipe=rec_res,
            loss_fn=_loss,
            items=items,
            data_provenance={"dataset_name": "toy"},
            order_seed=11,
            source_commit="d" * 40,
            root=tmp_path / "split_store",
            lineage="m",
            device="cpu",
            cpu_canary=True,
            resume=True,
        )

    # 4. Standalone .pt inspection & architecture_migration initialization
    pt_inf = tmp_path / "parent_inf.pt"
    torch.save({"architecture": "TOY", "model_state_dict": m_full.state_dict(), "global_update": 4}, pt_inf)
    pt_meta = CheckpointCatalog.inspect_pt_file(pt_inf)
    assert pt_meta["checkpoint_type"] == "inference_only" and pt_meta["exact_resume_capable"] is False

    m_wide = _ToyModel(6)
    spec_wide = GenericModelSpec("TOY_WIDE", {"w": 6}, 12, "l8_test")
    tr_mig = GenericExperimentTrainer(
        backend_id="l8_test",
        model=m_wide,
        model_spec=spec_wide,
        recipe=rec_res,
        loss_fn=_loss,
        items=[{"x": [1.0, 2.0, 3.0, 4.0, 0.0, 0.0]} for _ in range(4)],
        data_provenance={"dataset_name": "toy_wide"},
        order_seed=11,
        source_commit="d" * 40,
        root=tmp_path / "mig_store",
        lineage="m",
        device="cpu",
        cpu_canary=True,
    )

    def _expand_fn(_mod: nn.Module, sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        old_w = sd["fc.weight"]
        new_w = torch.zeros((old_w.shape[0], 6), dtype=old_w.dtype)
        new_w[:, :4] = old_w
        return {"fc.weight": new_w}

    prov = tr_mig.initialize_from_checkpoint(pt_inf, mode="architecture_migration", migration_fn=_expand_fn)
    assert prov["mode"] == "architecture_migration"
    assert torch.allclose(m_wide.fc.weight[:, :4], m_full.fc.weight)

    # 5. Partial freeze (allow_frozen=True) & dynamic capacity migration (migrate_optimizer_state)
    class _ExpandableToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(7)
            self.base = nn.Linear(4, 2, bias=False)
            self.frozen_head = nn.Linear(2, 2, bias=False)
            self.frozen_head.weight.requires_grad_(False)
            self.adapter = nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.adapter.weight.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.frozen_head(self.base(x)) + self.adapter(x)

    m_exp = _ExpandableToy()
    m_exp.adapter.weight.requires_grad_(False)
    spec_exp = GenericModelSpec("EXP_TOY", {"w": 4}, sum(p.numel() for p in m_exp.parameters()), "l8_test")
    tr_exp = GenericExperimentTrainer(
        backend_id="l8_test",
        model=m_exp,
        model_spec=spec_exp,
        recipe=GenericTrainRecipe(seed=7, total_updates=4, batch_size=2, micro_batch_size=2, lr=0.05),
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "toy_exp"},
        order_seed=11,
        source_commit="d" * 40,
        root=tmp_path / "exp_store",
        lineage="m",
        device="cpu",
        cpu_canary=True,
        allow_frozen=True,
    )
    assert tr_exp.actual_runtime_receipt()["optimizer"].get("allow_frozen") is True
    tr_exp.step()
    base_state_before = dict(tr_exp.optimizer.state[m_exp.base.weight])
    assert len(base_state_before) > 0

    mig_rep = Palantiri.migrate_optimizer_state(
        tr_exp.optimizer,
        m_exp,
        added_param_names=("adapter.weight",),
        frozen_param_names=(),
    )
    assert mig_rep["added_param_names"] == ["adapter.weight"]
    assert mig_rep["preserved_state_param_count"] == 1
    assert tr_exp.optimizer.state[m_exp.base.weight]["step"] == base_state_before["step"]
    tr_exp.step()


def test_level8_batched_generation_candidate_batching_sharded_eval_and_singleton_guard(tmp_path: Path) -> None:
    eos_id = UTF8.eos_id
    pad_id = UTF8.pad_id
    a_tok = int(UTF8.encode("A")[0])

    # Length-aware batched generation vs serial parity check
    def _step_logits(tok_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, tlen = tok_ids.shape
        out = torch.full((bsz, tlen, UTF8.vocabulary_size), -20.0)
        for b in range(bsz):
            cur_len = int(attn_mask[b].sum().item())
            if tok_ids[b, cur_len - 1].item() == a_tok:
                out[b, cur_len - 1, eos_id] = 10.0
            else:
                out[b, cur_len - 1, a_tok] = 10.0
        return out

    prompts = [
        [UTF8.bos_id, a_tok],
        [UTF8.bos_id, a_tok + 1, a_tok + 2, a_tok + 3],
        [UTF8.bos_id, a_tok + 4, a_tok + 5],
    ]
    gen = batched_greedy_generate(
        _step_logits,
        prompts,
        max_new_tokens=4,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        batch_size=2,
        length_aware=True,
        verify_parity_n=3,
        parity_atol=1e-4,
    )
    assert gen["num_batches"] == 2
    assert gen["parity_report"]["passed"] is True
    assert gen["decoded_texts"] == ["", "A", "A"]

    # Batched candidate scoring
    c_res = batched_candidate_score(
        lambda pairs: [float(len(c)) if c.startswith("OK") else -10.0 for _p, c in pairs],
        prompts=["p0", "p1"],
        candidates_per_prompt=[["NO", "OK:12"], ["OK:999", "NO", "OK:1"]],
        batch_size=3,
        length_aware=True,
    )
    assert c_res["best_candidates"] == ["OK:12", "OK:999"]

    # Resumable ShardedEvaluationRunner + EvaluationCache + singleton guard
    calls: list[int] = []

    def _eval_batch(batch_items: Sequence[int]) -> list[int]:
        calls.append(len(batch_items))
        return [x * x for x in batch_items]

    cache = EvaluationCache(tmp_path / "eval_cache")
    items = list(range(10))
    part = ShardedEvaluationRunner.run(
        items,
        evaluate_batch_fn=_eval_batch,
        out_dir=tmp_path / "shards_run",
        subject_digest="subj_a",
        panel_digest="panel_a",
        shard_size=4,
        batch_size=4,
        max_shards=1,
        cache=cache,
    )
    assert part["complete"] is False and part["completed_shards"] == 1 and part["total_shards"] == 3
    calls_after_1 = len(calls)

    resumed = ShardedEvaluationRunner.run(
        items,
        evaluate_batch_fn=_eval_batch,
        out_dir=tmp_path / "shards_run",
        subject_digest="subj_a",
        panel_digest="panel_a",
        shard_size=4,
        batch_size=4,
        resume=True,
        cache=cache,
    )
    assert resumed["complete"] is True and resumed["completed_shards"] == 3
    assert resumed["results"] == [x * x for x in items]
    assert resumed["cache_hits"] == 1 and len(calls) > calls_after_1

    # Fresh output dir hits disk EvaluationCache cleanly with zero new batch calls
    calls_before_cached = len(calls)
    cached_run = ShardedEvaluationRunner.run(
        items,
        evaluate_batch_fn=_eval_batch,
        out_dir=tmp_path / "shards_run_cached",
        subject_digest="subj_a",
        panel_digest="panel_a",
        shard_size=4,
        batch_size=4,
        resume=False,
        cache=cache,
    )
    assert cached_run["cache_hits"] == 3 and len(calls) == calls_before_cached

    # Singleton fallback rejected when forbid_singleton_fallback=True
    with pytest.raises(ValueError, match="SINGLETON_FALLBACK_FORBIDDEN"):
        ShardedEvaluationRunner.run(
            items,
            evaluate_batch_fn=_eval_batch,
            out_dir=tmp_path / "bad_singleton",
            subject_digest="s",
            panel_digest="p",
            batch_size=1,
            forbid_singleton_fallback=True,
        )

    class _NoBatchPolicy:
        policy_id = "serial-only"

        def reset_episode(self) -> None:
            return None

        def propose_with_telemetry(self, _obs: Any) -> Any:
            raise AssertionError("should not be reached")

        def extract_representations(self, _obs: Sequence[Any]) -> dict[str, torch.Tensor]:
            return {}

    with pytest.raises(ValueError, match="SINGLETON_FALLBACK_FORBIDDEN"):
        batched_rollout(
            _NoBatchPolicy(),
            StaticPromptKernel(),
            [{"world_id": "w1"}, {"world_id": "w2"}],
            forbid_singleton_fallback=True,
        )


def test_level8_dynamic_multi_gpu_campaign_corrective_dispatch_failure_recovery_and_timing(tmp_path: Path) -> None:
    from gauntlet.adapters.models import X7ModelAdapter
    from gauntlet.adapters.reference_model import build_gauntlet_model

    # 1. Dynamic campaign with GAUNTLET qualification, preregistered corrective routing, obligation ledger & real confirmation
    diag_payload = {
        "findings": [
            {
                "finding_id": "DIAG-G1",
                "epistemic_status": "CONFIRMED_DEFECT",
                "symptom": "Mechanism gate collapse on A03",
                "evidence_ids": ["A03"],
            }
        ]
    }
    rules = [
        PreregisteredCorrectiveRule(
            rule_id="RULE_CORRECT_G",
            action_id="UPGRADE_TO_PREF",
            trigger_test_ids=("A03",),
            target_job_ids=("J_CORR",),
            job_patch={"architecture": "P-Ref+", "updates": 6, "extra": {"objective": "corrected_ce"}},
        )
    ]
    resolver = GauntletBridge.build_job_resolver(rules)

    seen_jobs: dict[str, tuple[str, int, str]] = {}
    ckpt_dir = tmp_path / "camp_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        SessionJob("J_TRACK_A", "Base", 7, 17, 4, session="S1", extra={"stage": "S1", "arm_id": "Base"}),
        SessionJob("J_DIAG", "Base", 7, 17, 4, session="S1", extra={"stage": "S1", "arm_id": "Diag"}),
        SessionJob(
            "J_CORR",
            "Base",
            19,
            29,
            4,
            session="S2",
            extra={"stage": "S2", "depends_on": ["J_DIAG"], "arm_id": "Corr"},
        ),
    ]

    led = ScientificObligationLedger(tmp_path / "camp_obligations.json", program="X8-DYN", source_commit="e" * 40)
    led.register_many(
        [
            ScientificObligation(
                obligation_id="OB-TRACK-A",
                program="X8-DYN",
                title="Independent track A",
                kind=ObligationKind.CONTROL_ARM.value,
                required_job_ids=("J_TRACK_A",),
            ),
            ScientificObligation(
                obligation_id="OB-CORR",
                program="X8-DYN",
                title="Corrective downstream arm",
                kind=ObligationKind.CORRECTIVE_EXPERIMENT.value,
                required_job_ids=("J_DIAG", "J_CORR"),
            ),
            ScientificObligation(
                obligation_id="OB-CONFIRM",
                program="X8-DYN",
                title="Sealed confirmation",
                kind=ObligationKind.CONFIRMATION_EVALUATION.value,
                required_job_ids=("J_TRACK_A", "J_CORR"),
            ),
        ]
    )

    def _runner(job: SessionJob, _wr: Path, dev: str) -> dict[str, Any]:
        seen_jobs[job.job_id] = (job.architecture, int(job.updates), dev)
        arch_ckpt = "P-Ref+" if job.architecture == "P-Ref+" else "Base"
        m = build_gauntlet_model(arch_ckpt, scale="tiny", seed=7)
        torch.save({"architecture": arch_ckpt, "model_state_dict": m.state_dict()}, ckpt_dir / f"{job.job_id}.pt")
        out: dict[str, Any] = {
            "exit_code": 0,
            "completed_updates": int(job.updates),
            "eval_rows": 8,
            "dataset_counts": {"eval": 8},
        }
        if job.job_id == "J_DIAG":
            out["gauntlet_diagnostics"] = diag_payload
        return out

    def _conf_fn(done_jobs: Sequence[str], _recs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        led.transition("OB-TRACK-A", ObligationStatus.COMPLETED, note="Track A done")
        led.transition("OB-CORR", ObligationStatus.COMPLETED, note="Corrective arm done")
        rec = GauntletBridge.execute_independent_confirmation(
            campaign_id="X8-DYN",
            cohort_id="dyn_confirm",
            custody_dir=tmp_path / "dyn_work",
            required_job_ids=["J_TRACK_A", "J_CORR"],
            checkpoint_paths={j: ckpt_dir / f"{j}.pt" for j in ("J_TRACK_A", "J_CORR")},
            checkpoint_loader=lambda j, p: X7ModelAdapter(
                build_gauntlet_model("Base", scale="tiny", seed=7),
                subject_id=j,
                is_fixture=True,
            ),
            completed_job_ids=done_jobs,
            panel_id="sealed_confirm_v1",
            parents_per_family=1,
            families=("X01",),
            source_commit="e" * 40,
            out_dir=tmp_path / "dyn_work",
        )
        if rec.status == "CONFIRMED":
            led.transition("OB-CONFIRM", ObligationStatus.COMPLETED, evidence_sha256=rec.evidence_sha256, note="Confirmed")
        return rec.to_dict()

    orch = CampaignOrchestrator(campaign_id="X8-DYN", source_commit="e" * 40, work_dir=tmp_path / "dyn_work")
    res = orch.run_registered_plan(
        jobs,
        job_runner=_runner,
        devices=("cuda:0", "cuda:1"),
        measured_seconds_per_update=0.1,
        scheduling_mode="dynamic",
        allow_backfill=True,
        preserve_cross_campaign_resume=True,
        job_resolver=resolver,
        obligation_ledger=led,
        gauntlet_qualify_fn=lambda: {"verdict": "QUALIFIED", "subject_id": "X8-DYN"},
        confirmation_fn=_conf_fn,
        confirm_lock_path=tmp_path / "dyn_work" / "CONFIRM_LOCK.json",
        confirm_required_job_ids=("J_TRACK_A", "J_CORR"),
        require_confirmation_evidence=True,
        export_prefix="ELENDRIL_X8_DYN",
        export_dir=tmp_path / "dyn_exports",
        write_full_zip=False,
        live_wall_clock_preemption=False,
    )
    assert res["status"] == "COMPLETE"
    assert res["scheduling_mode"] == "dynamic"
    assert res["training_complete"] is True
    assert res["scientifically_complete"] is True
    assert res["confirmation_executed"] is True
    assert seen_jobs["J_CORR"][:2] == ("P-Ref+", 6)
    assert set(res["dispatched_devices"]) == {"cuda:0", "cuda:1"}
    assert (tmp_path / "dyn_work" / "TIMING_BREAKDOWN.json").is_file()
    assert (tmp_path / "dyn_work" / "RESOLVED_JOBS.json").is_file()
    assert (tmp_path / "dyn_work" / "SCIENTIFIC_OBLIGATIONS.json").is_file()

    # 2. Failed worker lane in dynamic mode preserves completed peer work & marks incomplete
    orch_fail = CampaignOrchestrator(campaign_id="X8-FAIL", source_commit="e" * 40, work_dir=tmp_path / "fail_work")
    fail_res = orch_fail.run_registered_plan(
        [
            SessionJob("OK_LANE", "Base", 7, 17, 2, extra={"arm_id": "A"}),
            SessionJob("BAD_LANE", "Base", 19, 29, 2, extra={"arm_id": "B"}),
        ],
        job_runner=lambda j, _wr, _d: 1 if j.job_id == "BAD_LANE" else {"exit_code": 0, "completed_updates": 2, "eval_rows": 4},
        devices=("cuda:0", "cuda:1"),
        measured_seconds_per_update=0.1,
        scheduling_mode="dynamic",
        live_wall_clock_preemption=False,
    )
    assert fail_res["status"] == "PARTIAL"
    assert fail_res["completed_jobs"] == ["OK_LANE"]
    assert fail_res["failed_job_ids"] == ["BAD_LANE"]
    assert fail_res["training_complete"] is False

    # 3. Timing ledger + notebook planner + pinned notebook output_root
    tl = CampaignTimingLedger(campaign_id="T1")
    tl.add("training", 12.0)
    tl.add("evaluation", 3.0)
    tsum = tl.summary(total_wall_seconds=16.0)
    assert tsum["phases_seconds"]["training_seconds"] == 12.0
    assert tsum["unattributed_residual_seconds"] == 1.0

    nb = build_pinned_kaggle_notebook(
        source_commit="e" * 40,
        title="X8 Test",
        launch_command="python -m experiments.x8",
        mirror_outputs_to_working=True,
        output_root="/kaggle/working/x8-volume",
        preflight_canary_backend="x1_rd2",
    )
    nb_path = tmp_path / "x8.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    assert verify_pinned_notebook_bytes(nb_path, nb)["match"] is True
    src_joined = "".join("".join(c["source"]) for c in nb["cells"])
    assert "/kaggle/working/x8-volume" in src_joined
    assert "PYTHONHASHSEED" in src_joined and "CUBLAS_WORKSPACE_CONFIG" in src_joined

    # Plan notebooks across S20 vs S50
    np_plan = plan_notebook_sessions(
        jobs=[
            {"job_id": f"s20_{i}", "updates": 1024, "architecture": "S20"} for i in range(6)
        ] + [
            {"job_id": f"s50_{i}", "updates": 2048, "architecture": "S50"} for i in range(6)
        ],
        seconds_per_update_by_group={"S20": 1.0, "S50": 4.0},
        eval_seconds_by_group={"S20": 30.0, "S50": 180.0},
        parallel_workers=2,
        session_minutes=300.0,
        reserve_minutes=30.0,
    )
    assert np_plan["recommended_notebooks"] >= 2 and np_plan["single_notebook_feasible"] is False


def test_level8_manual_sync_and_gauntlet_feedback_docs() -> None:
    for rel in (
        "research/planthir/GAUNTLET_FEEDBACK.md",
        "research/planthir/LEVEL8_FAILURE_FORENSICS_AND_UPGRADE.md",
        "research/planthir/GAUNTLET_INTEGRATION_GUIDE.md",
        "research/planthir/ARCHITECTURE_AND_PHILOSOPHY.md",
        "AGENTS.md",
    ):
        assert (REPO_ROOT / rel).is_file(), f"missing doc: {rel}"

    fb_text = (REPO_ROOT / "research/planthir/GAUNTLET_FEEDBACK.md").read_text(encoding="utf-8")
    for needle in (
        "public_anchor_v1",
        "SealedPanelCustody",
        "EVIDENCE.jsonl",
        "CheckpointCatalog.inspect_pt_file",
        "ConfirmLock.log_access",
    ):
        assert needle in fb_text

    arch_text = (REPO_ROOT / "research/planthir/ARCHITECTURE_AND_PHILOSOPHY.md").read_text(encoding="utf-8")
    assert "7d." in arch_text and "Level 8" in arch_text

    for doc_name in ("PALANTIRI_AGENT.md", "orchestrator_agent.md", "execution_agent.md"):
        root_b = (REPO_ROOT / doc_name).read_bytes()
        assert root_b == (REPO_ROOT / "anra_v5/planthir" / doc_name).read_bytes()
        assert root_b == (REPO_ROOT / "research/planthir" / doc_name).read_bytes()
        txt = root_b.decode("utf-8")
        assert "PLANTHIR_LEVEL = 10" in txt
        assert "Independent confirmation" in txt


def test_level8_x9a_feedback_exports_telemetry_external_panel_zip_audit_and_sys_executable(tmp_path: Path) -> None:
    from anra_v5.palantiri import (
        CheckpointCatalog,
        GenerationTelemetryRecord,
        ObligationKind,
        ObligationStatus,
        PreregisteredCorrectiveRule,
        ScientificObligation,
        ScientificObligationLedger,
        audit_zip_binary_members,
        export_session_archives,
        extract_generation_text,
        generate_telemetry_batch,
        normalize_generation_output,
        verify_session_archive,
    )
    from gauntlet.adapters.models import TorchByteModelAdapter
    from gauntlet.adapters.reference_model import build_gauntlet_model

    # 1. Namespace export symmetry between anra_v5.palantiri, anra_v5.planthir, and anra_v5.planter
    for sym in (
        "ScientificObligationLedger",
        "ScientificObligation",
        "ObligationKind",
        "ObligationStatus",
        "PreregisteredCorrectiveRule",
        "GenerationTelemetryRecord",
        "audit_zip_binary_members",
    ):
        assert hasattr(pal, sym) and hasattr(pla, sym) and hasattr(plt_pkg, sym)

    # 2. Standardized GenerationTelemetryRecord across str, dict, PredictionOutput-like, and model batch
    rec_str = normalize_generation_output("ANSWER:7")
    rec_dict = normalize_generation_output({"text": "ANSWER:7", "mean_token_prob": 0.9, "seq_log_prob": -0.2, "valid_utf8": True})
    assert isinstance(rec_str, GenerationTelemetryRecord) and rec_str.text == "ANSWER:7"
    assert rec_dict.mean_token_prob == pytest.approx(0.9) and extract_generation_text(rec_dict) == "ANSWER:7"

    class _StrGenModel:
        def generate_bytes_batch(self, prompts: Sequence[str]) -> list[str]:
            return [f"ANSWER:{i}" for i, _ in enumerate(prompts)]

    t_rows = generate_telemetry_batch(_StrGenModel(), ["p0", "p1"])
    assert [r.text for r in t_rows] == ["ANSWER:0", "ANSWER:1"]

    # 3. GauntletBridge.build_external_panel + list[dict] auto-coercion in qualify_before_training / evaluate_checkpoint
    custom_cases = [
        {"case_id": "x9_c0", "family": "MOD13", "prompt": "MOD13: 2+11=?", "gold_payload": "0"},
        {"case_id": "x9_c1", "family": "MOD13", "public_prompt": "MOD13: 3+1=?", "gold_payload": "4"},
    ]
    panel_obj = Palantiri.gauntlet_build_external_panel("x9_mod13_panel", custom_cases)
    assert panel_obj.panel_id == "x9_mod13_panel" and panel_obj.total_views == 2

    m_ext = build_gauntlet_model("Base", scale="tiny", seed=7)
    ad_ext = TorchByteModelAdapter(m_ext, subject_id="x9_ext", is_fixture=True)
    v_ext = GauntletBridge.qualify_before_training(
        ad_ext,
        out_dir=tmp_path / "qual_ext",
        profile="quick",
        max_tier="T1",
        requested_tests=("I01", "C01"),
        external_panel=custom_cases,
    )
    assert v_ext.verdict == "QUALIFIED"
    ev_ext = GauntletBridge.evaluate_checkpoint(
        ad_ext,
        out_dir=tmp_path / "eval_ext",
        profile="quick",
        max_tier="T2",
        requested_tests=("I01", "C01"),
        external_panel={"panel_id": "x9_dict_panel", "cases": custom_cases},
    )
    assert ev_ext["passed"] is True

    # 4. Post-export FULL.zip binary weight audit & CheckpointCatalog zip-aware classification
    src_dir = tmp_path / "src_files"
    src_dir.mkdir(parents=True, exist_ok=True)
    rep_f = src_dir / "REPORT.md"
    rep_f.write_text("# Report\n", encoding="utf-8")
    ckpt_pt = src_dir / "model_s7.pt"
    torch.save({"architecture": "Base", "model_state_dict": m_ext.state_dict()}, ckpt_pt)
    bin_model = src_dir / "model.bin"
    bin_model.write_bytes(b"weights-payload")
    bin_opt = src_dir / "optimizer.bin"
    bin_opt.write_bytes(b"opt-payload")

    exp_res = export_session_archives(
        src_dir,
        tmp_path / "exports",
        prefix="ELENDRIL_X9A",
        analysis_files={"REPORT.md": rep_f},
        full_files={
            "REPORT.md": rep_f,
            "checkpoints/job0/model_s7.pt": ckpt_pt,
        },
        summary_files={"REPORT.md": rep_f},
        source_commit="f" * 40,
        required_binary_members=("checkpoints/job0/model_s7.pt",),
        min_full_binary_members=1,
        write_binary_audit_json=True,
    )
    assert exp_res["full_zip_binary_audit"]["verified"] is True
    assert (tmp_path / "exports" / "FULL_ZIP_BINARY_AUDIT.json").is_file()
    ver_full = verify_session_archive(
        exp_res["archives"]["full"],
        expected_source_commit="f" * 40,
        required_binary_members=("checkpoints/job0/model_s7.pt",),
        min_binary_members=1,
    )
    assert ver_full["binary_audit"]["binary_member_count"] == 1

    # Missing binary member fails closed cleanly
    with pytest.raises(ValueError, match="INSUFFICIENT_BINARY_MEMBERS"):
        audit_zip_binary_members(exp_res["archives"]["analysis"], min_binary_count=1)

    cat_zips = CheckpointCatalog.from_paths([tmp_path / "exports"])
    by_name = {d["archive_name"]: d for d in cat_zips.archive_classifications}
    assert by_name["ELENDRIL_X9A_FULL.zip"]["archive_classification"] == "WEIGHTS_ARCHIVE"
    assert by_name["ELENDRIL_X9A_FULL.zip"]["checkpoint_type"] == "inference_only"
    assert by_name["ELENDRIL_X9A_ANALYSIS.zip"]["archive_classification"] == "NO_WEIGHTS_ARCHIVE"

    exact_zip = tmp_path / "exact_bundle.zip"
    import zipfile as _zf
    with _zf.ZipFile(exact_zip, "w") as zf:
        zf.writestr("checkpoints/m/objects/abc/model.bin", b"w")
        zf.writestr("checkpoints/m/objects/abc/optimizer.bin", b"o")
        zf.writestr("checkpoints/m/objects/abc/rng.bin", b"r")
        zf.writestr("checkpoints/m/objects/abc/cursor.json", "{}")
    ex_info = Palantiri.inspect_zip_archive(exact_zip)
    assert ex_info["archive_classification"] == "WEIGHTS_ARCHIVE"
    assert ex_info["checkpoint_type"] == "exact_resume" and ex_info["exact_resume_capable"] is True

    # 5. sys.executable normalization in notebooks & scheduler
    nb = build_pinned_kaggle_notebook(
        source_commit="f" * 40,
        title="X9 SysExec",
        launch_command="python -m experiments.x9.launch_x9a",
        inventory_command="python -m experiments.x9.inv",
        preflight_commands=["python -m anra_v5.palantiri doctor"],
    )
    joined_nb = "".join("".join(c["source"]) for c in nb["cells"])
    assert joined_nb.count("sys.executable") >= 3

    from anra_v5.planthir.scheduler import IndependentWorkerScheduler, WorkerJobSpec
    seen_cmd: list[str] = []
    sched = IndependentWorkerScheduler(
        coordinator_root=tmp_path / "sched_sysexec",
        in_process_runner=lambda _j, _env, cmd: seen_cmd.extend(cmd) or 0,
    )
    sched.run([WorkerJobSpec(worker_id="w_py", work_root=tmp_path / "w_py", command=("python", "-c", "print(1)"), device="cpu")])
    assert seen_cmd[0] == sys.executable
