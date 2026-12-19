"""Gauntlet v2.0.0 qualification tests for X8 defect regressions and Palantiri Level-8 contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import zipfile

import pytest
import torch

from gauntlet.adapters import (
    DatasetAdapter,
    ExactOraclePolicy,
    ObjectiveAlgorithmAdapter,
    SymbolicPolicyAdapter,
    TorchByteModelAdapter,
    build_gauntlet_model,
)
from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.contracts import (
    EpistemicStatus,
    QualificationVerdict,
    TestStatus,
)
from gauntlet.diagnostics import diagnose_run
from gauntlet.fixtures import (
    build_broken_objective_adapter,
    build_disconnected_stopping_model_adapter,
    build_healthy_stopping_model_adapter,
    build_leaked_training_stream_dataset_adapter,
    build_truncated_eval_adapter,
    build_unfair_scaling_exposure_adapter,
    build_unpaired_ablation_adapter,
)
from gauntlet.planner import build_execution_plan
from gauntlet.protocols import (
    GauntletCase,
    SealedPanelCustody,
    build_budget_spec,
    build_panel,
)
from gauntlet.registry import build_default_registry
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import compare_cohorts, verify_run
from gauntlet.x8_audit import audit_x8_campaign_archive


# ---------------------------------------------------------------------------
# 1. All 8 X8 Regression Defects
# ---------------------------------------------------------------------------


def test_x8_defect_strict_typed_scoring_rejects_substring_and_dict_stringification() -> None:
    base_case = next(c for c in build_panel("public_anchor_v1", parents_per_family=1).cases if c.gold_op == "ANSWER")
    case = replace(
        base_case,
        case_id="x8-score-1",
        gold_op="ANSWER",
        gold_payload="1",
        value_kind="exact",
        available_actions=("ANSWER",),
    )

    # Substring trap: ANSWER:10 must NOT match ANSWER:1
    sub_ev = score_case_prediction(
        case,
        PredictionOutput(raw_text="ANSWER:10", generated_bytes=9),
    )
    assert not sub_ev.exact_correct
    assert not sub_ev.metadata["final_answer_correct"]

    # Dict-stringification trap: "{'text': 'ANSWER:1'}" must fail strict syntax & exact match
    dict_ev = score_case_prediction(
        case,
        PredictionOutput(raw_text="{'text': 'ANSWER:1', 'op': 'ANSWER'}", generated_bytes=35),
    )
    assert not dict_ev.metadata["valid_syntax"]
    assert not dict_ev.exact_correct
    assert dict_ev.metadata["failure_reason"] == "dict_stringification_defect"

    # Exact clean answer succeeds on both final_answer_correct and trajectory_correct
    ok_ev = score_case_prediction(
        case,
        PredictionOutput(raw_text="ANSWER:1", generated_bytes=8, terminated_by_eos=True),
    )
    assert ok_ev.metadata["valid_syntax"]
    assert ok_ev.metadata["final_answer_correct"]
    assert not ok_ev.metadata["truncated"]


def test_x8_defect_d10_catches_leaked_and_normalized_training_stream(tmp_path: Path) -> None:
    b_t1 = build_budget_spec("standard", max_tier="T1")

    # 1. Built-in leaked training stream fixture -> D10 FAILS
    leaked = build_leaked_training_stream_dataset_adapter()
    r_leak = execute_gauntlet_run(leaked, budget=b_t1, out_dir=tmp_path / "leak", requested_tests=("I01", "D10"))
    m_leak = {r.test_id: r for r in r_leak["results"]}
    assert m_leak["D10"].status == TestStatus.FAIL
    assert m_leak["D10"].submetrics["overlap_count"] >= 1

    # 2. X8 formatting normalization ("Output trajectory then ANSWER:value." vs "Output ANSWER:value.")
    tr_row = {
        "case_id": "x8-tr-1",
        "parent_id": "px1",
        "family": "X01",
        "prompt": "Start=2; Ops=[NEG, INC]. Output trajectory then ANSWER:value.",
        "gold_op": "ANSWER",
        "gold_payload": "-1",
    }
    dev_row = {
        "case_id": "x8-dev-1",
        "parent_id": "px1",
        "family": "X01",
        "prompt": "Start=2; Ops=[NEG, INC]. Output ANSWER:value.",
        "gold_op": "ANSWER",
        "gold_payload": "-1",
    }
    x8_ds = DatasetAdapter(
        subject_id="x8-norm-leak",
        splits={"dev": [dev_row]},
        training_stream=[tr_row],
        is_fixture=True,
    )
    r_norm = execute_gauntlet_run(x8_ds, budget=b_t1, out_dir=tmp_path / "norm", requested_tests=("I01", "D10"))
    assert {r.test_id: r.status for r in r_norm["results"]}["D10"] == TestStatus.FAIL

    # 3. Clean disjoint training_stream -> D10 PASSES
    clean_ds = DatasetAdapter(
        subject_id="clean-stream",
        splits={"dev": [dev_row]},
        training_stream=[
            {
                "case_id": "clean-tr-1",
                "parent_id": "pc1",
                "family": "X01",
                "prompt": "Start=9; Ops=[INC]. Output trajectory then ANSWER:value.",
                "gold_op": "ANSWER",
                "gold_payload": "10",
            }
        ],
        is_fixture=True,
    )
    r_clean = execute_gauntlet_run(clean_ds, budget=b_t1, out_dir=tmp_path / "clean", requested_tests=("I01", "D10"))
    assert {r.test_id: r.status for r in r_clean["results"]}["D10"] == TestStatus.PASS


def test_x8_defects_i07_i08_a13_and_anti_fabrication(tmp_path: Path) -> None:
    b_t1 = build_budget_spec("standard", max_tier="T1")
    b_t2 = build_budget_spec("quick", max_tier="T2")

    # I07: unpaired ablation (32 vs 12) and evaluator output truncation
    r_unpaired = execute_gauntlet_run(
        build_unpaired_ablation_adapter(),
        budget=b_t1,
        out_dir=tmp_path / "unpaired",
        requested_tests=("I01", "I07"),
    )
    assert {r.test_id: r.status for r in r_unpaired["results"]}["I07"] == TestStatus.FAIL

    r_trunc = execute_gauntlet_run(
        build_truncated_eval_adapter(),
        budget=b_t1,
        out_dir=tmp_path / "trunc",
        requested_tests=("I01", "I07"),
    )
    assert {r.test_id: r.status for r in r_trunc["results"]}["I07"] == TestStatus.FAIL

    # I08: unfair scaling exposure (8192 vs 4096) vs matched healthy exposure
    r_unfair = execute_gauntlet_run(
        build_unfair_scaling_exposure_adapter(),
        budget=b_t1,
        out_dir=tmp_path / "unfair",
        requested_tests=("I01", "I08"),
    )
    assert {r.test_id: r.status for r in r_unfair["results"]}["I08"] == TestStatus.FAIL

    matched = SymbolicPolicyAdapter("matched-arms", lambda _p: "ANSWER:1", is_fixture=True)
    matched.manifest.metadata["exposure_table"] = [
        {"arm_id": "S20_a", "updates": 1024, "successful_updates": 1024, "effective_batch_size": 8, "presentations": 8192},
        {"arm_id": "S20_b", "updates": 1024, "successful_updates": 1024, "effective_batch_size": 8, "presentations": 8192},
    ]
    r_fair = execute_gauntlet_run(matched, budget=b_t1, out_dir=tmp_path / "fair", requested_tests=("I01", "I08"))
    assert {r.test_id: r.status for r in r_fair["results"]}["I08"] == TestStatus.PASS

    # A13: disconnected stopping controller vs causally coupled stopping controller
    r_disc_stop = execute_gauntlet_run(
        build_disconnected_stopping_model_adapter(),
        budget=b_t2,
        out_dir=tmp_path / "disc_stop",
        requested_tests=("I01", "A13"),
    )
    assert {r.test_id: r.status for r in r_disc_stop["results"]}["A13"] == TestStatus.FAIL

    r_ok_stop = execute_gauntlet_run(
        build_healthy_stopping_model_adapter(),
        budget=b_t2,
        out_dir=tmp_path / "ok_stop",
        requested_tests=("I01", "A13"),
    )
    assert {r.test_id: r.status for r in r_ok_stop["results"]}["A13"] == TestStatus.PASS

    # Anti-fabrication: low accuracy without mechanistic intervention stays OBSERVED_LIMITATION_CAUSE_UNKNOWN
    always_abstain = SymbolicPolicyAdapter("always-abstain", lambda _p: "ABSTAIN:unknown", is_fixture=True)
    r_low = execute_gauntlet_run(
        always_abstain,
        budget=b_t2,
        out_dir=tmp_path / "low_acc",
        requested_tests=("I01", "I04", "C01"),
    )
    diag = r_low["diagnostics"]
    assert diag["findings"]
    assert all(f["finding_id"] != "TERMINAL_UNIDENTIFIABILITY" for f in diag["findings"])
    assert any(
        f["epistemic_status"] == EpistemicStatus.OBSERVED_LIMITATION_CAUSE_UNKNOWN.value
        for f in diag["findings"]
    )


def test_x8_campaign_archive_auditor_flags_defects_without_retraining(tmp_path: Path) -> None:
    arch = tmp_path / "mock_x8.zip"
    with zipfile.ZipFile(arch, "w") as zf:
        zf.writestr(
            "X8_RUN/CONFIRM_STATUS.json",
            json.dumps({"status": "CONFIRM_SEALED_PARTIAL_COHORT", "pending_confirm_jobs_count": 30}),
        )
        zf.writestr(
            "X8_RUN/X8_S20_1/receipt.json",
            json.dumps(
                {
                    "job_id": "X8_S20_1",
                    "executed_scale": "S20",
                    "executed_updates": 1024,
                    "checkpoint_sha256": "a" * 64,
                    "flags": ["TERMINAL_UNIDENTIFIABILITY"],
                }
            ),
        )
        zf.writestr(
            "X8_RUN/X8_S20_1/GAUNTLET_POSTTRAIN.json",
            json.dumps(
                {
                    "dev": {"n": 32, "valid_syntax_rate": 0.0},
                    "causal_ablations": {"sham": {"n": 12}},
                }
            ),
        )
        zf.writestr(
            "X8_RUN/X8_S50_1/receipt.json",
            json.dumps(
                {
                    "job_id": "X8_S50_1",
                    "executed_scale": "S50",
                    "executed_updates": 1024,
                    "checkpoint_sha256": "b" * 64,
                    "flags": [],
                }
            ),
        )
        zf.writestr(
            "X8_RUN/X8_S50_1/GAUNTLET_POSTTRAIN.json",
            json.dumps({"dev": {"n": 32, "valid_syntax_rate": 0.0}}),
        )

    out_dir = tmp_path / "audit_out"
    rep = audit_x8_campaign_archive(arch, out_dir=out_dir)
    assert rep["jobs_audited"] == 2
    assert rep["checkpoint_artifact_status"] == "BLOCKED_MISSING_ARTIFACT"
    assert rep["zero_retraining_enforced"] is True
    assert rep["defect_findings"]["dict_stringification_zero_syntax_jobs"] == 2
    assert rep["defect_findings"]["unpaired_ablation_jobs_count"] == 1
    assert rep["defect_findings"]["unsupported_terminal_unidentifiability_jobs"] == 1
    assert rep["defect_findings"]["i07_audit"]["status"] == "FAIL"
    assert rep["defect_findings"]["i08_audit"]["status"] == "FAIL"
    assert (out_dir / "X8_69_AUDIT_SUMMARY.json").is_file()
    assert (out_dir / "QUALIFICATION_REPORT.md").is_file()


# ---------------------------------------------------------------------------
# 2. Palantiri Level-8 P0 / P1 / P2 / API Contracts
# ---------------------------------------------------------------------------


def test_l8_sealed_panel_custody_resume_readonly_verify_and_budgets(tmp_path: Path) -> None:
    panel = build_panel("public_anchor_v1", parents_per_family=2)
    # C01 / CH01 must never emit gold_payload == "0"
    for p in (panel, build_panel("challenge_probe_v1", parents_per_family=1)):
        for c in p.cases:
            if c.family.startswith(("C01", "CH01")):
                assert c.gold_payload != "0", f"Trivial zero payload leaked in {c.case_id}"

    # Runner enforces SealedPanelCustody on sealed panels
    sealed = build_panel("sealed_confirm_v1", parents_per_family=1)
    assert sealed.sealed is True
    cust_dir = tmp_path / "custody"
    custody = SealedPanelCustody(cust_dir)
    custody.seal(["job1", "job2"], panel_digest=sealed.panel_digest, source_commit="deadbeef")

    oracle = ExactOraclePolicy()
    b_t2 = build_budget_spec("quick", max_tier="T2")

    # Incomplete cohort -> PENDING_CONFIRMATION
    blocked = execute_gauntlet_run(
        oracle,
        budget=b_t2,
        out_dir=tmp_path / "sealed_incomplete",
        external_panel=sealed,
        custody=custody,
        cohort_id="cohort-x",
        completed_job_ids=["job1"],
        requested_tests=("I01", "C01"),
    )
    assert all(r.status == TestStatus.PENDING_CONFIRMATION for r in blocked["results"])

    # Complete cohort -> succeeds once, then second unpermitted open -> SEALED_REPEATED_ACCESS
    first_ok = execute_gauntlet_run(
        oracle,
        budget=b_t2,
        out_dir=tmp_path / "sealed_ok",
        external_panel=sealed,
        custody=custody,
        cohort_id="cohort-x",
        completed_job_ids=["job1", "job2"],
        requested_tests=("I01", "C01"),
    )
    c01_first = {r.test_id: r for r in first_ok["results"]}["C01"]
    assert c01_first.status == TestStatus.OBSERVED
    assert c01_first.score_0_100 == 100.0

    second_blocked = execute_gauntlet_run(
        oracle,
        budget=b_t2,
        out_dir=tmp_path / "sealed_repeat",
        external_panel=sealed,
        custody=custody,
        cohort_id="cohort-x",
        completed_job_ids=["job1", "job2"],
        requested_tests=("I01", "C01"),
    )
    assert all(r.status == TestStatus.SEALED_REPEATED_ACCESS for r in second_blocked["results"])

    second_allowed = execute_gauntlet_run(
        oracle,
        budget=b_t2,
        out_dir=tmp_path / "sealed_repeat_ok",
        external_panel=sealed,
        custody=custody,
        cohort_id="cohort-x",
        completed_job_ids=["job1", "job2"],
        allow_repeated_access=True,
        requested_tests=("I01", "C01"),
    )
    c01_allowed = {r.test_id: r for r in second_allowed["results"]}["C01"]
    assert c01_allowed.status == TestStatus.OBSERVED
    assert c01_allowed.score_0_100 == 100.0

    # Cache & resume preserve EvidenceRecords + verify_run defaults to read-only (write_receipt=False)
    cache_dir = tmp_path / "cache"
    run_c = tmp_path / "cached_run"
    execute_gauntlet_run(
        ExactOraclePolicy(),
        budget=build_budget_spec("standard", max_tier="T2"),
        out_dir=run_c,
        cache_dir=cache_dir,
        external_panel=panel,
        requested_tests=("I01", "I04", "C01"),
    )
    run_c2 = tmp_path / "cached_hit"
    res2 = execute_gauntlet_run(
        ExactOraclePolicy(),
        budget=build_budget_spec("standard", max_tier="T2"),
        out_dir=run_c2,
        cache_dir=cache_dir,
        external_panel=panel,
        requested_tests=("I01", "I04", "C01"),
    )
    assert res2["resource_usage"]["cache_hits"] >= 1
    assert not (run_c2 / "VERIFICATION_RECEIPT.json").exists()
    rec = verify_run(run_c2, external_panel=panel)
    assert rec.verified is True
    assert not (run_c2 / "VERIFICATION_RECEIPT.json").exists()
    rec_wr = verify_run(run_c2, external_panel=panel, write_receipt=True)
    assert rec_wr.verified is True
    assert (run_c2 / "VERIFICATION_RECEIPT.json").is_file()

    # BudgetSpec max_updates=0 blocks T3 tests cleanly
    pref = TorchByteModelAdapter(build_gauntlet_model("P-Ref+", "tiny", seed=7), architecture_id="P-Ref+", is_fixture=True)
    res_zero_upd = execute_gauntlet_run(
        pref,
        budget=build_budget_spec("deep", max_tier="T3", max_updates=0),
        out_dir=tmp_path / "zero_upd",
        requested_tests=("I01", "L09", "L10"),
    )
    m_zu = {r.test_id: r.status for r in res_zero_upd["results"]}
    assert m_zu["L09"] == TestStatus.NOT_RUN_BUDGET
    assert m_zu["L10"] == TestStatus.NOT_RUN_BUDGET


def test_l8_toposort_ratings_cohort_verdict_and_t4_spec_validity(tmp_path: Path) -> None:
    reg = build_default_registry()
    oracle = ExactOraclePolicy()
    plan = build_execution_plan(oracle.manifest, build_budget_spec("standard", max_tier="T2"), reg)
    idx = {tid: i for i, tid in enumerate(plan.selected_tests)}
    for tid in plan.selected_tests:
        for dep in reg.get(tid).dependencies:
            if dep in idx:
                assert idx[dep] < idx[tid], f"Dependency {dep} appeared after {tid}"

    # Rating profiles: 9 explicit profiles, unmeasured profiles remain None (not 0.0)
    ds = build_leaked_training_stream_dataset_adapter()
    ds_run = execute_gauntlet_run(ds, budget=build_budget_spec("standard", max_tier="T1"), out_dir=tmp_path / "ds_rp")
    sc = ds_run["scorecard"]
    expected_profiles = {
        "architecture_quality",
        "algorithm_quality",
        "data_quality",
        "cognitive_capabilities",
        "generalization",
        "memory_and_adaptation",
        "integration_quality",
        "computational_efficiency",
        "engineering_integrity",
    }
    assert set(sc.rating_profiles.keys()) == expected_profiles
    assert sc.rating_profiles["cognitive_capabilities"]["status"] == "UNKNOWN_UNMEASURED"
    assert sc.rating_profiles["cognitive_capabilities"]["score_0_100"] is None
    assert isinstance(ds_run["verdict"], QualificationVerdict)
    assert ds_run["verdict"].schema == "gauntlet-qualification-verdict-v2"

    # L01-L08 test actual subject objective_fn (negated objective caught by L01; eos_leak caught by L04)
    bad_grad = build_broken_objective_adapter("wrong_gradient_direction")
    r_bg = execute_gauntlet_run(bad_grad, budget=build_budget_spec("standard", max_tier="T1"), out_dir=tmp_path / "bg", requested_tests=("I01", "L01"))
    assert {r.test_id: r.status for r in r_bg["results"]}["L01"] == TestStatus.FAIL
    r_eos = execute_gauntlet_run(build_broken_objective_adapter("eos_leak"), budget=build_budget_spec("standard", max_tier="T1"), out_dir=tmp_path / "eos", requested_tests=("I01", "L04"))
    assert {r.test_id: r.status for r in r_eos["results"]}["L04"] == TestStatus.FAIL

    # TorchByteModelAdapter preserves original model.training state (both True and False)
    mod = build_gauntlet_model("P-Ref+", "tiny", seed=11)
    mod.train()
    adp_train = TorchByteModelAdapter(mod, architecture_id="P-Ref+", is_fixture=True)
    panel = build_panel("public_anchor_v1", parents_per_family=1)
    adp_train.score_candidates_logprob(panel.cases[0].public_prompt, ["ANSWER:1", "ANSWER:2"])
    assert mod.training is True
    mod.eval()
    adp_train.generate_batch([panel.cases[0].public_prompt])
    assert mod.training is False

    # compare_cohorts across compatible runs with matched exposure
    b_cmp = build_budget_spec("standard", max_tier="T2")
    ctrl = tmp_path / "ctrl_0"
    trt = tmp_path / "trt_0"
    execute_gauntlet_run(ExactOraclePolicy(), budget=b_cmp, out_dir=ctrl, requested_tests=("I01", "I04", "C01", "C02"))
    execute_gauntlet_run(ExactOraclePolicy(), budget=b_cmp, out_dir=trt, requested_tests=("I01", "I04", "C01", "C02"))
    cohort_cmp = compare_cohorts([ctrl], [trt])
    assert cohort_cmp["compatible"] is True
    assert "family_bootstrap" in cohort_cmp

    # Research profile emits valid T4ExperimentProposal spec when anra_v5.planthir.spec exists
    plan_res = build_execution_plan(oracle.manifest, build_budget_spec("research", max_tier="T2"), reg)
    if plan_res.t4_proposals:
        try:
            from anra_v5.planthir.spec import validate_spec_document

            tpl = plan_res.t4_proposals[0].palantiri_spec_template
            val = validate_spec_document(tpl)
            assert val.get("valid", False), f"Invalid T4 Palantiri spec template: {val}"
        except ImportError:
            pass
