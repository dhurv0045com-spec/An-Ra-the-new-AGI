"""Comprehensive tests for GAUNTLET V9.5 independent judge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gauntlet.v4.io_contract import AdapterContractError
from gauntlet.v95 import (
    CanonicalCase,
    CaseStatus,
    EvalTrack,
    ExpectedCaseManifest,
    InputPrivilege,
    V95Prediction,
    V95PredictionCache,
    build_v95_benchmark_suite,
    build_v95_replay_subjects,
    build_worked_average_vs_guard_example,
    check_two_cent_per_seed_guard,
    cold_rescore_bundle,
    compare_clustered_arms,
    enumerate_affine_mod_p_world,
    interpret_affine_a,
    interpret_affine_b,
    interpret_graph_a,
    interpret_graph_b,
    interpret_registers_a,
    interpret_registers_b,
    run_exact_oracle_control,
    run_shuffled_demo_control,
    run_v95_stage0,
    run_v95_stage1,
    run_v95_stage2,
    score_v95_predictions,
    validate_panel_health,
    verify_adapter_contract,
)


def test_dual_interpreters_and_exhaustive_tiny_world_enumeration() -> None:
    assert interpret_affine_a(3, [(2, 1), (4, 3)], 11) == interpret_affine_b(3, [(2, 1), (4, 3)], 11)
    assert interpret_registers_a([1, 2, 3, 4], [("ADD", 0, 1), ("MUL2", 2, 2), ("DEL", 0, 0), ("COPY", 3, 2)], 13) == (
        interpret_registers_b([1, 2, 3, 4], [("ADD", 0, 1), ("MUL2", 2, 2), ("DEL", 0, 0), ("COPY", 3, 2)], 13)
    )
    assert interpret_graph_a([("A", "B"), ("B", "C"), ("C", "D")], "A", 3) == interpret_graph_b([("A", "B"), ("B", "C"), ("C", "D")], "A", 3)

    amb = enumerate_affine_mod_p_world([(1, 3)], 2, p=5)
    assert not amb["identifiable"] and len(amb["possible_outputs"]) > 1
    ident = enumerate_affine_mod_p_world([(0, 2), (1, 4)], 3, p=5)
    assert ident["identifiable"] and ident["possible_outputs"] == ["3"]


def test_hidden_fields_blocked_from_model_view_and_sealed_excluded() -> None:
    cases = build_v95_benchmark_suite(include_sealed=False)
    assert not any(c.split == "sealed_confirm" for c in cases)
    assert any(c.case_id == "reg_a13_overlap_01" for c in cases)
    assert any(c.case_id == "reg_billion_len12_vs_16" for c in cases)
    lengths = {c.depth for c in cases if c.family.startswith("length_")}
    assert lengths == {4, 8, 12, 16, 24, 32}

    for c in cases:
        mv = c.model_view()
        for hidden in ("world_id", "family", "semantic_program", "changed_variable", "expected_relation", "gold_answer", "gold_trace", "split"):
            assert hidden not in mv
            assert hidden not in mv["public_input"]

    with pytest.raises(ValueError, match="Hidden field"):
        CanonicalCase(
            case_id="leak", parent_id="p", variant_id="v", world_id="w", family="f",
            track=EvalTrack.RAW_TOKENS, input_privilege=InputPrivilege.TOOL_FREE_FROZEN,
            rendering="pipe", public_input={"gold_answer": "42"},
            semantic_program={}, changed_variable=None, expected_relation="base",
            gold_answer="42", gold_trace=("42",), depth=1, split="public_dev",
        )


def test_panel_health_accepts_good_suite_and_rejects_leaked_or_shortcut_panels() -> None:
    cases = build_v95_benchmark_suite()
    health = validate_panel_health(cases)
    assert health["accepted"] is True, f"Broken panel: {health}"
    assert health["oracle_accuracy"] == 1.0
    assert run_exact_oracle_control(cases) == 1.0
    assert run_shuffled_demo_control(cases)["invariance_rate"] == 1.0

    # Inject fragmented parent across splits -> must reject
    c0 = cases[0]
    frag = CanonicalCase(**{**c0.__dict__, "case_id": "frag_dup", "split": "fresh_eval" if c0.split != "fresh_eval" else "public_dev"})
    bad_leak = validate_panel_health(list(cases) + [frag])
    assert bad_leak["accepted"] is False
    assert "CROSS_SPLIT_LEAKAGE_OR_FRAGMENTED_PARENT" in bad_leak["broken_reasons"]

    # Inject constant-label shortcut panel -> must reject
    trivial = [
        CanonicalCase(
            case_id=f"tr_{i}", parent_id=f"tp_{i}", variant_id="b", world_id="w", family="triv",
            track=EvalTrack.PARSED_STATE_UPDATE, input_privilege=InputPrivilege.TOOL_FREE_FROZEN,
            rendering="pipe", public_input={"x": i, "ops": [[1, 0]], "mod": 7},
            semantic_program={"kind": "affine_chain", "x": 0, "ops": [[1, 0]], "mod": 7},
            changed_variable=None, expected_relation="base", gold_answer="0", gold_trace=("0",),
            depth=1, split="fresh_eval",
        )
        for i in range(5)
    ]
    bad_sc = validate_panel_health(trivial)
    assert bad_sc["accepted"] is False
    assert any(r.startswith("SHORTCUT_SOLVED:") for r in bad_sc["broken_reasons"])


def test_adapter_contract_good_and_broken_subjects_and_stale_cache() -> None:
    cases = build_v95_benchmark_suite()[:6]
    subjects = build_v95_replay_subjects()

    good_res = verify_adapter_contract(subjects["good_oracle"], cases)
    assert good_res["passed"] is True
    assert good_res["adapter_errors"] == []

    for name in ("broken_nan_logits", "broken_invalid_output", "broken_missing_logits", "broken_wrong_device", "broken_nan_numeric"):
        res = verify_adapter_contract(subjects[name], cases)
        assert res["passed"] is False, f"{name} should fail adapter contract"
        assert res["adapter_errors"], f"{name} must emit ADAPTER_ERROR"

    # Unsupported track/intervention must NEVER count as PASS
    unsup_res = verify_adapter_contract(subjects["unsupported_interventions"], cases)
    assert "interventions" in unsup_res["unsupported"]
    assert unsup_res["checks"]["interventions"]["status"] == CaseStatus.UNSUPPORTED.value

    # Stale cache entry MUST be rejected
    cache = V95PredictionCache()
    key = cache.build_key(subject_id="good", parameter_digest="d1", decoder_config={"temp": 0.0}, case=cases[0])
    cache.inject_stale_for_test(key, bad_sig="wrong_state")
    with pytest.raises(AdapterContractError) as exc:
        cache.get(key, expected_meta_sig="right_state")
    assert exc.value.code == "STALE_CACHE_MISMATCH"


def test_stage0_stage1_cache_cold_rescore_and_stage2_reports(tmp_path: Path) -> None:
    cases = build_v95_benchmark_suite()
    manifest = ExpectedCaseManifest.from_cases("v95_test", cases)
    subjects = build_v95_replay_subjects()
    good = subjects["good_oracle"]

    # Stage 0 fail-fast rejects broken adapter
    with pytest.raises(RuntimeError, match="Stage 0 FAILED"):
        run_v95_stage0(subjects["broken_nan_logits"], cases, manifest=manifest, fail_fast=True)

    s0 = run_v95_stage0(good, cases, manifest=manifest, fail_fast=True)
    assert s0["passed"] is True

    # Stage 1 uncached vs cached must match identically
    cache = V95PredictionCache()
    s1_uncached = run_v95_stage1(
        good, cases, manifest=manifest, cache=cache, out_dir=tmp_path / "arm_good",
        gpu_seconds=1.25, regrets_by_seed={101: 0.5, 102: 0.6, 103: 0.4},
        old_skill_before={"decision": 0.90}, old_skill_after={"decision": 0.92},
        has_controlled_sham=True,
    )
    s1_cached = run_v95_stage1(
        good, cases, manifest=manifest, cache=cache,
        gpu_seconds=1.25, regrets_by_seed={101: 0.5, 102: 0.6, 103: 0.4},
        has_controlled_sham=True,
    )
    assert s1_cached["cache_hits"] == len(cases)
    assert s1_uncached["scores"]["scenarios"] == s1_cached["scores"]["scenarios"]
    assert s1_uncached["scores"]["manifest_coverage"]["ok"] is True
    assert s1_uncached["scores"]["no_cross_task_average"] is True

    # Independent cold rescore matches Stage 1 digest & scores
    cold = cold_rescore_bundle(tmp_path / "arm_good", cases, expected_manifest=manifest)
    assert cold["digest_verified"] is True
    assert cold["scores"]["parent_joint_outcomes"] == s1_uncached["scores"]["parent_joint_outcomes"]

    # Candidate with unsupported track must never report PASS on unsupported scenarios
    s1_unsup = run_v95_stage1(subjects["unsupported_interventions"], cases, manifest=manifest, regrets_by_seed={101: 0.5, 102: 3.1, 103: 0.4})
    unsup_rows = [r for r in s1_unsup["scores"]["scenarios"] if r["track"] != EvalTrack.PARSED_STATE_UPDATE.value]
    assert all(r["status"] == CaseStatus.UNSUPPORTED.value for r in unsup_rows)

    # Stage 2 outputs matrix, one-page owner report & handoff contract
    s2 = run_v95_stage2([s1_uncached, s1_unsup], baseline_arm_id="good_oracle", out_dir=tmp_path / "stage2")
    assert "GAUNTLET V9.5 Independent Evaluation" in s2["owner_report_md"]
    assert (tmp_path / "stage2" / "V95_COMPARISON_MATRIX.json").is_file()
    assert (tmp_path / "stage2" / "V95_OWNER_REPORT.md").is_file()
    assert (tmp_path / "stage2" / "V95_HANDOFF_CONTRACT.json").is_file()
    mat = json.loads((tmp_path / "stage2" / "V95_COMPARISON_MATRIX.json").read_text(encoding="utf-8"))
    assert mat["no_cross_task_average"] is True
    assert mat["arms"][1]["two_cent_guard"]["status"] == "FAIL"
    assert mat["arms"][1]["two_cent_guard"]["violating_seeds"] == [102]


def test_two_cent_guard_worked_example_and_clustered_stats() -> None:
    wx = build_worked_average_vs_guard_example()
    assert wx["headline_average_accuracy"] == 0.92
    assert wx["two_cent_per_seed_guard"]["passed"] is False
    assert wx["two_cent_per_seed_guard"]["violating_seeds"] == [102]
    assert wx["promotion_decision"] == "REJECT_GUARD_VIOLATED"

    g_ok = check_two_cent_per_seed_guard({1: 1.0, 2: 1.0}, {1: 2.5, 2: 3.0})
    assert g_ok["passed"] is True

    cmp_small = compare_clustered_arms({"p1": True, "p2": False}, {"p1": True, "p2": True}, n_independent_seeds=2)
    assert cmp_small["seed_ci_status"] == "SUPPRESSED_BELOW_MIN_SEEDS"
    assert cmp_small["experimental_unit"] == "parent_cluster"

    # Missing coverage caught by manifest
    cases = build_v95_benchmark_suite()[:2]
    manifest = ExpectedCaseManifest.from_cases("cov", cases)
    res = score_v95_predictions(cases, [V95Prediction(case_id=cases[0].case_id, status=CaseStatus.PASS, answer=cases[0].gold_answer)], expected_manifest=manifest)
    assert res["manifest_coverage"]["ok"] is False
    assert res["manifest_coverage"]["missing"] == [cases[1].case_id]


def test_regression_guards_partial_unsupported_duplicates_tombstone_and_zip_slip(tmp_path: Path) -> None:
    import zipfile

    from gauntlet.v4.bundle import load_handoff_bundle

    # 1. Partial UNSUPPORTED must not be scored as a 0% model failure
    all_cases = build_v95_benchmark_suite()
    fam_cases = [c for c in all_cases if c.track == EvalTrack.PARSED_STATE_UPDATE and c.family == "unseen_rule_family"]
    assert len(fam_cases) >= 2
    preds = [
        V95Prediction(case_id=fam_cases[0].case_id, status=CaseStatus.PASS, answer=fam_cases[0].gold_answer, trace=fam_cases[0].gold_trace),
        *[V95Prediction(case_id=c.case_id, status=CaseStatus.UNSUPPORTED, error_code="TRACK_UNSUPPORTED") for c in fam_cases[1:]],
    ]
    sc = score_v95_predictions(fam_cases, preds)
    row = sc["scenarios"][0]
    assert row["eligibility"] == "PARTIAL_UNSUPPORTED"
    assert row["status"] == CaseStatus.PASS.value
    assert row["complete_family_accuracy"] == 1.0

    # 2. Duplicate prediction case_id must NEVER silently PASS
    dup_preds = [
        V95Prediction(case_id=fam_cases[0].case_id, status=CaseStatus.PASS, answer=fam_cases[0].gold_answer, trace=fam_cases[0].gold_trace),
        V95Prediction(case_id=fam_cases[0].case_id, status=CaseStatus.PASS, answer=fam_cases[0].gold_answer, trace=fam_cases[0].gold_trace),
    ]
    dup_sc = score_v95_predictions([fam_cases[0]], dup_preds)
    assert dup_sc["manifest_coverage"]["duplicates"] == [fam_cases[0].case_id]
    assert dup_sc["scenarios"][0]["status"] == CaseStatus.ADAPTER_ERROR.value
    assert dup_sc["scenarios"][0]["eligibility"] == "DUPLICATE_PREDICTIONS"

    # 3. Reading or doing arithmetic on a tombstoned register must raise in BOTH interpreters
    for fn in (interpret_registers_a, interpret_registers_b):
        with pytest.raises(ValueError, match="tombstoned"):
            fn([1, 2], [("DEL", 0, 0), ("INC", 0, 0)], 13)
        with pytest.raises(ValueError, match="tombstoned"):
            fn([1, 2], [("DEL", 0, 0), ("COPY", 1, 0)], 13)
    # Overwriting a deleted dst from a live src remains valid
    assert interpret_registers_a([1, 2], [("DEL", 0, 0), ("COPY", 0, 1)], 13) == (
        interpret_registers_b([1, 2], [("DEL", 0, 0), ("COPY", 0, 1)], 13)
    )

    # 4. Cache metadata signature includes protocol version consistently
    sig = V95PredictionCache.metadata_signature(parameter_digest="abc", decoder_config={"temp": 0.0})
    assert "gauntlet-v95-protocol-v1" in sig

    # 5. Zip-slip traversal must be blocked in load_handoff_bundle
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(AdapterContractError) as exc:
        load_handoff_bundle(bad_zip)
    assert exc.value.code == "ZIP_PATH_TRAVERSAL"

    # 6. Zero intra-split exact duplicates in canonical V9.5 suite
    health = validate_panel_health(all_cases)
    assert health["accepted"] is True
    assert health["dedup"]["intra_split_exact_duplicates"] == 0
