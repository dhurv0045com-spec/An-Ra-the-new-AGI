"""Qualification tests for Gauntlet registry, diff planner, tiers, budgets, isolation, caching & custody."""

from __future__ import annotations

from pathlib import Path

from gauntlet.adapters import ExactOraclePolicy, SymbolicPolicyAdapter
from gauntlet.contracts import TestTier
from gauntlet.contracts.schemas import TestStatus
from gauntlet.planner import build_execution_plan, classify_changed_paths
from gauntlet.protocols import SealedPanelCustody, build_budget_spec, build_panel
from gauntlet.registry import build_default_registry
from gauntlet.runner import execute_gauntlet_run


def test_registry_contains_all_73_versioned_tests() -> None:
    reg = build_default_registry()
    assert len(reg) == 73
    ids = set(reg.all_ids())
    expected = (
        {f"I{i:02d}" for i in range(1, 10)}
        | {f"D{i:02d}" for i in range(1, 13)}
        | {f"A{i:02d}" for i in range(1, 19)}
        | {f"L{i:02d}" for i in range(1, 12)}
        | {f"C{i:02d}" for i in range(1, 17)}
        | {f"G{i:02d}" for i in range(1, 4)}
        | {f"E{i:02d}" for i in range(1, 5)}
    )
    assert ids == expected
    assert len(reg.coverage_matrix()) == 73


def test_diff_planner_routes_data_only_and_objective_only_without_training() -> None:
    reg = build_default_registry()

    data_diff = classify_changed_paths(["experiments/x7/tasks.py", "v5_data/bucket_cursor.py"])
    assert data_diff["inferred_subject_kind"] == "data"
    assert data_diff["training_required"] is False

    from gauntlet.adapters import build_branch_subject_manifest

    data_subj = build_branch_subject_manifest(
        branch="Elendril", commit="abc12345", changed_paths=data_diff["changed_paths"], inferred_kind="data"
    )
    plan_data = build_execution_plan(data_subj, build_budget_spec("standard", max_tier=TestTier.T1), reg)
    assert all(tid.startswith(("I", "D", "E")) for tid in plan_data.selected_tests)
    assert not any(tid.startswith(("C", "L")) for tid in plan_data.selected_tests)
    assert plan_data.t4_proposals == ()

    algo_diff = classify_changed_paths(["experiments/x7b/math.py", "v5_objectives/causal_lm.py"])
    assert algo_diff["inferred_subject_kind"] == "algorithm"
    algo_subj = build_branch_subject_manifest(
        branch="Elendril", commit="def67890", changed_paths=algo_diff["changed_paths"], inferred_kind="algorithm"
    )
    # Give algorithm subject backward/optimizer capabilities as a manifest
    from dataclasses import replace
    from gauntlet.contracts import AdapterCapabilities

    algo_subj = replace(algo_subj, capabilities=AdapterCapabilities(has_objective=True, can_backward=True, has_optimizer=True))
    plan_algo = build_execution_plan(algo_subj, build_budget_spec("standard", max_tier=TestTier.T1), reg)
    assert any(tid.startswith("L") for tid in plan_algo.selected_tests)
    assert not any(tid.startswith("D") for tid in plan_algo.selected_tests)
    assert not any(tid.startswith("C") for tid in plan_algo.selected_tests)


def test_tier_cap_and_budget_exhaustion_yield_explicit_statuses(tmp_path: Path) -> None:
    reg = build_default_registry()
    oracle = ExactOraclePolicy()

    # T1 cap must exclude all T2 and T3 tests with NOT_RUN_TIER_CAP
    budget_t1 = build_budget_spec("standard", max_tier=TestTier.T1)
    plan_t1 = build_execution_plan(oracle.manifest, budget_t1, reg)
    assert all(reg.get(tid).tier <= TestTier.T1 for tid in plan_t1.selected_tests)
    excl_map = {e.test_id: e.reason_code for e in plan_t1.excluded_tests}
    assert excl_map["C01"] == "NOT_RUN_TIER_CAP"

    # Tiny wall budget (0.0001s) forces remaining tests to NOT_RUN_BUDGET, never 0.0
    budget_tiny = build_budget_spec("quick", max_wall_seconds=0.0001)
    run_res = execute_gauntlet_run(oracle, budget=budget_tiny, out_dir=tmp_path / "budget_run", registry=reg)
    statuses = {r.test_id: r.status for r in run_res["results"]}
    assert TestStatus.NOT_RUN_BUDGET in statuses.values()
    for r in run_res["results"]:
        if r.status == TestStatus.NOT_RUN_BUDGET:
            assert r.primary_value is None
            assert r.score_0_100 is None


def test_error_isolation_and_atomic_cache_reuse(tmp_path: Path) -> None:
    def _flaky_crash(prompt: str) -> str:
        raise RuntimeError("Deliberate adapter crash inside test")

    crashing = SymbolicPolicyAdapter("fixture-crash", _flaky_crash, is_fixture=True)
    budget = build_budget_spec("quick", max_tier=TestTier.T2)
    res = execute_gauntlet_run(crashing, budget=budget, out_dir=tmp_path / "crash_run", requested_tests=("I01", "I04", "I05", "C01"))
    by_id = {r.test_id: r for r in res["results"]}
    assert by_id["I01"].status == TestStatus.PASS
    assert by_id["I04"].status == TestStatus.PASS
    assert by_id["I05"].status == TestStatus.ERROR  # Isolated exception -> ERROR, sibling tests still ran!

    # Content-addressed cache hit on second identical run
    cache_dir = tmp_path / "cache"
    oracle = ExactOraclePolicy()
    r1 = execute_gauntlet_run(oracle, budget=budget, out_dir=tmp_path / "run1", cache_dir=cache_dir, requested_tests=("I01", "I04", "C01"))
    r2 = execute_gauntlet_run(oracle, budget=budget, out_dir=tmp_path / "run2", cache_dir=cache_dir, requested_tests=("I01", "I04", "C01"))
    assert all(not r.from_cache for r in r1["results"])
    assert all(r.from_cache for r in r2["results"])
    assert r2["resource_usage"]["cache_hits"] == 3


def test_sealed_panel_custody_blocks_incomplete_and_repeated_access(tmp_path: Path) -> None:
    panel = build_panel("sealed_confirm_v1", parents_per_family=1)
    custody = SealedPanelCustody(tmp_path / "custody")
    custody.seal(["job-a", "job-b"], panel_digest=panel.panel_digest, source_commit="deadbeef")

    # Incomplete cohort must return PENDING_CONFIRMATION
    r_pending = custody.request_access(accessor_id="agent-1", cohort_id="cohort-1", completed_job_ids=["job-a"])
    assert r_pending["allowed"] is False
    assert r_pending["status"] == "PENDING_CONFIRMATION"

    # Complete cohort unlocks once
    r_ok = custody.request_access(accessor_id="agent-1", cohort_id="cohort-1", completed_job_ids=["job-a", "job-b"])
    assert r_ok["allowed"] is True
    assert r_ok["status"] == "GRANTED"

    # Second open for the same cohort must be flagged as SEALED_REPEATED_ACCESS
    r_repeat = custody.request_access(accessor_id="agent-2", cohort_id="cohort-1", completed_job_ids=["job-a", "job-b"])
    assert r_repeat["allowed"] is False
    assert r_repeat["status"] == "SEALED_REPEATED_ACCESS"
