"""Tests for local regret/anomaly discovery, agent briefing, incremental invalidation, next-step parity & v2 metering."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest

from anra_v5.palantiri import (
    ObligationKind,
    ObligationStatus,
    PairedTaskObservation,
    Palantiri,
    ProviderUsageRecord,
    SIX_BENCHMARK_TASKS,
    ScientificObligation,
    ScientificObligationLedger,
    build_evidence_index,
    compare_decision_regret,
    compute_incremental_invalidation,
    decompose_decision_regret,
    diff_planned_vs_resolved_scope,
    discover_anomalous_error_slices,
    generate_agent_brief,
    plan_remaining_updates_wave,
    query_evidence_index,
    reconcile_provider_usage,
    resolve_capabilities,
    validate_productivity_study_v2,
    verify_recovery_next_step_parity,
)


def test_regret_decomposition_identity_and_anomaly_slice_discovery() -> None:
    """Verify exact regret additive identity and generic concentrated wrong-action slice discovery."""

    # Baseline ("control"): mostly skips correctly except tiny noise
    base_rows = [
        {"oracle_query_value": 1.0, "best_nonquery_value": 3.0, "selected_action_value": 3.0, "chosen_action": "ABSTAIN", "seed": s}
        for s in (11, 22, 33, 44, 55)
    ] + [
        {"oracle_query_value": 5.0, "best_nonquery_value": 3.0, "selected_action_value": 5.0, "chosen_action": "QUERY", "seed": s}
        for s in (11, 22, 33, 44, 55)
    ]
    # Treatment: commits both unnecessary query error (abs(q-f)) and fallback error (f-a)
    trt_rows = [
        # Wrong fallback when skipping: oracle_best = f = 3.0, selected a = 1.0 -> fallback_error = 2.0, purchase_error = 0.0
        {"oracle_query_value": 1.0, "best_nonquery_value": 3.0, "selected_action_value": 1.0, "chosen_action": "ANSWER:B", "seed": s}
        for s in (11, 22, 33, 44, 55)
    ] + [
        # Wrong query purchase: oracle_best = f = 5.0, queried a = 4.0 -> purchase_error = |4-5| = 1.0
        {"oracle_query_value": 4.0, "best_nonquery_value": 5.0, "selected_action_value": 4.0, "chosen_action": "QUERY", "seed": s}
        for s in (11, 22, 33, 44, 55)
    ]
    comp = compare_decision_regret(base_rows, trt_rows)
    assert math.isclose(comp["treatment"]["mean_purchase_error"] + comp["treatment"]["mean_fallback_error"], comp["treatment"]["mean_total_regret"], rel_tol=1e-9)
    assert math.isclose(comp["fallback_share_of_excess_regret"], 2.0 / 3.0, rel_tol=1e-6)

    # Corrupted row (negative regret) must fail closed
    with pytest.raises(ValueError, match="REGRET_DECOMPOSITION_IDENTITY_FAILED"):
        decompose_decision_regret(
            [{"oracle_query_value": 1.0, "best_nonquery_value": 2.0, "selected_action_value": 5.0, "chosen_action": "ABSTAIN"}]
        )

    # Anomaly slice discovery across generic columns with zero hardcoded values
    rows = []
    for seed in (1, 2, 3, 4):
        for i in range(10):
            # Healthy slice S_A: accurate
            rows.append({"regime": "S_A", "prompt_kind": "clean", "seed": seed, "oracle_action": "ABSTAIN", "chosen_action": "ABSTAIN"})
            # Concentrated failure slice S_B: predicts wrong action "ACT_X" in 8/10 cases per seed
            pred = "ACT_X" if i < 8 else "ABSTAIN"
            rows.append({"regime": "S_B", "prompt_kind": "unfamiliar", "seed": seed, "oracle_action": "ABSTAIN", "chosen_action": pred})

    anom = discover_anomalous_error_slices(rows, group_keys=("regime", "prompt_kind"), min_group_rows=5)
    assert anom["cause_status"] == "CAUSE_UNRESOLVED"
    assert anom["anomalous_slice_count"] >= 1
    top = anom["slices"][0]
    assert top["group"] == {"regime": "S_B", "prompt_kind": "unfamiliar"}
    assert top["dominant_wrong_action"] == "ACT_X"
    assert top["unique_seeds_with_errors"] == 4
    assert "label_swap_with_output_remapping" in anom["recommended_interventions"]


def test_capability_catalog_scope_diff_and_agent_brief_cli(tmp_path: Path) -> None:
    """Verify dependency resolution, evidence index query, fail-closed scope diff, and brief/design CLI."""

    caps = resolve_capabilities(["confirmation", "decisions"])
    assert caps["resolved_order"][0] == "core"
    assert "measurement" in caps["resolved_order"]  # auto-added dependency of confirmation
    assert any(a["capability_id"] == "measurement" for a in caps["auto_added"])

    with pytest.raises(ValueError, match="Unknown design focus"):
        resolve_capabilities(["nonexistent_module"])

    # Silent scope drop must fail closed even if job counts match
    scope_bad = diff_planned_vs_resolved_scope(
        planned_scope={"arms": ["control", "treatment_split"], "seeds": ["7", "19"], "job_ids": ["j1", "j2"]},
        resolved_scope={"arms": ["control", "treatment_alias"], "seeds": ["7", "19"], "job_ids": ["j1", "j_alt"]},
    )
    assert scope_bad["passed"] is False
    assert any(d["missing_item"] == "treatment_split" for d in scope_bad["silent_scope_drops"])

    # Explicit amendment authorizes scope adjustment cleanly
    scope_ok = diff_planned_vs_resolved_scope(
        planned_scope={"arms": ["control", "opt_arm"], "seeds": ["7"]},
        resolved_scope={"arms": ["control"], "seeds": ["7"]},
        amendments=[{"dimension": "arms", "item": "opt_arm", "reason": "owner_budget_deferred"}],
    )
    assert scope_ok["passed"] is True

    # Real repo evidence index + brief
    repo_root = Path(__file__).resolve().parents[1]
    idx = build_evidence_index(repo_root)
    assert idx["entry_count"] >= 1
    hits = query_evidence_index(idx, "replication independent seed gauntlet")
    assert hits["match_count"] >= 1

    brief = generate_agent_brief(repo_root, focus=("decisions", "mechanism"), query="replication gauntlet")
    assert "Write down what you would test if Palantiri did not exist" in brief["brief_markdown"]
    assert brief["approx_tokens"] < 2000

    p_brief = subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", "brief", "--focus", "decisions", "measurement"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Palantiri Compact Task Brief" in p_brief.stdout

    p_design = subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", "design", "--focus", "decisions", "confirmation"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RESOLVED_WITH_HOOKS" in p_design.stdout


def test_incremental_invalidation_wave_admission_and_recovery_parity(tmp_path: Path) -> None:
    """Test invalidation graph, measured remaining-update wave slices, and next-step recovery parity."""

    base = {
        "report_wording_digest": "w1",
        "exploratory_slice_digest": "s1",
        "scorer_version": "sc1",
        "prompt_or_decoder_digest": "pd1",
        "architecture_or_loss_digest": "al1",
        "training_data_digest": "td1",
        "unseen_world_split_digest": "uw1",
        "exposure_boundary": "public",
    }
    wording_only = {**base, "report_wording_digest": "w2"}
    inv_w = compute_incremental_invalidation(base, wording_only)
    assert inv_w["invalidated_stages"] == ["rendered_report"]
    assert "scores" in inv_w["reusable_artifacts"]

    decoder_chg = {**base, "prompt_or_decoder_digest": "pd2"}
    inv_d = compute_incremental_invalidation(base, decoder_chg)
    assert "frozen_weights" in inv_d["reusable_artifacts"]
    assert "raw_predictions" in inv_d["invalidated_stages"]

    loss_chg = {**base, "architecture_or_loss_digest": "al2"}
    inv_l = compute_incremental_invalidation(base, loss_chg)
    assert inv_l["trajectory_resume_allowed"] is False

    confirm_cross = {**base, "exposure_boundary": "confirm"}
    inv_c = compute_incremental_invalidation(base, confirm_cross)
    assert inv_c["cache_reuse_forbidden"] is True

    # Remaining-update wave admission with dual reserves preserves registered target_updates
    wave = plan_remaining_updates_wave(
        [
            {"job_id": "j1", "target_updates": 1000, "completed_updates": 600, "disk_bytes": 100},
            {"job_id": "j2", "target_updates": 1000, "completed_updates": 200, "disk_bytes": 100},
            {"job_id": "j3_no_disk", "target_updates": 500, "completed_updates": 0, "disk_bytes": 5000},
        ],
        observed_sec_per_update=0.5,
        remaining_wall_seconds=250.0,
        free_disk_bytes=1000,
        working_reserve_bytes=400,
        export_reserve_bytes=350,
        num_lanes=2,
    )
    assert wave["available_disk_after_reserves_bytes"] == 250
    by_id = {x["job_id"]: x for x in wave["admitted_jobs"]}
    assert by_id["j1"]["admitted_updates"] == 400
    assert by_id["j1"]["status"] == "ADMITTED_FULL"
    assert by_id["j2"]["admitted_updates"] == 500
    assert by_id["j2"]["status"] == "ADMITTED_RESUMABLE_SLICE"
    assert by_id["j2"]["registered_target_updates"] == 1000
    assert wave["deferred_jobs"][0]["reason"] == "DISK_RESERVE_EXHAUSTED"

    # Next-step recovery parity catches broken cursor restoration even when weights match!
    def _build():
        return {"w": 1.0, "cursor": 7, "opt": 10}

    def _step(st):
        st["cursor"] += 1
        st["opt"] += 2
        st["w"] += 0.1 * st["cursor"]
        return {
            "weight_sha256": f"w_{st['w']:.6f}",
            "loss": 1.0 / st["w"],
            "stream_cursor": st["cursor"],
            "scaler_state_digest": "sc_1",
            "rng_state_digest": "rng_1",
            "optimizer_state_digest": f"opt_{st['opt']}",
        }

    def _save(st, d: Path):
        (d / "s.txt").write_text(f"{st['w']},{st['cursor']},{st['opt']}", encoding="utf-8")

    def _load_good(d: Path):
        w, c, o = (d / "s.txt").read_text(encoding="utf-8").split(",")
        return {"w": float(w), "cursor": int(c), "opt": int(o)}

    def _load_broken_cursor(d: Path):
        w, _c, o = (d / "s.txt").read_text(encoding="utf-8").split(",")
        return {"w": float(w), "cursor": 0, "opt": int(o)}

    ok = verify_recovery_next_step_parity(_build, _step, _save, _load_good, tmp_path / "rec_ok")
    assert ok["passed"] is True
    bad = verify_recovery_next_step_parity(_build, _step, _save, _load_broken_cursor, tmp_path / "rec_bad")
    assert bad["passed"] is False
    assert "STREAM_CURSOR_MISMATCH" in bad["mismatches"]


def test_obligations_required_vs_optional_and_productivity_v2_metering(tmp_path: Path) -> None:
    """Separate required core completion from pending optional blocks & enforce hardened study validators."""

    ledger = ScientificObligationLedger(tmp_path / "OB.json", program="V9.1")
    ledger.register_many(
        [
            ScientificObligation(
                obligation_id="OB_CORE",
                program="V9.1",
                title="Required 80 fits",
                kind=ObligationKind.PRIMARY_HYPOTHESIS.value,
                status=ObligationStatus.COMPLETED.value,
                required_job_ids=("core_1",),
                resolution_note="done",
                is_optional=False,
            ),
            ScientificObligation(
                obligation_id="OB_OPTIONAL",
                program="V9.1",
                title="Optional extension blocks",
                kind=ObligationKind.CARRIED_FORWARD.value,
                status=ObligationStatus.PENDING.value,
                required_job_ids=("opt_1",),
                is_optional=True,
            ),
        ]
    )
    comp = ledger.evaluate_completion(
        completed_job_ids=["core_1"],
        cause_status="CAUSE_UNRESOLVED",
        promotion_eligible=False,
    )
    assert comp["core_complete"] is True
    assert comp["required_coverage"] == {"completed": 1, "total": 1}
    assert comp["optional_coverage"] == {"completed": 0, "total": 1}
    assert comp["optional_unresolved_obligation_ids"] == ["OB_OPTIONAL"]
    assert comp["cause_status"] == "CAUSE_UNRESOLVED"
    assert comp["promotion_eligible"] is False

    forced = ledger.evaluate_completion(
        completed_job_ids=["core_1"], confirmation_executed=True, delivery_verified=True,
        promotion_eligible=True,
    )
    assert not forced["independent_replication_eligible"]
    assert not forced["promotion_eligible"]

    # Valid balanced v2 study across all 6 tasks
    valid_obs = []
    for t in SIX_BENCHMARK_TASKS:
        tid = t["task_id"]
        valid_obs.append(PairedTaskObservation(tid, "p1", "baseline_first", 1000, 200, 100.0, 20.0, 0.98, 0.99, True))
        valid_obs.append(PairedTaskObservation(tid, "p2", "planthir_first", 1000, 200, 100.0, 20.0, 0.97, 0.98, True))
    v2_ok = validate_productivity_study_v2(valid_obs)
    assert v2_ok["passed"] is True
    assert math.isclose(v2_ok["end_to_end_saving"], 0.8, rel_tol=1e-6)

    # Negative fixture A: globally balanced but locally confounded task orders
    confounded = []
    for idx, t in enumerate(SIX_BENCHMARK_TASKS):
        tid = t["task_id"]
        order = "baseline_first" if idx % 2 == 0 else "planthir_first"
        confounded.append(PairedTaskObservation(tid, f"p{idx}", order, 1000, 200, 100.0, 20.0, 0.98, 0.98, True))
    assert any("LOCALLY_CONFOUNDED_TASK_ORDER" in d for d in validate_productivity_study_v2(confounded)["defects"])

    # Negative fixture B: single 0.94 quality hidden among high means + zero tokens + failed check
    one_low = list(valid_obs[:-1]) + [
        PairedTaskObservation(SIX_BENCHMARK_TASKS[-1]["task_id"], "p2", "planthir_first", 1000, 200, 100.0, 20.0, 0.99, 0.94, True)
    ]
    assert any("QUALITY_FLOOR_BREACH" in d for d in validate_productivity_study_v2(one_low)["defects"])

    zero_tok = list(valid_obs[:-1]) + [
        PairedTaskObservation(SIX_BENCHMARK_TASKS[-1]["task_id"], "p2", "planthir_first", 1000, 0, 100.0, 20.0, 0.99, 0.99, True)
    ]
    assert any("NONPOSITIVE_USAGE_OR_TIME" in d for d in validate_productivity_study_v2(zero_tok)["defects"])

    fail_check = list(valid_obs[:-1]) + [
        PairedTaskObservation(SIX_BENCHMARK_TASKS[-1]["task_id"], "p2", "planthir_first", 1000, 200, 100.0, 20.0, 0.99, 0.99, False)
    ]
    assert any("FAILED_VERIFICATION_CHECK" in d for d in validate_productivity_study_v2(fail_check)["defects"])

    # Provider usage deduplication & amortization break-even math: F=2_000_000, M=1_000_000, L=650_000, U=150_000 -> 40 exps
    usage = reconcile_provider_usage(
        [
            ProviderUsageRecord("req_m", "t1", "M", 900_000, 100_000),
            ProviderUsageRecord("req_m", "t1", "M", 900_000, 100_000),  # duplicate delivery dropped
            ProviderUsageRecord("req_l", "t1", "L", 600_000, 50_000),
            ProviderUsageRecord("req_u", "t1", "U", 130_000, 20_000),
        ],
        setup_tokens_F=2_000_000,
        num_experiments=1,
    )
    assert usage["duplicate_requests_dropped"] == 1
    assert usage["totals_by_workflow"] == {"M": 1_000_000, "L": 650_000, "U": 150_000}
    assert math.isclose(usage["end_to_end_saving"], 0.85, rel_tol=1e-6)
    assert math.isclose(usage["incremental_saving"], 1.0 - 150_000 / 650_000, rel_tol=1e-6)
    assert usage["amortized_80pct_breakeven_experiments"] == 40
    assert Palantiri.brief(".", focus=("decisions",))["capabilities"]["resolved_order"] == ["core", "decisions"]
