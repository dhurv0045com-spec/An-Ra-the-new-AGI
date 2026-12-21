"""Unit tests for the X9-Metacog -> Utility execution survival audit."""

from experiments.vx95.execution_audit import run_execution_survival_audit


def test_execution_survival_audit_detects_silent_exclusion_and_verifies_variants():
    report = run_execution_survival_audit(scale="tiny", seed=7)
    assert report["schema"] == "elendil-vx95-execution-survival-audit-v1"
    exc = report["exclusion_report"]
    assert exc["utility_excluded_from_base_params"] > 0
    assert "router_v5" in exc["excluded_top_modules"]
    assert "executor" in exc["excluded_top_modules"]

    by_name = {v["variant"]: v for v in report["variants"]}
    assert set(by_name) == {"extracted_core", "complete_wrapper", "selected_subset"}

    # extracted_core silently never calls router_v5 or executor
    assert by_name["extracted_core"]["router_v5_called"] is False
    assert by_name["extracted_core"]["executor_called"] is False

    # complete_wrapper actually invokes router_v5 and executor
    assert by_name["complete_wrapper"]["router_v5_called"] is True
    assert by_name["complete_wrapper"]["executor_called"] is True
    assert by_name["complete_wrapper"]["reversible_intervention_max_abs_diff"] > 0.0

    # selected_subset excludes router_v5/executor deliberately while retaining active copy gate
    assert by_name["selected_subset"]["router_v5_called"] is False
    assert by_name["selected_subset"]["executor_called"] is False
    assert by_name["selected_subset"]["reversible_intervention_max_abs_diff"] > 0.0

    for v in report["variants"]:
        assert v["output_finite"] is True
        assert v["optimizer_ownership_verified"] is True
        assert v["nonzero_grad_param_count"] > 0
        assert v["changed_param_count_after_1_step"] > 0
        assert v["save_reload_max_abs_diff"] == 0.0
