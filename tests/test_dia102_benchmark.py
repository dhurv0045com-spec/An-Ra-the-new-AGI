"""DIA-102 tests: disjointness, class balance, oracle 100%, and shortcut-control rejection."""

from __future__ import annotations

from collections import Counter

from janus_nova_three.dia102_benchmark import (
    PLAN_OPTIONS,
    audit_disjointness,
    build_benchmark_suite,
)
from janus_nova_three.dia102_controls import evaluate_controls


def test_dia102_disjointness_and_balanced_planning() -> None:
    suite = build_benchmark_suite(seed=102000)
    disj = audit_disjointness(suite)
    assert disj["all_zero_byte_overlap"] is True, disj
    assert disj["all_zero_entity_overlap"] is True, disj
    assert disj["all_zero_perm_overlap"] is True, disj
    for split, exs in suite["splits"].items():
        plan_cnt = Counter(ex.gold for ex in exs if ex.problem.family == "planning")
        tot = sum(plan_cnt.values())
        for act in PLAN_OPTIONS:
            frac = plan_cnt[act] / max(1, tot)
            assert frac >= 0.20, f"{split} planning action {act} under-represented: {plan_cnt}"


def test_dia102_oracle_100_and_shortcuts_fail() -> None:
    suite = build_benchmark_suite(seed=102000)
    ctrl = evaluate_controls(suite["splits"]["TRAIN"], suite["splits"]["DEV_STRESS"], suite["cf_pairs"]["DEV_STRESS"])
    assert ctrl["PRIVILEGED_STRUCTURED_ORACLE"]["single_acc"] == 1.0
    assert ctrl["PRIVILEGED_STRUCTURED_ORACLE"]["cf_pair_mean"] == 1.0

    for bad in (
        "majority_class",
        "always_first_value",
        "always_last_value",
        "fourth_write_copy",
        "any_delete_detector",
        "recency_weighted",
        "bag_of_bytes",
        "char_bigram",
        "nearest_train_example",
    ):
        assert ctrl[bad]["cf_pair_mean"] < 0.35, f"Shortcut {bad} scored too high: {ctrl[bad]}"
        for sens_fam in ("A_relevant_edit", "D_entity_swap", "F_query_change_same_history", "I_temporal_order_flip"):
            assert ctrl[bad]["cf_by_family"][sens_fam] < 0.20, f"Shortcut {bad} cheated {sens_fam}: {ctrl[bad]}"
