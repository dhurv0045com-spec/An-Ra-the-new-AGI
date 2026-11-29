from __future__ import annotations

import json

import pytest

from anra_v5.palantiri import detect_truth_leaks
from experiments.avendi_y6.tasks import (
    ALL_GRAMMARS,
    TRAIN_GRAMMARS,
    UNSEEN_GRAMMARS,
    bellman_tree_reference,
    bellman_voi_oracle,
    bellman_voi_values,
    build_executor_episodes,
    build_reader_items,
    canonical_y6_graph_sig,
    evaluate_y6_shortcuts,
    oracle_parse_public_prompt,
    oracle_solve_complete,
    preflight,
    render_grammar,
    strip_hidden_for_observation,
    verify_destructive_masks,
    verify_y6_split_disjointness,
)


def test_six_grammars_oracle_solves_100pct_and_invert_roles() -> None:
    rows = [("A0", "B1"), ("B1", "C2"), ("C2", "D3"), ("A1", "B2")]
    for g in ALL_GRAMMARS:
        for inv in (False, True):
            ren = render_grammar(rows, "A0", g, invert_roles=inv, cost=0.05, tool_available=True)
            parsed = oracle_parse_public_prompt(ren["public_prompt"])
            assert parsed["query"] == "A0"
            expected_rows = [(b, a) for a, b in rows] if inv else rows
            assert parsed["rows"] == expected_rows
            if not inv:
                ans, steps = oracle_solve_complete(parsed["rows"], parsed["query"])
                assert ans == "D3"
                assert steps == 3


def test_split_disjointness_8cell_cohesion_and_renamed_leak_rejection() -> None:
    splits_r = {sp: build_reader_items(7, 4, "procedural", sp) for sp in ("train", "dev", "confirm", "transfer")}
    disj_r = verify_y6_split_disjointness(splits_r)
    assert disj_r["passed"] is True
    assert disj_r["renamed_duplicate_caught"] is True
    assert not disj_r["overlaps"]
    assert not disj_r["straddling_families"]
    assert not disj_r["straddling_roles"]
    assert not disj_r["bad_cell_counts"]

    # Mutate a copied train cell into confirm with different ID, reversed edge order, and unseen grammar -> must be caught.
    planted = dict(splits_r["train"][0])
    planted["family_id"] = "confirm-planted-999"
    planted["rows"] = list(reversed(planted["rows"]))
    planted["grammar"] = UNSEEN_GRAMMARS[0]
    planted["canon_sig"] = canonical_y6_graph_sig(planted)
    assert any(canonical_y6_graph_sig(x) == planted["canon_sig"] for x in splits_r["train"])


def test_bellman_voi_dp_matches_independent_decision_tree_1e8() -> None:
    vec = bellman_voi_values([0.05, 0.35, 0.60], [True, True, True], reliability=1.0, abstain_reward=0.50)
    assert list(vec["optimal_is_query"]) == [True, True, False]
    for c in (0.05, 0.25, 0.35, 0.50, 0.60, 0.90):
        for obt in (True, False):
            for rel in (1.0, 0.85, 0.55):
                dp = bellman_voi_oracle(c, obt, reliability=rel)
                ref = bellman_tree_reference(c, obt, reliability=rel)
                assert abs(dp["optimal_value"] - ref["optimal_value"]) <= 1e-8
                assert dp["action"] == ref["action"]


def test_shortcuts_fail_destructive_masks_and_truth_firewall() -> None:
    eps = build_executor_episodes(7, 6, "confirm")
    sc = evaluate_y6_shortcuts(eps)
    assert sc["oracle_family_rate"] == 1.0
    assert sc["passed"] is True
    assert all(r <= 0.35 for r in sc["shortcut_family_rates"].values())

    masks = verify_destructive_masks(eps)
    assert masks["passed"] is True
    assert masks["checked_count"] > 0

    for ep in eps[:12]:
        obs = strip_hidden_for_observation(ep)
        assert detect_truth_leaks(json.dumps(obs)) == []
        assert "hidden" not in obs
        assert "expected" not in obs


def test_tasks_preflight_passes() -> None:
    pf = preflight()
    assert pf["passed"] is True
    assert pf["bellman_dp_1e8"] is True
    assert pf["shortcuts"]["passed"] is True
