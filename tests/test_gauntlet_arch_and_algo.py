"""Qualification tests for Architecture (A01-A12) and Algorithm (L01-L10) testers."""

from __future__ import annotations

import importlib
from pathlib import Path

from gauntlet.adapters import (
    ObjectiveAlgorithmAdapter,
    X7ModelAdapter,
    build_gauntlet_model,
    compute_reference_objective_losses,
)
from gauntlet.contracts import TestStatus, TestTier
from gauntlet.fixtures import (
    build_broken_objective_adapter,
    build_disconnected_graft_adapter,
    build_disconnected_mechanism_adapter,
    build_fp16_overflow_adapter,
)
from gauntlet.protocols import build_budget_spec
from gauntlet.runner import execute_gauntlet_run


def test_architecture_passes_healthy_and_catches_disconnected_and_fp16_defects(tmp_path: Path) -> None:
    b_std = build_budget_spec("standard", max_tier=TestTier.T2)

    # Healthy P-Ref+ tiny model passes A01, A02, A03, A12 and leaves weights untouched
    pref = X7ModelAdapter(build_gauntlet_model("P-Ref+", "tiny", seed=7), architecture_id="P-Ref+", is_fixture=True)
    res_ok = execute_gauntlet_run(pref, budget=b_std, out_dir=tmp_path / "pref_ok", requested_tests=("I01", "A01", "A02", "A03", "A12"))
    m_ok = {r.test_id: r for r in res_ok["results"]}
    assert m_ok["A01"].status == TestStatus.PASS
    assert m_ok["A02"].status == TestStatus.PASS
    assert m_ok["A03"].status == TestStatus.PASS
    assert m_ok["A12"].status == TestStatus.PASS
    assert res_ok["manifest"].weights_mutated is False

    # Disconnected mechanism -> A02 & A03 FAIL
    disc = build_disconnected_mechanism_adapter()
    res_disc = execute_gauntlet_run(disc, budget=b_std, out_dir=tmp_path / "disc_mech", requested_tests=("A01", "A02", "A03"))
    m_disc = {r.test_id: r for r in res_disc["results"]}
    assert m_disc["A02"].status == TestStatus.FAIL
    assert m_disc["A03"].status == TestStatus.FAIL
    assert res_disc["diagnostics"]["epistemic_summary"]["confirmed_defects"] >= 1

    # Disconnected graft -> A11 FAILS while healthy D-GRAFT+ passes A11 with zero-init note
    healthy_graft = X7ModelAdapter(build_gauntlet_model("D-GRAFT+", "tiny", seed=7), architecture_id="D-GRAFT+", is_fixture=True)
    res_hg = execute_gauntlet_run(healthy_graft, budget=b_std, out_dir=tmp_path / "healthy_graft", requested_tests=("A01", "A11"))
    assert {r.test_id: r.status for r in res_hg["results"]}["A11"] == TestStatus.PASS

    bad_graft = build_disconnected_graft_adapter()
    res_bg = execute_gauntlet_run(bad_graft, budget=b_std, out_dir=tmp_path / "bad_graft", requested_tests=("A01", "A11"))
    assert {r.test_id: r.status for r in res_bg["results"]}["A11"] == TestStatus.FAIL

    # FP16 -1e9 overflow fixture -> A12 FAILS
    fp16_bad = build_fp16_overflow_adapter()
    res_fp16 = execute_gauntlet_run(fp16_bad, budget=b_std, out_dir=tmp_path / "fp16_bad", requested_tests=("A12",))
    assert res_fp16["results"][0].status == TestStatus.FAIL

    # Unsupported depth scaling on Base -> planner excludes with NOT_RUN_UNSUPPORTED (or runner reports it)
    base = X7ModelAdapter(build_gauntlet_model("Base", "tiny", seed=7), architecture_id="Base", is_fixture=True)
    res_a07 = execute_gauntlet_run(base, budget=b_std, out_dir=tmp_path / "a07_base", requested_tests=("A07",))
    excl = {e.test_id: e.reason_code for e in res_a07["plan"].excluded_tests}
    assert excl["A07"] == "NOT_RUN_UNSUPPORTED"


def test_algorithm_passes_x7_and_x7b_and_catches_broken_objectives_and_t3_nonmutation(tmp_path: Path) -> None:
    b_t1 = build_budget_spec("standard", max_tier=TestTier.T1)

    # Portable reference objectives and available branch objectives (X7/X7B) pass L01-L08
    objectives_to_test: list[tuple[str, object, str]] = [
        ("gauntlet_ce", compute_reference_objective_losses, "gauntlet-ce-v1"),
        ("gauntlet_act", compute_reference_objective_losses, "gauntlet-action-choice-v1"),
    ]
    try:
        x7_obj = importlib.import_module("experiments.x7.objectives")
        objectives_to_test.append(("x7_ce", x7_obj.compute_x7_objective_losses, "pure-ce"))
    except ImportError:
        pass
    try:
        x7b_math = importlib.import_module("experiments.x7b.math")
        objectives_to_test.append(("x7b_ce", x7b_math.compute_x7b_objective_losses, "pure-ce-x7b-v1"))
        objectives_to_test.append(("x7b_act", x7b_math.compute_x7b_objective_losses, "action-choice-x7b-v1"))
    except ImportError:
        pass

    for name, fn, obj_id in objectives_to_test:
        adp = ObjectiveAlgorithmAdapter(subject_id=name, objective_fn=fn, objective_name=obj_id)
        res = execute_gauntlet_run(
            adp,
            budget=b_t1,
            out_dir=tmp_path / name,
            requested_tests=("I01", "L01", "L02", "L03", "L04", "L05", "L06", "L08"),
        )
        for r in res["results"]:
            assert r.status == TestStatus.PASS, f"{name} failed {r.test_id}: {r.failure_reason}"

    # Broken objectives caught by L01, L03, L04, L05
    r_red = execute_gauntlet_run(build_broken_objective_adapter("wrong_reduction"), budget=b_t1, out_dir=tmp_path / "b_red", requested_tests=("L01",))
    assert r_red["results"][0].status == TestStatus.FAIL

    r_lbl = execute_gauntlet_run(build_broken_objective_adapter("label_insensitive"), budget=b_t1, out_dir=tmp_path / "b_lbl", requested_tests=("L03",))
    assert r_lbl["results"][0].status == TestStatus.FAIL

    r_eos = execute_gauntlet_run(build_broken_objective_adapter("eos_leak"), budget=b_t1, out_dir=tmp_path / "b_eos", requested_tests=("L04",))
    assert r_eos["results"][0].status == TestStatus.FAIL

    r_bel = execute_gauntlet_run(build_broken_objective_adapter("broken_bellman"), budget=b_t1, out_dir=tmp_path / "b_bel", requested_tests=("L05",))
    assert r_bel["results"][0].status == TestStatus.FAIL

    # T3 L09/L10 runs bounded clone adaptation without mutating original checkpoint weights
    b_t3 = build_budget_spec("deep", max_tier=TestTier.T3, max_updates=3)
    pref = X7ModelAdapter(build_gauntlet_model("P-Ref+", "tiny", seed=7), architecture_id="P-Ref+", is_fixture=True)
    res_t3 = execute_gauntlet_run(pref, budget=b_t3, out_dir=tmp_path / "t3_probe", requested_tests=("I01", "L09", "L10"))
    m_t3 = {r.test_id: r for r in res_t3["results"]}
    assert m_t3["L09"].status == TestStatus.OBSERVED
    assert m_t3["L10"].status == TestStatus.PASS
    assert m_t3["L10"].submetrics["original_checkpoint_untouched"] is True
    assert res_t3["manifest"].weights_mutated is False
