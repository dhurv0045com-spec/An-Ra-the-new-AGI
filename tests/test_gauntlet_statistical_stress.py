"""Numerical stress tests for statistical methods & G02 MAGNETO feedback protections."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from anra_v5.planthir.design import (
    bootstrap_paired_families,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)
from gauntlet.scoring.stats import (
    cluster_bootstrap_ci,
    cohens_h,
    compute_ece_and_brier,
    wilson_ci,
)
from gauntlet.v3.statistics import (
    crossed_seed_parent_bootstrap,
    paired_treatment_comparison,
)
from gauntlet.v4 import (
    StatisticalComputationError,
    VerdictStatus,
    replay_stage2_from_saved,
    run_single_tester,
    run_stage2_campaign,
)


def _ref_exact_mcnemar_p(b_only: int, t_only: int) -> float:
    d = b_only + t_only
    if d == 0:
        return 1.0
    k = min(b_only, t_only)
    num = sum(math.comb(d, i) for i in range(k + 1))
    return min(1.0, 2.0 * (num / (1 << d)))


@pytest.mark.parametrize(
    ("b_only", "t_only"),
    [
        (0, 0),
        (1, 0),
        (5, 5),
        (20, 40),
        (250, 262),  # d=512 (exact integer boundary)
        (500, 523),  # d=1023
        (512, 512),  # d=1024 (old OverflowError boundary, symmetric)
        (500, 524),  # d=1024 (old OverflowError boundary, asymmetric)
        (500, 525),  # d=1025
        (2048, 2048),  # d=4096 symmetric
        (2100, 1996),  # d=4096 asymmetric (significant)
        (0, 4096),  # d=4096 extreme underflow -> 0.0 cleanly
        (9800, 10200),  # d=20000
    ],
)
def test_exact_mcnemar_large_discordant_no_overflow(b_only: int, t_only: int) -> None:
    b = [True] * b_only + [False] * t_only + [True] * 10
    t = [False] * b_only + [True] * t_only + [True] * 10
    res = exact_mcnemar_test(b, t)
    p = float(res["p_value"])
    assert math.isfinite(p)
    assert 0.0 <= p <= 1.0
    assert res["discordant"] == b_only + t_only
    if b_only + t_only <= 1020:
        ref = _ref_exact_mcnemar_p(b_only, t_only)
        assert math.isclose(p, ref, rel_tol=1e-9, abs_tol=1e-12)
    if b_only == t_only:
        assert p == 1.0
    if b_only == 0 and t_only == 4096:
        assert p == 0.0


def test_exact_mcnemar_log_space_matches_exact_integer() -> None:
    # Directly verify log-space accuracy across asymmetric d in (513..900)
    for d, k in ((513, 230), (600, 275), (750, 340), (900, 420)):
        b = [True] * k + [False] * (d - k)
        t = [False] * k + [True] * (d - k)
        res = exact_mcnemar_test(b, t)
        assert res["computation_method"] == "exact_log_binomial"
        ref = _ref_exact_mcnemar_p(k, d - k)
        assert math.isclose(res["p_value"], ref, rel_tol=1e-9, abs_tol=1e-12)


def test_exact_mcnemar_monotonic_with_skew() -> None:
    d = 2048
    ps = []
    for skew in (0, 20, 40, 80, 160, 400):
        b_only = d // 2 + skew
        t_only = d // 2 - skew
        res = exact_mcnemar_test([True] * b_only + [False] * t_only, [False] * b_only + [True] * t_only)
        ps.append(res["p_value"])
    for earlier, later in itertools.pairwise(ps):
        assert later <= earlier + 1e-15


def test_all_other_statistical_methods_numerical_stress() -> None:
    # Holm-Bonferroni at large family size & boundaries
    pvals = [0.0, 1e-12, 0.001, 0.04, 0.5, 1.0] + [0.02 + 1e-4 * i for i in range(994)]
    hb = holm_bonferroni_adjust(pvals)
    assert hb["m"] == 1000
    assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in hb["adjusted_list"])
    with pytest.raises(ValueError):
        holm_bonferroni_adjust([float("nan")])
    with pytest.raises(ValueError):
        holm_bonferroni_adjust([0.1], alpha=0.0)

    # bootstrap_paired_families: huge finite magnitudes must not overflow hypot
    bp = bootstrap_paired_families([1e200] * 25, [1.0001e200 + i * 1e195 for i in range(25)], resamples=100)
    assert math.isfinite(bp["mean_delta"])
    with pytest.raises(ValueError):
        bootstrap_paired_families([0.1, 0.2], [0.2, 0.3], alpha=1.5)

    # wilson_ci across extremes
    assert wilson_ci(0, 0)["rate"] is None
    for k, n in ((0, 1), (1, 1), (0, 1_000_000), (500_000, 1_000_000), (1_000_000, 1_000_000)):
        w = wilson_ci(k, n)
        assert 0.0 <= w["ci_low"] <= w["rate"] <= w["ci_high"] <= 1.0

    # cluster_bootstrap_ci
    assert cluster_bootstrap_ci([])["mean"] is None
    cb = cluster_bootstrap_ci([0.2 + 0.005 * i for i in range(100)], n_resamples=200)
    assert math.isfinite(cb["ci_low"]) and math.isfinite(cb["ci_high"]) and cb["ci_low"] <= cb["ci_high"]

    # cohens_h symmetry & clamping
    assert math.isclose(cohens_h(0.8, 0.3), -cohens_h(0.3, 0.8), abs_tol=1e-12)
    assert math.isfinite(cohens_h(-0.5, 1.5))

    # compute_ece_and_brier
    assert compute_ece_and_brier([None, None], [True, False])["n_calibrated"] == 0
    perf = compute_ece_and_brier([1.0, 0.0] * 5000, [True, False] * 5000)
    assert perf["ece"] == 0.0 and perf["brier"] == 0.0
    worst = compute_ece_and_brier([1.0, 0.0] * 500, [False, True] * 500)
    assert worst["ece"] == 1.0 and worst["brier"] == 1.0
    with pytest.raises(ValueError):
        compute_ece_and_brier([float("nan")], [True])

    # v3 crossed bootstrap & paired_treatment_comparison at 4,096 discordant
    cx = crossed_seed_parent_bootstrap([[0.1, 0.2], [0.05, 0.15]], min_independent_seeds=3)
    assert cx["status"] == "SUPPRESSED_BELOW_MIN_SEEDS"
    pt = paired_treatment_comparison([True] * 2100 + [False] * 1996, [False] * 2100 + [True] * 1996)
    assert math.isfinite(pt["exact_mcnemar"]["p_value"])


def test_g02_4096_discordant_and_error_receipt_classification(tmp_path: Path) -> None:
    ids = [f"ep_{i}" for i in range(4096)]
    base = {
        "model_id": "magneto_base",
        "role": "baseline",
        "seed": 42,
        "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3},
        "case_outcomes": {k: (i < 2500) for i, k in enumerate(ids)},
        "verdicts": [{"test_id": "C01", "stage": 1, "value": 0.61}],
    }
    cand_ok = {
        "model_id": "magneto_cand_ok",
        "role": "candidate",
        "seed": 42,
        "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3},
        "case_outcomes": {k: (i >= 2500 or i < 800) for i, k in enumerate(ids)},
        "verdicts": [{"test_id": "C01", "stage": 1, "value": 0.59}],
    }
    cand_bad = {
        "model_id": "magneto_cand_regress",
        "role": "candidate",
        "seed": 99,
        "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3},
        "case_outcomes": {k: False for k in ids},
        "verdicts": [{"test_id": "C01", "stage": 1, "value": 0.0}],
    }

    # 1. Stage 2 with 4,096 cases succeeds cleanly, writes incremental JSONL & replay inputs
    s2 = run_stage2_campaign([base, cand_ok], out_dir=tmp_path / "s2_ok")
    g02 = next(v for v in s2["verdicts"] if v["test_id"] == "G02")
    assert g02["status"] == VerdictStatus.PASS.value
    assert g02["submetrics"]["completed_comparisons"][0]["computation_method"] == "exact_log_binomial"
    comp_lines = [json.loads(ln) for ln in (tmp_path / "s2_ok" / "STAGE2_COMPARISONS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(comp_lines) == 1
    assert comp_lines[0]["comparison_id"] == "magneto_base__vs__magneto_cand_ok"
    assert (tmp_path / "s2_ok" / "STAGE2_REPLAY_INPUTS.json").is_file()

    # 2. Independent Stage 2 replay from saved predictions reproduces result without retraining
    s2_replay = replay_stage2_from_saved(tmp_path / "s2_ok", out_dir=tmp_path / "s2_replay")
    g02_r = next(v for v in s2_replay["verdicts"] if v["test_id"] == "G02")
    assert g02_r["status"] == g02["status"]
    assert g02_r["value"] == g02["value"]
    assert g02_r["submetrics"]["completed_comparisons"] == g02["submetrics"]["completed_comparisons"]

    # 3. Partial crash: comparison 1 succeeds & is persisted; comparison 2 throws OverflowError.
    #    Must preserve comparison 1, include full error receipt context, never silently skip,
    #    and NOT blame batch size or the model.
    call_count = {"n": 0}
    real_mc = exact_mcnemar_test

    def _boom_on_second(b_seq, t_seq):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OverflowError("simulated int too large to convert to float")
        return real_mc(b_seq, t_seq)

    with patch("gauntlet.v4.testers.exact_mcnemar_test", side_effect=_boom_on_second):
        s2_partial = run_stage2_campaign([base, cand_ok, cand_bad], out_dir=tmp_path / "s2_partial")

    g02_p = next(v for v in s2_partial["verdicts"] if v["test_id"] == "G02")
    assert g02_p["status"] == VerdictStatus.ADAPTER_ERROR.value
    rc = g02_p["root_cause"]
    assert rc["code"] == "STATISTICAL_COMPUTATION_ERROR"
    assert rc["error_class"] == "STATISTICAL_IMPLEMENTATION_FAILURE"
    assert rc["subsystem"] == "statistics"
    assert "do NOT reduce batch size" in rc["next_action"]
    ctx_info = rc["context"]
    assert ctx_info["arm_ids"] == ["magneto_base", "magneto_cand_regress"]
    assert ctx_info["baseline_arm_id"] == "magneto_base"
    assert ctx_info["candidate_arm_id"] == "magneto_cand_regress"
    assert ctx_info["seed"] == 99
    assert ctx_info["comparison_id"] == "magneto_base__vs__magneto_cand_regress"
    assert ctx_info["sample_count"] == 4096
    assert ctx_info["discordant_count"] == 2500
    assert len(g02_p["submetrics"]["completed_comparisons"]) == 1
    assert len(g02_p["submetrics"]["failed_comparisons"]) == 1

    # Incremental JSONL preserved BOTH the completed comparison AND the failed comparison record
    partial_lines = [json.loads(ln) for ln in (tmp_path / "s2_partial" / "STAGE2_COMPARISONS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(partial_lines) == 2
    assert partial_lines[0]["status"] == "COMPUTED"
    assert partial_lines[1]["status"] == VerdictStatus.ADAPTER_ERROR.value
    assert partial_lines[1]["comparison_id"] == "magneto_base__vs__magneto_cand_regress"

    # 4. Direct runner isolation classifies StatisticalComputationError, ArithmeticError, and OOM distinctly
    with patch("gauntlet.v4.testers.exact_mcnemar_test", side_effect=StatisticalComputationError("TEST_STAT", "bad stat")):
        v_stat = run_single_tester("G02", arm_reports=[base, cand_ok])
    assert v_stat.status == VerdictStatus.ADAPTER_ERROR
    assert v_stat.root_cause["error_class"] == "STATISTICAL_IMPLEMENTATION_FAILURE"
    assert "do NOT reduce batch size" in v_stat.root_cause["next_action"]

    from gauntlet.v4.runner import LiveEvalContext, _execute_tester_isolated
    from gauntlet.v4.testers import TESTERS_BY_ID

    g02_spec, _ = TESTERS_BY_ID["G02"]
    v_arith = _execute_tester_isolated(g02_spec, lambda s, c: (_ for _ in ()).throw(OverflowError("boom")), LiveEvalContext())
    assert v_arith.status == VerdictStatus.ADAPTER_ERROR
    assert v_arith.root_cause["code"] == "STATISTICAL_COMPUTATION_ERROR"
    assert v_arith.root_cause["error_class"] == "STATISTICAL_IMPLEMENTATION_FAILURE"
    assert "do NOT reduce batch size" in v_arith.root_cause["next_action"]

    v_oom = _execute_tester_isolated(g02_spec, lambda s, c: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")), LiveEvalContext())
    assert v_oom.root_cause["code"] == "CUDA_OOM"
    assert v_oom.root_cause["error_class"] == "GPU_MEMORY_FAILURE"
    assert "Reduce batch size" in v_oom.root_cause["next_action"]

    v_gen = _execute_tester_isolated(g02_spec, lambda s, c: (_ for _ in ()).throw(KeyError("missing_key")), LiveEvalContext())
    assert v_gen.root_cause["code"] == "TESTER_RUNTIME_EXCEPTION"
    assert v_gen.root_cause["error_class"] == "RUNTIME_EXECUTION_FAILURE"
    assert "NOT a CUDA OOM" in v_gen.root_cause["next_action"]
