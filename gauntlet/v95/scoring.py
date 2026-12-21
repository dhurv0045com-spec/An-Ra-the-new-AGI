"""Per-scenario & per-track scorer, 2-cent per-seed guard, clustered stats, and causal diagnostics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from gauntlet.scoring.stats import (
    compute_ece_and_brier,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)
from gauntlet.v95.adapters import V95Prediction
from gauntlet.v95.schema import (
    CanonicalCase,
    CaseStatus,
    ExpectedCaseManifest,
    PredeclaredLimits,
)


def _first_failure_and_transitions(gold_trace: Sequence[str], pred_trace: Sequence[str]) -> tuple[int | None, int, int]:
    """Return (first_failure_step_0based_or_None, cond_hits, cond_attempts)."""
    if not gold_trace:
        return None, 0, 0
    if not pred_trace:
        return 0, 0, 1
    first_fail: int | None = None
    cond_hits = 0
    cond_attempts = 0
    for idx, g_tok in enumerate(gold_trace):
        p_tok = pred_trace[idx] if idx < len(pred_trace) else None
        if first_fail is None:
            cond_attempts += 1
            if p_tok == g_tok:
                cond_hits += 1
            else:
                first_fail = idx
    if first_fail is None and len(pred_trace) != len(gold_trace):
        first_fail = len(gold_trace)
    return first_fail, cond_hits, cond_attempts


def _decision_regret_cents(case: CanonicalCase, pred_answer: str | None) -> float | None:
    qv = case.metadata.get("q_values")
    if not isinstance(qv, Mapping) or not qv:
        return None
    best_u = max(float(v) for v in qv.values())
    if pred_answer in qv:
        chosen_u = float(qv[pred_answer])
    else:
        chosen_u = min(float(v) for v in qv.values()) - 100.0
    return max(0.0, best_u - chosen_u)


def check_two_cent_per_seed_guard(
    baseline_regrets_by_seed: Mapping[int, float],
    candidate_regrets_by_seed: Mapping[int, float],
    *,
    max_increase_cents: float = 2.0,
) -> dict[str, Any]:
    """Enforce the historical V9.4 two-cent per-seed regret guard on every shared seed independently."""
    shared = sorted(set(baseline_regrets_by_seed) & set(candidate_regrets_by_seed))
    if not shared:
        return {"status": "NOT_EVALUATED", "passed": False, "reason": "No shared seeds for 2-cent guard.", "per_seed": {}}
    per_seed: dict[str, dict[str, Any]] = {}
    violations: list[int] = []
    for s in shared:
        delta = float(candidate_regrets_by_seed[s]) - float(baseline_regrets_by_seed[s])
        ok = delta <= float(max_increase_cents) + 1e-12
        if not ok:
            violations.append(s)
        per_seed[str(s)] = {
            "baseline_regret_cents": round(float(baseline_regrets_by_seed[s]), 4),
            "candidate_regret_cents": round(float(candidate_regrets_by_seed[s]), 4),
            "delta_cents": round(delta, 4),
            "passed": ok,
        }
    return {
        "status": "PASS" if not violations else "FAIL",
        "passed": len(violations) == 0,
        "max_increase_cents": float(max_increase_cents),
        "violating_seeds": violations,
        "mean_delta_cents": round(sum(per_seed[str(s)]["delta_cents"] for s in shared) / len(shared), 4),
        "per_seed": per_seed,
    }


def _explain_verdict(
    *,
    scenario: str,
    status: str,
    first_fail_counts: Mapping[str, int],
    regret_mean: float | None,
    has_controlled_sham: bool,
    missing_count: int = 0,
    duplicate_count: int = 0,
) -> dict[str, Any]:
    """Attach symptom, possible cause, rival explanation, and cheapest discriminating test."""
    if status == CaseStatus.PASS.value:
        return {
            "observed_symptom": f"{scenario} met predeclared threshold.",
            "evidence_for_cause": "Passed all scored cases without adapter errors.",
            "rival_explanation": "Finite benchmark coverage may miss rarer edge cases.",
            "cheapest_discriminating_test": "Re-score on sealed_confirm panel with matched compute.",
            "causal_claim_allowed": bool(has_controlled_sham),
        }
    if status in (CaseStatus.ADAPTER_ERROR.value, CaseStatus.UNSUPPORTED.value):
        return {
            "observed_symptom": f"{scenario} ended in {status} (not a model capability score).",
            "evidence_for_cause": "Adapter contract, device, schema, or unsupported track/intervention.",
            "rival_explanation": "Model capability itself remains unmeasured on this scenario.",
            "cheapest_discriminating_test": "Fix adapter contract and re-run verify_adapter_contract before judging.",
            "causal_claim_allowed": False,
        }
    if duplicate_count > 0 or missing_count > 0:
        return {
            "observed_symptom": f"{scenario} has incomplete/duplicate prediction coverage (missing={missing_count}, duplicates={duplicate_count}).",
            "evidence_for_cause": "Evaluation bundle omitted expected case IDs or recorded duplicate predictions.",
            "rival_explanation": "Resume/cache collision or interrupted worker export.",
            "cheapest_discriminating_test": "Rebuild RAW_PREDICTIONS.json from scratch and check ExpectedCaseManifest coverage.",
            "causal_claim_allowed": False,
        }
    if first_fail_counts.get("0", 0) > 0:
        return {
            "observed_symptom": f"{scenario} failed at step 0 ({first_fail_counts['0']} cases — prefix/initial-state collapse).",
            "evidence_for_cause": "First predicted token already diverged (analogous to BILLION off-length failure).",
            "rival_explanation": "Changed position encoding, instruction count, or rendering shift may confound depth.",
            "cheapest_discriminating_test": "Run delimiter/padding invariance variant at fixed depth before changing architecture.",
            "causal_claim_allowed": bool(has_controlled_sham),
        }
    if regret_mean is not None and regret_mean > 2.0:
        return {
            "observed_symptom": f"{scenario} incurred mean regret {regret_mean:.2f}c (> 2.0c guard).",
            "evidence_for_cause": "Threshold-flip calibration or abstention/query tradeoff drifted.",
            "rival_explanation": "Prior shift or fee-scale sensitivity under unseen stakes.",
            "cheapest_discriminating_test": "Inspect per-seed regret deltas on matched low_fee/high_fee pairs.",
            "causal_claim_allowed": bool(has_controlled_sham),
        }
    return {
        "observed_symptom": f"{scenario} failed accuracy/family threshold.",
        "evidence_for_cause": "Multi-step error accumulation or incomplete rule binding.",
        "rival_explanation": "Optimization budget, representation mismatch, or shortcut reliance.",
        "cheapest_discriminating_test": "Run controlled single-variable intervention with a norm-matched sham.",
        "causal_claim_allowed": bool(has_controlled_sham),
    }


def score_v95_predictions(
    cases: Sequence[CanonicalCase],
    predictions: Sequence[V95Prediction],
    *,
    expected_manifest: ExpectedCaseManifest | None = None,
    limits: PredeclaredLimits | None = None,
    seed_range: str = "single",
    gpu_seconds: float | None = None,
    old_skill_before: Mapping[str, float] | None = None,
    old_skill_after: Mapping[str, float] | None = None,
    has_controlled_sham: bool = False,
) -> dict[str, Any]:
    """Score V9.5 predictions strictly per scenario and per track — NEVER averages incompatible tasks."""
    lim = limits or PredeclaredLimits()
    pred_by_id: dict[str, V95Prediction] = {}
    dup_preds: list[str] = []
    for p in predictions:
        if p.case_id in pred_by_id:
            dup_preds.append(p.case_id)
        pred_by_id[p.case_id] = p

    manifest_check = (
        expected_manifest.check_coverage([p.case_id for p in predictions])
        if expected_manifest is not None
        else {"ok": not dup_preds, "missing": [], "extra": [], "duplicates": dup_preds}
    )

    by_scenario: dict[tuple[str, str], list[CanonicalCase]] = {}
    for c in cases:
        by_scenario.setdefault((c.track.value, c.family), []).append(c)

    scenario_rows: list[dict[str, Any]] = []
    track_summaries: dict[str, dict[str, Any]] = {}
    parent_outcomes: dict[str, bool] = {}

    for (track_s, fam), sc_cases in sorted(by_scenario.items()):
        correct = 0
        failed = 0
        invalid = 0
        missing = 0
        unsupported = 0
        exact_trace_ok = 0
        trace_den = 0
        cond_hits = 0
        cond_att = 0
        first_fail_counter: Counter[str] = Counter()
        regrets: list[float] = []
        confs: list[float | None] = []
        outcomes: list[bool] = []
        fail_case_ids: list[str] = []
        fam_parents: dict[str, list[bool]] = {}

        for c in sc_cases:
            p = pred_by_id.get(c.case_id)
            if p is None:
                missing += 1
                fail_case_ids.append(c.case_id)
                fam_parents.setdefault(c.parent_id, []).append(False)
                parent_outcomes[c.parent_id] = False
                continue
            if p.status == CaseStatus.UNSUPPORTED:
                unsupported += 1
                continue
            if p.status == CaseStatus.ADAPTER_ERROR:
                invalid += 1
                fail_case_ids.append(c.case_id)
                fam_parents.setdefault(c.parent_id, []).append(False)
                parent_outcomes[c.parent_id] = False
                continue

            ans_ok = (p.answer in c.allowed_answers) if c.allowed_answers else (p.answer == c.gold_answer)
            if ans_ok:
                correct += 1
                outcomes.append(True)
            else:
                failed += 1
                outcomes.append(False)
                fail_case_ids.append(c.case_id)
            confs.append(p.confidence)
            fam_parents.setdefault(c.parent_id, []).append(ans_ok)
            parent_outcomes[c.parent_id] = parent_outcomes.get(c.parent_id, True) and ans_ok

            if c.gold_trace:
                trace_den += 1
                ff, ch, ca = _first_failure_and_transitions(c.gold_trace, p.trace)
                cond_hits += ch
                cond_att += ca
                if ff is None:
                    exact_trace_ok += 1
                else:
                    first_fail_counter[str(ff)] += 1

            reg = _decision_regret_cents(c, p.answer)
            if reg is not None:
                regrets.append(reg)

        tot = len(sc_cases)
        scored_n = correct + failed
        complete_fam_tot = len(fam_parents)
        complete_fam_hits = sum(1 for grp in fam_parents.values() if grp and all(grp))
        comp_acc = (complete_fam_hits / complete_fam_tot) if (complete_fam_tot and scored_n > 0) else None
        final_acc = (correct / scored_n) if scored_n > 0 else None
        trace_acc = (exact_trace_ok / trace_den) if (trace_den > 0 and scored_n > 0) else None
        cond_acc = (cond_hits / cond_att) if cond_att > 0 else None
        reg_mean = (sum(regrets) / len(regrets)) if regrets else None
        cal = compute_ece_and_brier(confs, outcomes) if (outcomes and any(x is not None for x in confs)) else {"ece": None, "brier": None}

        sc_dups = sum(1 for c in sc_cases if c.case_id in manifest_check.get("duplicates", ()))
        if invalid > 0:
            status = CaseStatus.ADAPTER_ERROR.value
            elig = "BLOCKED_ADAPTER_ERROR"
        elif sc_dups > 0:
            status = CaseStatus.ADAPTER_ERROR.value
            elig = "DUPLICATE_PREDICTIONS"
        elif unsupported == tot:
            status = CaseStatus.UNSUPPORTED.value
            elig = "UNSUPPORTED_CAPABILITY"
        elif missing > 0:
            status = CaseStatus.FAIL.value
            elig = "INCOMPLETE_COVERAGE"
        elif unsupported > 0:
            ok_acc = (comp_acc is not None and comp_acc >= lim.min_complete_family_acc)
            ok_reg = (reg_mean is None or reg_mean <= lim.max_old_decision_regret_increase_cents)
            status = CaseStatus.PASS.value if (ok_acc and ok_reg) else CaseStatus.FAIL.value
            elig = "PARTIAL_UNSUPPORTED"
        else:
            ok_acc = (comp_acc is not None and comp_acc >= lim.min_complete_family_acc)
            ok_reg = (reg_mean is None or reg_mean <= lim.max_old_decision_regret_increase_cents)
            status = CaseStatus.PASS.value if (ok_acc and ok_reg) else CaseStatus.FAIL.value
            elig = "ELIGIBLE"

        diag = _explain_verdict(
            scenario=f"{track_s}/{fam}",
            status=status,
            first_fail_counts=first_fail_counter,
            regret_mean=reg_mean,
            has_controlled_sham=has_controlled_sham,
            missing_count=missing,
            duplicate_count=sc_dups,
        )

        row = {
            "track": track_s,
            "scenario": fam,
            "status": status,
            "eligibility": elig,
            "correct": correct,
            "total": tot,
            "failed": failed,
            "invalid": invalid,
            "missing": missing,
            "unsupported": unsupported,
            "seed_range": seed_range,
            "complete_family_accuracy": round(comp_acc, 4) if comp_acc is not None else None,
            "final_answer_accuracy": round(final_acc, 4) if final_acc is not None else None,
            "exact_trace_accuracy": round(trace_acc, 4) if trace_acc is not None else None,
            "conditional_transition_accuracy": round(cond_acc, 4) if cond_acc is not None else None,
            "first_failure_steps": dict(first_fail_counter),
            "decision_regret_cents": round(reg_mean, 4) if reg_mean is not None else None,
            "calibration": cal,
            "gpu_seconds": round(float(gpu_seconds), 4) if gpu_seconds is not None else None,
            "supporting_failing_case_ids": fail_case_ids[:10],
            "diagnostic": diag,
        }
        scenario_rows.append(row)

        ts = track_summaries.setdefault(
            track_s,
            {"correct": 0, "total": 0, "failed": 0, "invalid": 0, "missing": 0, "unsupported": 0, "scenarios": 0},
        )
        ts["correct"] += correct
        ts["total"] += tot
        ts["failed"] += failed
        ts["invalid"] += invalid
        ts["missing"] += missing
        ts["unsupported"] += unsupported
        ts["scenarios"] += 1

    # Weakest eligible family (never averages across tracks!)
    eligible_rows = [r for r in scenario_rows if r["eligibility"] == "ELIGIBLE" and r["complete_family_accuracy"] is not None]
    weakest = min(eligible_rows, key=lambda r: float(r["complete_family_accuracy"])) if eligible_rows else None

    retention: dict[str, dict[str, float]] = {}
    if old_skill_before and old_skill_after:
        for k in sorted(set(old_skill_before) & set(old_skill_after)):
            retention[k] = {
                "before": round(float(old_skill_before[k]), 4),
                "after": round(float(old_skill_after[k]), 4),
                "delta": round(float(old_skill_after[k]) - float(old_skill_before[k]), 4),
            }

    return {
        "schema": "gauntlet-v95-score-report-v1",
        "no_cross_task_average": True,
        "limits": lim.to_dict(),
        "manifest_coverage": manifest_check,
        "tracks": track_summaries,
        "scenarios": scenario_rows,
        "parent_joint_outcomes": parent_outcomes,
        "weakest_family": (
            {"track": weakest["track"], "scenario": weakest["scenario"], "complete_family_accuracy": weakest["complete_family_accuracy"]}
            if weakest is not None
            else None
        ),
        "old_skill_retention": retention,
        "gpu_seconds": round(float(gpu_seconds), 4) if gpu_seconds is not None else None,
    }


def compare_clustered_arms(
    baseline_parents: Mapping[str, bool],
    candidate_parents: Mapping[str, bool],
    *,
    alpha: float = 0.05,
    n_independent_seeds: int = 1,
    min_seeds_for_ci: int = 3,
    family_pvalues: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Paired parent-clustered comparison with exact McNemar, honest <3-seed CI suppression, and Holm-Bonferroni."""
    shared = sorted(set(baseline_parents) & set(candidate_parents))
    if not shared:
        return {"status": "INSUFFICIENT_EVIDENCE", "n_parents": 0}
    b_vec = [bool(baseline_parents[p]) for p in shared]
    c_vec = [bool(candidate_parents[p]) for p in shared]
    mc = exact_mcnemar_test(b_vec, c_vec)
    p_raw = float(mc["p_value"])
    fam = dict(family_pvalues or {"primary": p_raw})
    if "primary" not in fam:
        fam["primary"] = p_raw
    holm = holm_bonferroni_adjust(fam)
    delta = (sum(c_vec) - sum(b_vec)) / len(shared)
    return {
        "status": "COMPUTED",
        "experimental_unit": "parent_cluster",
        "n_parents": len(shared),
        "delta_parent_joint": round(delta, 4),
        "exact_mcnemar_p": round(p_raw, 6),
        "holm_adjusted_p": round(float(holm["adjusted_p_values"]["primary"]), 6),
        "significant_after_holm": float(holm["adjusted_p_values"]["primary"]) < alpha,
        "seed_ci_status": "SUPPRESSED_BELOW_MIN_SEEDS" if n_independent_seeds < min_seeds_for_ci else "ELIGIBLE_FOR_SEED_BOOTSTRAP",
    }


def build_worked_average_vs_guard_example() -> dict[str, Any]:
    """Concrete worked example where an impressive 92% average fails the mandatory 2-cent per-seed guard."""
    base_regrets = {101: 1.0, 102: 1.2, 103: 0.8}
    cand_regrets = {101: 0.9, 102: 4.7, 103: 0.7}  # seed 102 regressed by +3.5c (> 2.0c!)
    guard = check_two_cent_per_seed_guard(base_regrets, cand_regrets, max_increase_cents=2.0)
    return {
        "title": "Worked example: 92% overall average fails mandatory 2-cent per-seed guard",
        "headline_average_accuracy": 0.92,
        "mean_regret_delta_cents": guard["mean_delta_cents"],
        "two_cent_per_seed_guard": guard,
        "promotion_decision": "REJECT_GUARD_VIOLATED",
        "lesson": "Seed 102 regressed by +3.50c (> 2.00c limit), so the candidate MUST be rejected despite a 92% average and +1.10c mean regret delta.",
    }
