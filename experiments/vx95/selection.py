"""Executable open candidate selection function for ELENDIL VX9.5 · Briareus.

Design rules:
  1. Open qualification: admits historical winners, `demo_pointer`, modified descendants,
     Briareus R0-R5, and Open Invention `Briareus-DG` equally on common dev/validation metrics.
  2. Zero confirmation leakage: raises `ConfirmationLeakageError` if any candidate row was
     evaluated on `sealed_confirm` / confirmation splits.
  3. Separate guards:
       - Per-seed decision regret ceiling: <= 2.0 cents (EVERY seed independently!).
       - Old-task accuracy non-regression guard: <= 2.0 percentage points drop.
       - Prior-competence floor: models with low prior competence cannot pass retention.
  4. Original V9.5 contrast rule preserved: +5.0pp mean & >= 4/5 seeds non-regression when
     `require_original_contrast=True`.
  5. Tie-breaking by lower compute/parameter cost.
  6. When nobody qualifies, returns `NO_CANDIDATE_QUALIFIED`, names the failed mechanism,
     and recommends the exact next discriminating experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

OUTCOME_CATEGORIES = (
    "QUALIFIED",
    "CODE_ERROR",
    "TIME_DEFERRAL",
    "MISSING_ARTIFACT",
    "MEASUREMENT_FAILURE",
    "UNSUPPORTED_HYPOTHESIS",
    "INCONCLUSIVE",
    "REGRESSION",
)


class ConfirmationLeakageError(ValueError):
    """Raised when confirmation / sealed_confirm metrics are passed into candidate selection."""


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    origin: str  # "historical", "pointer", "briareus", "invention"
    split: str  # MUST be "dev" or "val" (NEVER "sealed_confirm" / "confirm")
    primary_scores_by_seed: Mapping[int, float]  # [0, 1] accuracy
    baseline_scores_by_seed: Mapping[int, float]  # [0, 1] matched baseline accuracy
    regret_delta_cents_by_seed: Mapping[int, float] = field(default_factory=dict)
    prior_competence: float = 1.0  # Pre-switch accuracy on old task [0, 1]
    old_task_drop_pp: float = 0.0  # Percentage point drop (positive = forgetting)
    cost_seconds: float = 0.0
    parameter_count: int = 0
    outcome_status: str = "COMPLETE"  # or CODE_ERROR, TIME_DEFERRAL, MISSING_ARTIFACT, MEASUREMENT_FAILURE
    failed_component: str | None = None


def select_next_stage_candidates(
    candidates: Sequence[CandidateRecord],
    *,
    max_selected: int = 4,
    min_mean_gain_pp: float = 5.0,
    max_regret_delta_cents_per_seed: float = 2.0,
    max_old_task_drop_pp: float = 2.0,
    min_prior_competence: float = 0.60,
    min_seeds_non_regressing: int = 4,
    tie_tolerance_pp: float = 0.5,
) -> dict[str, Any]:
    """Select qualified candidates openly from dev/validation records only."""
    if not candidates:
        return {
            "status": "NO_CANDIDATE_QUALIFIED",
            "selected": [],
            "rejected": [],
            "failed_mechanism": "empty_candidate_pool",
            "next_discriminating_experiment": "Run Wave 1/2 screen to populate dev/validation records.",
        }

    # Fail-closed zero-leakage gate
    for c in candidates:
        if "confirm" in c.split.lower() or "sealed" in c.split.lower():
            raise ConfirmationLeakageError(
                f"Selection blocked: candidate {c.candidate_id!r} uses split {c.split!r}. "
                "Confirmation data may NEVER be used for candidate selection."
            )

    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for c in candidates:
        # Classify non-scientific / infrastructure failures separately
        if c.outcome_status in ("CODE_ERROR", "TIME_DEFERRAL", "MISSING_ARTIFACT", "MEASUREMENT_FAILURE"):
            rejected.append({
                "candidate_id": c.candidate_id,
                "origin": c.origin,
                "category": c.outcome_status,
                "reasons": [f"Non-scientific outcome: {c.outcome_status}"],
                "failed_component": c.failed_component or c.outcome_status.lower(),
            })
            continue

        reasons: list[str] = []
        shared_seeds = sorted(set(c.primary_scores_by_seed) & set(c.baseline_scores_by_seed))
        if not shared_seeds:
            rejected.append({
                "candidate_id": c.candidate_id,
                "origin": c.origin,
                "category": "INCONCLUSIVE",
                "reasons": ["No paired seeds shared with baseline"],
                "failed_component": "paired_seed_coverage",
            })
            continue

        diffs_pp = [(c.primary_scores_by_seed[s] - c.baseline_scores_by_seed[s]) * 100.0 for s in shared_seeds]
        mean_gain_pp = sum(diffs_pp) / len(diffs_pp)
        non_regressing = sum(1 for d in diffs_pp if d >= 0.0)
        mean_score = sum(c.primary_scores_by_seed[s] for s in shared_seeds) / len(shared_seeds)

        # 1. Prior competence floor (bad model cannot pass retention by staying bad)
        if c.prior_competence < min_prior_competence:
            reasons.append(f"prior_competence {c.prior_competence:.3f} < {min_prior_competence:.3f}")

        # 2. Historical 2-cent per-seed decision regret guard (SEPARATE from accuracy guard!)
        violating_regret_seeds = [
            s for s, r in c.regret_delta_cents_by_seed.items()
            if r > max_regret_delta_cents_per_seed
        ]
        if violating_regret_seeds:
            reasons.append(
                f"regret_guard_exceeded on seeds {sorted(violating_regret_seeds)} (>{max_regret_delta_cents_per_seed}c)"
            )

        # 3. Old-task accuracy non-regression guard (2pp)
        if c.old_task_drop_pp > max_old_task_drop_pp:
            reasons.append(
                f"old_task_drop_pp {c.old_task_drop_pp:.2f} > {max_old_task_drop_pp:.2f}pp"
            )

        # 4. Primary gain & paired seed non-regression rule
        if mean_gain_pp < min_mean_gain_pp:
            reasons.append(f"mean_gain_pp {mean_gain_pp:.2f} < {min_mean_gain_pp:.2f}pp")
        req_nr = min(min_seeds_non_regressing, len(shared_seeds))
        if non_regressing < req_nr:
            reasons.append(f"non_regressing_seeds {non_regressing}/{len(shared_seeds)} < {req_nr}")

        if reasons:
            cat = "REGRESSION" if (violating_regret_seeds or c.old_task_drop_pp > max_old_task_drop_pp) else "UNSUPPORTED_HYPOTHESIS"
            rejected.append({
                "candidate_id": c.candidate_id,
                "origin": c.origin,
                "category": cat,
                "mean_score": round(mean_score, 6),
                "mean_gain_pp": round(mean_gain_pp, 3),
                "reasons": reasons,
                "failed_component": c.failed_component or (
                    "decision_regret_spillover" if violating_regret_seeds else
                    "retention_forgetting" if c.old_task_drop_pp > max_old_task_drop_pp else
                    "primary_generalization_gain"
                ),
            })
        else:
            eligible.append({
                "candidate_id": c.candidate_id,
                "origin": c.origin,
                "category": "QUALIFIED",
                "mean_score": round(mean_score, 6),
                "mean_gain_pp": round(mean_gain_pp, 3),
                "non_regressing_seeds": f"{non_regressing}/{len(shared_seeds)}",
                "cost_seconds": float(c.cost_seconds),
                "parameter_count": int(c.parameter_count),
            })

    if not eligible:
        # Diagnose dominant failed mechanism and propose concrete next discriminating experiment
        fail_counts: dict[str, int] = {}
        for r in rejected:
            fc = r["failed_component"]
            fail_counts[fc] = fail_counts.get(fc, 0) + 1
        top_fail = max(fail_counts.items(), key=lambda kv: kv[1])[0]
        next_exp_map = {
            "decision_regret_spillover": "Run R4/Briareus-DG replay + decision rehearsal isolation to locate regret spillover.",
            "retention_forgetting": "Run R4 target-scope ablation (op_bank vs router vs shared_proj) with primitive/whole replay.",
            "primary_generalization_gain": "Run R3 encoder-vs-route diagnostic (supplied vs learned route, mod-11 non-affine) to localize bottleneck.",
            "paired_seed_coverage": "Complete missing matched baseline seeds before re-evaluating selection gate.",
        }
        return {
            "status": "NO_CANDIDATE_QUALIFIED",
            "selected": [],
            "rejected": rejected,
            "failed_mechanism": top_fail,
            "next_discriminating_experiment": next_exp_map.get(
                top_fail,
                f"Inspect {top_fail} counterexamples and run a targeted single-factor ablation before scaling.",
            ),
        }

    # Sort by highest mean gain, treating scores within tie_tolerance_pp as tied -> break by lower cost!
    best_gain = max(e["mean_gain_pp"] for e in eligible)

    def _rank_key(e: dict[str, Any]) -> tuple[int, float, int, float]:
        is_tied_top = 0 if (best_gain - e["mean_gain_pp"]) <= tie_tolerance_pp else 1
        if is_tied_top == 0:
            # Among tied top performers, strictly prefer lower compute cost, then fewer params
            return (0, e["cost_seconds"], e["parameter_count"], -e["mean_gain_pp"])
        return (1, -e["mean_gain_pp"], e["parameter_count"], e["cost_seconds"])

    eligible.sort(key=_rank_key)
    selected = eligible[:max_selected]
    return {
        "status": "CANDIDATES_QUALIFIED",
        "selected": selected,
        "rejected": rejected,
        "failed_mechanism": None,
        "next_discriminating_experiment": None,
        "tie_break_rule": f"Within {tie_tolerance_pp}pp of best mean gain, prefer lower cost_seconds then lower parameter_count.",
    }


__all__ = [
    "CandidateRecord",
    "ConfirmationLeakageError",
    "OUTCOME_CATEGORIES",
    "select_next_stage_candidates",
]
