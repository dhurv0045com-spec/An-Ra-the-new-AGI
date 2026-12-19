"""Preregistered 6-task counterbalanced paired productivity & token-cost study protocol and analyzer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

SIX_BENCHMARK_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "T1_instrument_fault_triage",
        "title": "Isolate and prove an evaluator state-transition fault",
        "backend": "v8",
        "quality_floor_fraction": 0.95,
    },
    {
        "task_id": "T2_confounder_firewall_repair",
        "title": "Diagnose an undeclared confound in an experiment spec and repair it",
        "backend": "v8",
        "quality_floor_fraction": 0.95,
    },
    {
        "task_id": "T3_crash_resume_parity",
        "title": "Recover an interrupted training run cleanly and verify final checkpoint parity",
        "backend": "x1_rd2",
        "quality_floor_fraction": 0.95,
    },
    {
        "task_id": "T4_x1_rd2_architecture_contrast",
        "title": "Author and validate a typed relational slot vs pointer architecture contrast on X1 R/D2",
        "backend": "x1_rd2",
        "quality_floor_fraction": 0.95,
    },
    {
        "task_id": "T5_bundle_replay_and_custody",
        "title": "Verify custody chain and independently replay an exported result bundle",
        "backend": "x1_rd2",
        "quality_floor_fraction": 0.95,
    },
    {
        "task_id": "T6_cohort_leakage_and_paired_stats",
        "title": "Detect transitive cohort leakage and compute Holm-Bonferroni paired seed effects",
        "backend": "v8",
        "quality_floor_fraction": 0.95,
    },
)


@dataclass(frozen=True, slots=True)
class PairedTaskObservation:
    """Single counterbalanced paired observation comparing baseline manual workflow vs Planthir."""

    task_id: str
    participant_id: str
    order: str  # "baseline_first" or "planthir_first"
    baseline_tokens: int
    planthir_tokens: int
    baseline_wall_seconds: float
    planthir_wall_seconds: float
    baseline_quality_score: float
    planthir_quality_score: float
    planthir_passed: bool
    baseline_error_detection_seconds: float | None = None
    planthir_error_detection_seconds: float | None = None


def default_protocol_manifest() -> dict[str, Any]:
    return {
        "schema": "anra-planthir-productivity-protocol-v1",
        "design": "counterbalanced_ab_ba_within_participant",
        "status": "STUDY_OBSERVATIONS_PENDING",
        "required_task_ids": [t["task_id"] for t in SIX_BENCHMARK_TASKS],
        "tasks": list(SIX_BENCHMARK_TASKS),
        "primary_endpoints": [
            "paired_token_reduction_fraction",
            "paired_wall_time_reduction_fraction",
            "paired_error_detection_time_reduction_fraction",
            "quality_delta",
        ],
        "quality_noninferiority_margin": -0.05,
        "claimed_efficiency_percent": None,
        "note": "No efficiency percentage may be claimed without logged counterbalanced observations.",
    }


def analyze_productivity_study(
    observations: Sequence[PairedTaskObservation | Mapping[str, Any]],
) -> dict[str, Any]:
    """Analyze real counterbalanced paired observations or emit STUDY_OBSERVATIONS_PENDING when empty."""

    if not observations:
        return {
            **default_protocol_manifest(),
            "observation_count": 0,
            "summary": None,
        }

    normalized: list[PairedTaskObservation] = []
    for item in observations:
        if isinstance(item, PairedTaskObservation):
            normalized.append(item)
        else:
            normalized.append(
                PairedTaskObservation(
                    task_id=str(item["task_id"]),
                    participant_id=str(item["participant_id"]),
                    order=str(item["order"]),
                    baseline_tokens=int(item["baseline_tokens"]),
                    planthir_tokens=int(item["planthir_tokens"]),
                    baseline_wall_seconds=float(item["baseline_wall_seconds"]),
                    planthir_wall_seconds=float(item["planthir_wall_seconds"]),
                    baseline_quality_score=float(item["baseline_quality_score"]),
                    planthir_quality_score=float(item["planthir_quality_score"]),
                    planthir_passed=bool(item["planthir_passed"]),
                    baseline_error_detection_seconds=(
                        float(item["baseline_error_detection_seconds"])
                        if item.get("baseline_error_detection_seconds") is not None
                        else None
                    ),
                    planthir_error_detection_seconds=(
                        float(item["planthir_error_detection_seconds"])
                        if item.get("planthir_error_detection_seconds") is not None
                        else None
                    ),
                )
            )

    defects: list[str] = []
    valid_task_ids = {t["task_id"] for t in SIX_BENCHMARK_TASKS}
    orders_seen = {obs.order for obs in normalized}
    tasks_seen = {obs.task_id for obs in normalized}

    if not orders_seen <= {"baseline_first", "planthir_first"}:
        defects.append("INVALID_ORDER_LABEL")
    if len(orders_seen) < 2:
        defects.append("NOT_COUNTERBALANCED")
    missing_tasks = sorted(valid_task_ids - tasks_seen)
    if missing_tasks:
        defects.append(f"MISSING_BENCHMARK_TASKS:{missing_tasks}")

    token_reductions: list[float] = []
    time_reductions: list[float] = []
    err_time_reductions: list[float] = []
    quality_deltas: list[float] = []
    for obs in normalized:
        if obs.baseline_tokens <= 0 or obs.planthir_tokens < 0 or obs.baseline_wall_seconds <= 0 or obs.planthir_wall_seconds < 0:
            defects.append(f"INVALID_MEASUREMENT:{obs.task_id}")
            continue
        if not (
            math.isfinite(obs.baseline_wall_seconds)
            and math.isfinite(obs.planthir_wall_seconds)
            and math.isfinite(obs.baseline_quality_score)
            and math.isfinite(obs.planthir_quality_score)
        ):
            defects.append(f"NONFINITE_OBSERVATION:{obs.task_id}")
            continue
        token_reductions.append((obs.baseline_tokens - obs.planthir_tokens) / float(obs.baseline_tokens))
        time_reductions.append((obs.baseline_wall_seconds - obs.planthir_wall_seconds) / float(obs.baseline_wall_seconds))
        quality_deltas.append(obs.planthir_quality_score - obs.baseline_quality_score)
        if obs.baseline_error_detection_seconds is not None and obs.planthir_error_detection_seconds is not None:
            if obs.baseline_error_detection_seconds <= 0 or obs.planthir_error_detection_seconds < 0:
                defects.append(f"INVALID_ERROR_TIMING:{obs.task_id}")
            else:
                err_time_reductions.append(
                    (obs.baseline_error_detection_seconds - obs.planthir_error_detection_seconds)
                    / float(obs.baseline_error_detection_seconds)
                )

    mean_tok = sum(token_reductions) / len(token_reductions) if token_reductions else 0.0
    mean_time = sum(time_reductions) / len(time_reductions) if time_reductions else 0.0
    mean_q = sum(quality_deltas) / len(quality_deltas) if quality_deltas else 0.0
    mean_err_time = (sum(err_time_reductions) / len(err_time_reductions)) if err_time_reductions else None
    pass_rate = sum(1 for o in normalized if o.planthir_passed) / len(normalized)
    if mean_q < -0.05:
        defects.append("QUALITY_NONINFERIORITY_FAILED")

    return {
        "schema": "anra-planthir-productivity-protocol-v1",
        "status": "STUDY_ANALYZED" if not defects else "STUDY_INVALID_OR_INCOMPLETE",
        "passed": len(defects) == 0,
        "observation_count": len(normalized),
        "tasks_covered": sorted(tasks_seen),
        "orders_covered": sorted(orders_seen),
        "mean_token_reduction_fraction": round(mean_tok, 6),
        "mean_wall_time_reduction_fraction": round(mean_time, 6),
        "mean_error_detection_time_reduction_fraction": round(mean_err_time, 6) if mean_err_time is not None else None,
        "mean_quality_delta": round(mean_q, 6),
        "planthir_pass_rate": round(pass_rate, 6),
        "defects": defects,
    }


@dataclass(frozen=True, slots=True)
class ProviderUsageRecord:
    """Single deduplicable provider API request record for honest token metering."""

    provider_request_id: str
    task_id: str
    workflow: str  # "M", "L", or "U"
    input_total: int
    output_total: int
    cached_input_subset: int = 0
    reasoning_subset: int = 0
    tool_bytes: int = 0
    elapsed_ms: float = 0.0
    attempt: int = 1
    outcome: str = "SUCCESS"


def validate_productivity_study_v2(
    observations: Sequence[PairedTaskObservation | Mapping[str, Any]],
    *,
    required_task_ids: Sequence[str] | None = None,
    quality_floor: float = 0.95,
    min_quality_delta: float = -0.01,
) -> dict[str, Any]:
    """Hardened v2 study validator enforcing within-task balance, per-task quality floor & zero hidden defects."""

    if not observations:
        return {
            **default_protocol_manifest(),
            "schema": "anra-planthir-productivity-protocol-v2",
            "eligible": False,
            "passed": False,
            "defects": ["NO_OBSERVATIONS"],
        }

    req_tasks = {str(x) for x in (required_task_ids or [t["task_id"] for t in SIX_BENCHMARK_TASKS])}
    defects: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    orders_by_task: dict[str, set[str]] = {}
    token_reductions: list[float] = []
    quality_deltas: list[float] = []
    base_tok_sum = 0
    upg_tok_sum = 0

    for idx, item in enumerate(observations):
        raw = item if isinstance(item, Mapping) else {
            "task_id": item.task_id,
            "participant_id": item.participant_id,
            "order": item.order,
            "baseline_tokens": item.baseline_tokens,
            "planthir_tokens": item.planthir_tokens,
            "baseline_wall_seconds": item.baseline_wall_seconds,
            "planthir_wall_seconds": item.planthir_wall_seconds,
            "baseline_quality_score": item.baseline_quality_score,
            "planthir_quality_score": item.planthir_quality_score,
            "planthir_passed": item.planthir_passed,
        }
        tid = str(raw.get("task_id", ""))
        pid = str(raw.get("participant_id", ""))
        order = str(raw.get("order", ""))
        if tid not in req_tasks:
            defects.append(f"UNKNOWN_TASK_ID:{tid}")
        if order not in ("baseline_first", "planthir_first"):
            defects.append(f"INVALID_ORDER_LABEL:{tid}:{order}")
        if (tid, pid) in seen_pairs:
            defects.append(f"DUPLICATE_TASK_PARTICIPANT_PAIR:{tid}:{pid}")
        seen_pairs.add((tid, pid))
        orders_by_task.setdefault(tid, set()).add(order)

        b_tok_raw = raw.get("baseline_tokens")
        u_tok_raw = raw.get("planthir_tokens")
        b_wall = float(raw.get("baseline_wall_seconds", 0.0))
        u_wall = float(raw.get("planthir_wall_seconds", 0.0))
        b_q = float(raw.get("baseline_quality_score", 0.0))
        u_q = float(raw.get("planthir_quality_score", 0.0))
        u_passed = bool(raw.get("planthir_passed", False))

        if b_tok_raw is None or u_tok_raw is None:
            defects.append(f"MISSING_TOKEN_USAGE:{tid}:{idx}")
            continue
        b_tok = int(b_tok_raw)
        u_tok = int(u_tok_raw)
        if b_tok <= 0 or u_tok <= 0 or b_wall <= 0 or u_wall <= 0:
            defects.append(f"NONPOSITIVE_USAGE_OR_TIME:{tid}:{idx}")
            continue
        if not (math.isfinite(b_wall) and math.isfinite(u_wall) and math.isfinite(b_q) and math.isfinite(u_q)):
            defects.append(f"NONFINITE_OBSERVATION:{tid}:{idx}")
            continue
        if not (0.0 <= b_q <= 1.0) or not (0.0 <= u_q <= 1.0):
            defects.append(f"QUALITY_OUT_OF_RANGE:{tid}:{idx}")
        if b_q < float(quality_floor) or u_q < float(quality_floor):
            defects.append(f"QUALITY_FLOOR_BREACH:{tid}:{idx}:base={b_q}:planthir={u_q}")
        if not u_passed:
            defects.append(f"FAILED_VERIFICATION_CHECK:{tid}:{idx}")

        base_tok_sum += b_tok
        upg_tok_sum += u_tok
        token_reductions.append((b_tok - u_tok) / float(b_tok))
        quality_deltas.append(u_q - b_q)

    missing_tasks = sorted(req_tasks - set(orders_by_task))
    if missing_tasks:
        defects.append(f"MISSING_BENCHMARK_TASKS:{missing_tasks}")
    for tid in sorted(orders_by_task):
        if len(orders_by_task[tid]) < 2:
            defects.append(f"LOCALLY_CONFOUNDED_TASK_ORDER:{tid}:{sorted(orders_by_task[tid])}")

    mean_q_delta = (sum(quality_deltas) / len(quality_deltas)) if quality_deltas else 0.0
    if mean_q_delta < float(min_quality_delta):
        defects.append(f"QUALITY_DELTA_BELOW_THRESHOLD:{mean_q_delta}")

    end_to_end_saving = (1.0 - float(upg_tok_sum) / float(base_tok_sum)) if base_tok_sum > 0 else 0.0
    macro_saving = (sum(token_reductions) / len(token_reductions)) if token_reductions else 0.0

    return {
        "schema": "anra-planthir-productivity-protocol-v2",
        "eligible": len(defects) == 0,
        "passed": len(defects) == 0,
        "observation_count": len(observations),
        "baseline_tokens_total": base_tok_sum,
        "planthir_tokens_total": upg_tok_sum,
        "end_to_end_saving": round(end_to_end_saving, 6),
        "macro_paired_saving": round(macro_saving, 6),
        "mean_quality_delta": round(mean_q_delta, 6),
        "defects": sorted(set(defects)),
    }


def reconcile_provider_usage(
    records: Sequence[ProviderUsageRecord | Mapping[str, Any]],
    *,
    setup_tokens_F: int = 0,
    num_experiments: int = 1,
) -> dict[str, Any]:
    """Deduplicate provider request IDs and compute M/L/U token savings and amortization break-even."""

    seen_ids: set[str] = set()
    duplicate_requests_dropped = 0
    totals_by_wf: dict[str, int] = {"M": 0, "L": 0, "U": 0}
    per_task_wf: dict[tuple[str, str], int] = {}
    tool_bytes_by_wf: dict[str, int] = {"M": 0, "L": 0, "U": 0}

    for r in records:
        rec = (
            r
            if isinstance(r, Mapping)
            else {
                "provider_request_id": r.provider_request_id,
                "task_id": r.task_id,
                "workflow": r.workflow,
                "input_total": r.input_total,
                "output_total": r.output_total,
                "tool_bytes": r.tool_bytes,
            }
        )
        req_id = str(rec.get("provider_request_id", ""))
        if req_id in seen_ids:
            duplicate_requests_dropped += 1
            continue
        seen_ids.add(req_id)
        wf = str(rec.get("workflow", "")).upper()
        tid = str(rec.get("task_id", ""))
        tok = int(rec.get("input_total", 0)) + int(rec.get("output_total", 0))
        totals_by_wf[wf] = int(totals_by_wf.get(wf, 0)) + tok
        tool_bytes_by_wf[wf] = int(tool_bytes_by_wf.get(wf, 0)) + int(rec.get("tool_bytes", 0) or 0)
        per_task_wf[(tid, wf)] = int(per_task_wf.get((tid, wf), 0)) + tok

    m_sum = float(totals_by_wf["M"])
    l_sum = float(totals_by_wf["L"])
    u_sum = float(totals_by_wf["U"])

    tasks_with_mu = sorted({t for t, w in per_task_wf if (t, "M") in per_task_wf and (t, "U") in per_task_wf})
    macro_mu = (
        sum(1.0 - float(per_task_wf[(t, "U")]) / float(per_task_wf[(t, "M")]) for t in tasks_with_mu if per_task_wf[(t, "M")] > 0)
        / float(max(1, len(tasks_with_mu)))
        if tasks_with_mu
        else None
    )

    n_exp = max(1, int(num_experiments))
    b_per_exp = m_sum / float(n_exp)
    u_per_exp = u_sum / float(n_exp)
    headroom = 0.2 * b_per_exp - u_per_exp
    break_even_exps = (
        int(math.ceil(float(setup_tokens_F) / headroom))
        if (setup_tokens_F > 0 and headroom > 0.0)
        else (0 if setup_tokens_F == 0 and u_per_exp <= 0.2 * b_per_exp else None)
    )

    return {
        "schema": "anra-planthir-provider-usage-reconcile-v1",
        "unique_requests": len(seen_ids),
        "duplicate_requests_dropped": duplicate_requests_dropped,
        "totals_by_workflow": totals_by_wf,
        "tool_bytes_by_workflow": tool_bytes_by_wf,
        "end_to_end_saving": round(1.0 - u_sum / m_sum, 6) if m_sum > 0 else None,
        "incremental_saving": round(1.0 - u_sum / l_sum, 6) if l_sum > 0 else None,
        "existing_saving": round(1.0 - l_sum / m_sum, 6) if m_sum > 0 else None,
        "macro_paired_saving": round(macro_mu, 6) if macro_mu is not None else None,
        "setup_tokens_F": int(setup_tokens_F),
        "amortized_80pct_breakeven_experiments": break_even_exps,
    }


__all__ = [
    "PairedTaskObservation",
    "ProviderUsageRecord",
    "SIX_BENCHMARK_TASKS",
    "analyze_productivity_study",
    "default_protocol_manifest",
    "reconcile_provider_usage",
    "validate_productivity_study_v2",
]
