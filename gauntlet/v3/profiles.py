"""18-Axis Scientific Capability Profile with 9-state missing-data hygiene and resource Pareto frontiers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from gauntlet.contracts import MeasurementStatus


CAPABILITY_AXES_18: tuple[str, ...] = (
    "primitive_computation",
    "compositional_reasoning",
    "relational_reasoning",
    "operator_reuse",
    "evidence_incorporation",
    "representation_invariance",
    "working_memory",
    "persistent_memory",
    "internal_computation",
    "metacognition",
    "error_correction",
    "novel_task_adaptation",
    "continual_learning",
    "learning_efficiency",
    "parameter_efficiency",
    "computational_efficiency",
    "calibration",
    "robustness",
)


def make_axis_measurement(
    axis: str,
    *,
    status: MeasurementStatus,
    value: float | None = None,
    metric_definition: str,
    evaluation_version: str,
    sample_size: int = 0,
    difficulty: str = "standard",
    coverage: float = 0.0,
    resource_budget: Mapping[str, Any] | None = None,
    uncertainty: Mapping[str, Any] | None = None,
    limitations: Sequence[str] = (),
) -> dict[str, Any]:
    """Build one strictly typed axis record where missing statuses NEVER coerce value to 0.0."""
    if value is not None and status not in (MeasurementStatus.MEASURED, MeasurementStatus.MEASURED_ZERO):
        raise ValueError(f"Non-measured status {status.value} must have value=None (got {value})")
    if value == 0.0 and status == MeasurementStatus.MEASURED:
        status = MeasurementStatus.MEASURED_ZERO
    return {
        "axis": axis,
        "status": status.value,
        "value": value,
        "metric_definition": metric_definition,
        "evaluation_version": evaluation_version,
        "sample_size": int(sample_size),
        "difficulty": difficulty,
        "coverage": float(coverage),
        "resource_budget": dict(resource_budget or {}),
        "uncertainty": dict(uncertainty or {}),
        "limitations": list(limitations),
    }


def assemble_18_axis_profile(
    *,
    subject_id: str,
    generation: str,
    parameter_sha256: str | None,
    measurements: Mapping[str, Mapping[str, Any]],
    difficulty_curves: Mapping[str, Any] | None = None,
    resources: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical 18-axis capability profile without inventing or zero-filling unmeasured axes."""
    axes: dict[str, dict[str, Any]] = {}
    measured_cnt = 0
    for ax in CAPABILITY_AXES_18:
        if ax in measurements:
            m = dict(measurements[ax])
            st = MeasurementStatus(str(m.get("status", MeasurementStatus.MEASURED.value)))
            val = m.get("value")
            if st in (MeasurementStatus.MEASURED, MeasurementStatus.MEASURED_ZERO) and val is not None:
                measured_cnt += 1
            axes[ax] = make_axis_measurement(
                ax,
                status=st,
                value=float(val) if val is not None else None,
                metric_definition=str(m.get("metric_definition", "custom")),
                evaluation_version=str(m.get("evaluation_version", "gauntlet-v3.0")),
                sample_size=int(m.get("sample_size", 0)),
                difficulty=str(m.get("difficulty", "standard")),
                coverage=float(m.get("coverage", 1.0 if val is not None else 0.0)),
                resource_budget=m.get("resource_budget"),
                uncertainty=m.get("uncertainty"),
                limitations=m.get("limitations", ()),
            )
        else:
            axes[ax] = make_axis_measurement(
                ax,
                status=MeasurementStatus.NOT_EVALUATED,
                value=None,
                metric_definition="not_evaluated_in_campaign",
                evaluation_version="gauntlet-v3.0",
                sample_size=0,
                coverage=0.0,
                limitations=("Not measured under this adapter or budget tier.",),
            )

    return {
        "schema": "gauntlet-capability-profile-v3",
        "subject_id": subject_id,
        "generation": generation,
        "parameter_sha256": parameter_sha256,
        "axes_measured_count": measured_cnt,
        "axes_total_count": len(CAPABILITY_AXES_18),
        "coverage_fraction": measured_cnt / len(CAPABILITY_AXES_18),
        "axes": axes,
        "difficulty_curves": dict(difficulty_curves or {}),
        "resources": dict(resources or {}),
        "metadata": dict(metadata or {}),
    }


def compute_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    *,
    cost_key: str,
    quality_key: str,
    lower_quality_is_better: bool = False,
) -> list[dict[str, Any]]:
    """Compute exact non-dominated resource-capability Pareto frontier (smaller cost, better quality)."""
    valid = [
        dict(p)
        for p in points
        if p.get(cost_key) is not None and p.get(quality_key) is not None
    ]
    valid.sort(key=lambda x: (float(x[cost_key]), float(x[quality_key]) if lower_quality_is_better else -float(x[quality_key])))
    frontier: list[dict[str, Any]] = []
    best_q = float("inf") if lower_quality_is_better else float("-inf")
    for pt in valid:
        q = float(pt[quality_key])
        if (q < best_q - 1e-12) if lower_quality_is_better else (q > best_q + 1e-12):
            best_q = q
            frontier.append(pt)
    return frontier
