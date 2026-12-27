"""Level-10 3-axis split scorecard, iso-quality cost-to-threshold ledger, and shortcut-gap tracker."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

THREE_AXIS_SCORECARD_SCHEMA = "anra-planthir-three-axis-scorecard-v1"
ISO_QUALITY_LEDGER_SCHEMA = "anra-planthir-iso-quality-ledger-v1"
SHORTCUT_GAP_SCHEMA = "anra-planthir-shortcut-gap-v1"

DEFAULT_ISO_QUALITY_THRESHOLDS: dict[str, float] = {
    "CF_4V": 0.85,
    "NONCOMM": 0.70,
    "L_EXTRAP": 0.70,
}

_RUNTIME_V4_IDS = frozenset({"H01", "I01", "I02", "I03", "E01", "E02"})
_MECHANISM_V4_IDS = frozenset({"A01", "A02", "A03", "A04", "L01", "L02", "L03"})
_GENERALIZATION_V4_IDS = frozenset({"C01", "C02", "C03", "C04", "C05", "C06", "C07"})


def _classify_axis(test_id: str) -> str | None:
    tid = str(test_id).strip().upper()
    if tid in _RUNTIME_V4_IDS or tid.startswith("IVIL-INFRA"):
        return "runtime_integrity"
    if tid in _MECHANISM_V4_IDS or tid.startswith(("IVIL-ARCH", "IVIL-ALG")):
        return "mechanism_causality"
    if tid in _GENERALIZATION_V4_IDS or tid.startswith("IVIL-COG"):
        return "learned_generalization"
    return None


def _empty_axis() -> dict[str, Any]:
    return {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "not_applicable": 0,
        "unsupported": 0,
        "adapter_error": 0,
        "measured": 0,
        "pass_rate": None,
        "status": "UNMEASURED",
        "test_ids": [],
    }


def _finalize_axis(axis: dict[str, Any]) -> dict[str, Any]:
    measured = int(axis["passed"]) + int(axis["failed"])
    axis["measured"] = measured
    if axis["adapter_error"] > 0:
        axis["status"] = "BLOCKED_ADAPTER_ERROR"
        axis["pass_rate"] = round(axis["passed"] / measured, 6) if measured > 0 else None
    elif measured == 0:
        axis["status"] = "UNMEASURED"
        axis["pass_rate"] = None
    elif axis["failed"] == 0:
        axis["status"] = "VERIFIED"
        axis["pass_rate"] = 1.0
    elif axis["passed"] == 0:
        axis["status"] = "FAILED"
        axis["pass_rate"] = 0.0
    else:
        axis["status"] = "PARTIAL"
        axis["pass_rate"] = round(axis["passed"] / measured, 6)
    return axis


def build_three_axis_scorecard(
    stage1_report: Mapping[str, Any] | None = None,
    *,
    ivil_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Split evaluation verdicts into Runtime Integrity, Mechanism Causality, and Learned Generalization."""

    axes: dict[str, dict[str, Any]] = {
        "runtime_integrity": _empty_axis(),
        "mechanism_causality": _empty_axis(),
        "learned_generalization": _empty_axis(),
    }
    unclassified_ids: list[str] = []

    def _record(test_id: str, status: str) -> None:
        axis_name = _classify_axis(test_id)
        if axis_name is None:
            unclassified_ids.append(str(test_id))
            return
        bucket = axes[axis_name]
        bucket["total"] += 1
        bucket["test_ids"].append(str(test_id))
        st = str(status).upper()
        if st == "PASS":
            bucket["passed"] += 1
        elif st == "FAIL":
            bucket["failed"] += 1
        elif st == "NOT_APPLICABLE":
            bucket["not_applicable"] += 1
        elif st == "UNSUPPORTED":
            bucket["unsupported"] += 1
        elif st == "ADAPTER_ERROR":
            bucket["adapter_error"] += 1

    if isinstance(stage1_report, Mapping):
        for v in stage1_report.get("verdicts") or ():
            if isinstance(v, Mapping) and v.get("test_id"):
                _record(str(v["test_id"]), str(v.get("status") or ""))

    if isinstance(ivil_report, Mapping):
        for sr in ivil_report.get("subjects") or ():
            if not isinstance(sr, Mapping):
                continue
            for p in sr.get("probes") or ():
                if isinstance(p, Mapping) and p.get("probe_id"):
                    _record(str(p["probe_id"]), str(p.get("status") or ""))

    for axis_data in axes.values():
        _finalize_axis(axis_data)

    honesty_flags: list[str] = []
    rt_st = axes["runtime_integrity"]["status"]
    gen_st = axes["learned_generalization"]["status"]
    mech_st = axes["mechanism_causality"]["status"]
    if rt_st == "VERIFIED" and gen_st == "UNMEASURED":
        honesty_flags.append("RUNTIME_VERIFIED_COGNITION_UNMEASURED")
    if rt_st == "VERIFIED" and gen_st == "FAILED":
        honesty_flags.append("FAST_ENGINE_LOW_COGNITION")
    if rt_st == "VERIFIED" and mech_st == "FAILED":
        honesty_flags.append("RUNTIME_VERIFIED_MECHANISM_FAILED")
    if any(axes[k]["status"] == "BLOCKED_ADAPTER_ERROR" for k in axes):
        honesty_flags.append("ADAPTER_ERROR_PRESENT")

    return {
        "schema": THREE_AXIS_SCORECARD_SCHEMA,
        "axes": axes,
        "unclassified_test_ids": unclassified_ids,
        "honesty_flags": honesty_flags,
        "agi_progress_ready": bool(
            rt_st == "VERIFIED" and mech_st == "VERIFIED" and gen_st == "VERIFIED"
        ),
    }


def _opt_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def compute_iso_quality_cost_to_threshold(
    arm_trajectories: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Track wall-time, FLOPs, VRAM, and examples needed by each arm to hit the same verified threshold."""

    targets = {
        str(k): float(v)
        for k, v in (thresholds if thresholds is not None else DEFAULT_ISO_QUALITY_THRESHOLDS).items()
    }
    results_by_metric: dict[str, dict[str, Any]] = {}

    for metric_name, target in targets.items():
        per_arm: dict[str, dict[str, Any]] = {}
        best_wall: tuple[str, float] | None = None
        best_flops: tuple[str, float] | None = None

        for arm_id, raw_points in arm_trajectories.items():
            pts = sorted(
                (dict(p) for p in raw_points if isinstance(p, Mapping)),
                key=lambda d: int(d.get("step", 0)),
            )
            hit: dict[str, Any] | None = None
            for pt in pts:
                metrics = pt.get("metrics") or {}
                if not isinstance(metrics, Mapping):
                    continue
                val = _opt_float(metrics.get(metric_name))
                if val is not None and val >= target:
                    hit = {
                        "reached": True,
                        "status": "REACHED",
                        "target": target,
                        "step": int(pt.get("step", 0)),
                        "achieved_value": val,
                        "wall_seconds": _opt_float(pt.get("wall_seconds")),
                        "flops": _opt_float(pt.get("flops")),
                        "vram_bytes": _opt_float(pt.get("vram_bytes")),
                        "examples_seen": _opt_float(pt.get("examples_seen")),
                    }
                    break
            if hit is None:
                best_seen = None
                for pt in pts:
                    metrics = pt.get("metrics") or {}
                    if isinstance(metrics, Mapping):
                        v = _opt_float(metrics.get(metric_name))
                        if v is not None and (best_seen is None or v > best_seen):
                            best_seen = v
                hit = {
                    "reached": False,
                    "status": "UNREACHED",
                    "target": target,
                    "step": None,
                    "achieved_value": best_seen,
                    "wall_seconds": None,
                    "flops": None,
                    "vram_bytes": None,
                    "examples_seen": None,
                }
            else:
                ws = hit["wall_seconds"]
                if ws is not None and (best_wall is None or ws < best_wall[1]):
                    best_wall = (str(arm_id), ws)
                fl = hit["flops"]
                if fl is not None and (best_flops is None or fl < best_flops[1]):
                    best_flops = (str(arm_id), fl)
            per_arm[str(arm_id)] = hit

        cost_ratios: dict[str, dict[str, float | None]] = {}
        for arm_id, entry in per_arm.items():
            w_ratio = None
            f_ratio = None
            if entry["reached"]:
                if best_wall is not None and best_wall[1] > 0.0 and entry["wall_seconds"] is not None:
                    w_ratio = round(entry["wall_seconds"] / best_wall[1], 4)
                if best_flops is not None and best_flops[1] > 0.0 and entry["flops"] is not None:
                    f_ratio = round(entry["flops"] / best_flops[1], 4)
            cost_ratios[arm_id] = {"wall_ratio_vs_best": w_ratio, "flops_ratio_vs_best": f_ratio}

        results_by_metric[metric_name] = {
            "target": target,
            "arms": per_arm,
            "fastest_arm_by_wall": best_wall[0] if best_wall is not None else None,
            "cheapest_arm_by_flops": best_flops[0] if best_flops is not None else None,
            "cost_ratios_vs_best": cost_ratios,
        }

    return {
        "schema": ISO_QUALITY_LEDGER_SCHEMA,
        "thresholds": targets,
        "metrics": results_by_metric,
    }


def compute_shortcut_gap(
    paired_records: Sequence[Mapping[str, Any]],
    *,
    max_allowed_gap: float = 0.15,
) -> dict[str, Any]:
    """Pair standard vs counterfactual/perturbed accuracy and rank arms by genuine reasoning floor."""

    max_gap = float(max_allowed_gap)
    entries: list[dict[str, Any]] = []
    for idx, rec in enumerate(paired_records):
        arm_id = str(rec.get("arm_id") or rec.get("label") or f"arm_{idx}")
        std_acc = float(rec["standard_acc"])
        cf_acc = float(rec["counterfactual_acc"])
        if not (math.isfinite(std_acc) and math.isfinite(cf_acc)):
            raise ValueError(f"non-finite accuracy for arm {arm_id!r}")
        delta = std_acc - cf_acc
        floor_val = min(std_acc, cf_acc)
        reliance = max(0.0, delta) / max(1e-9, std_acc)
        flagged = delta > max_gap
        entries.append(
            {
                "arm_id": arm_id,
                "perturbation_kind": str(rec.get("perturbation_kind") or "counterfactual"),
                "standard_acc": round(std_acc, 6),
                "counterfactual_acc": round(cf_acc, 6),
                "delta_shortcut": round(delta, 6),
                "genuine_reasoning_floor": round(floor_val, 6),
                "shortcut_reliance_ratio": round(reliance, 6),
                "shortcut_flagged": flagged,
                "status": "SHORTCUT_RELIANCE_HIGH" if flagged else "GENUINE_REASONING_ALIGNED",
            }
        )

    ranked = sorted(
        entries,
        key=lambda e: (-float(e["genuine_reasoning_floor"]), float(e["delta_shortcut"]), str(e["arm_id"])),
    )
    flagged_arms = [e["arm_id"] for e in ranked if e["shortcut_flagged"]]
    return {
        "schema": SHORTCUT_GAP_SCHEMA,
        "max_allowed_gap": max_gap,
        "arm_count": len(ranked),
        "flagged_arm_count": len(flagged_arms),
        "flagged_arms": flagged_arms,
        "best_genuine_arm": ranked[0]["arm_id"] if ranked else None,
        "ranked_arms": ranked,
    }


__all__ = [
    "DEFAULT_ISO_QUALITY_THRESHOLDS",
    "ISO_QUALITY_LEDGER_SCHEMA",
    "SHORTCUT_GAP_SCHEMA",
    "THREE_AXIS_SCORECARD_SCHEMA",
    "build_three_axis_scorecard",
    "compute_iso_quality_cost_to_threshold",
    "compute_shortcut_gap",
]
