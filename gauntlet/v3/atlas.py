"""Incremental Model Research Atlas, Measured Cross-Generation Matrix & Regression Detector (Zero Slop)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from gauntlet.contracts import canonical_sha256, serialize_json
from .profiles import CAPABILITY_AXES_18


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_MEASURED_STATES = {"MEASURED", "MEASURED_ZERO"}


def detect_capability_regressions(
    baseline_profile: Mapping[str, Any],
    candidate_profile: Mapping[str, Any],
    *,
    tolerance: float = 0.03,
) -> dict[str, Any]:
    """Compare two 18-axis profiles strictly separating regressions from previously unmeasured axes."""
    base_axes = baseline_profile.get("axes", {})
    cand_axes = candidate_profile.get("axes", {})
    deltas: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {
        "NEWLY_ACQUIRED": 0,
        "IMPROVED": 0,
        "PRESERVED": 0,
        "REGRESSED": 0,
        "NEWLY_MEASURED_NO_PRIOR_BASELINE": 0,
        "MEASUREMENT_LOST": 0,
        "UNMEASURED": 0,
    }
    regressed_axes: list[str] = []
    acquired_axes: list[str] = []

    for ax in CAPABILITY_AXES_18:
        b = base_axes.get(ax, {})
        c = cand_axes.get(ax, {})
        bs = str(b.get("status", "NOT_EVALUATED"))
        cs = str(c.get("status", "NOT_EVALUATED"))
        bv = b.get("value")
        cv = c.get("value")

        if bs in _MEASURED_STATES and bv is not None and cs in _MEASURED_STATES and cv is not None:
            diff = float(cv) - float(bv)
            if float(bv) <= tolerance and float(cv) > tolerance * 3:
                cls = "NEWLY_ACQUIRED"
                acquired_axes.append(ax)
            elif diff > tolerance:
                cls = "IMPROVED"
            elif diff < -tolerance:
                cls = "REGRESSED"
                regressed_axes.append(ax)
            else:
                cls = "PRESERVED"
            deltas[ax] = {
                "classification": cls,
                "baseline_value": float(bv),
                "candidate_value": float(cv),
                "delta": round(diff, 6),
                "baseline_status": bs,
                "candidate_status": cs,
            }
        elif cs in _MEASURED_STATES and cv is not None and bs not in _MEASURED_STATES:
            cls = "NEWLY_MEASURED_NO_PRIOR_BASELINE"
            deltas[ax] = {
                "classification": cls,
                "baseline_value": None,
                "candidate_value": float(cv),
                "delta": None,
                "baseline_status": bs,
                "candidate_status": cs,
                "note": "Do not report as newly acquired without a matched baseline measurement.",
            }
        elif bs in _MEASURED_STATES and bv is not None and cs not in _MEASURED_STATES:
            cls = "MEASUREMENT_LOST"
            deltas[ax] = {
                "classification": cls,
                "baseline_value": float(bv),
                "candidate_value": None,
                "delta": None,
                "baseline_status": bs,
                "candidate_status": cs,
            }
        else:
            cls = "UNMEASURED"
            deltas[ax] = {
                "classification": cls,
                "baseline_value": None,
                "candidate_value": None,
                "delta": None,
                "baseline_status": bs,
                "candidate_status": cs,
            }
        counts[cls] += 1

    return {
        "schema": "gauntlet-capability-regression-v3",
        "baseline_subject_id": baseline_profile.get("subject_id"),
        "candidate_subject_id": candidate_profile.get("subject_id"),
        "baseline_generation": baseline_profile.get("generation"),
        "candidate_generation": candidate_profile.get("generation"),
        "counts": counts,
        "regressed_axes": regressed_axes,
        "newly_acquired_axes": acquired_axes,
        "axes": deltas,
    }


def build_cross_generation_matrix(
    evaluated_models: Sequence[Mapping[str, Any]],
    *,
    split_name: str = "fresh_unseen",
) -> dict[str, Any]:
    """Construct cross-generation matrix strictly from measured X9A/V9/V9.1 checkpoints with explicit caveats."""
    by_gen: dict[str, list[Mapping[str, Any]]] = {}
    for m in evaluated_models:
        by_gen.setdefault(str(m.get("generation", "Unknown")), []).append(m)

    generation_rows: list[dict[str, Any]] = []
    for gen in sorted(by_gen):
        models = by_gen[gen]
        dec = [
            (m["decision_scores"].get(split_name) or m["decision_scores"])
            for m in models
            if m.get("decision_scores")
        ]
        comp = [m["comp_ladder_scores"] for m in models if m.get("comp_ladder_scores")]
        few = [m["fewshot_scores"] for m in models if m.get("fewshot_scores")]
        nat = [m["native_gauntlet"] for m in models if m.get("native_gauntlet")]

        distinct_seeds = sorted({m["seed"] for m in models if m.get("seed") is not None})
        best_joint = max((float(d.get("joint_accuracy", 0.0)) for d in dec if d.get("n", 0) > 0), default=None)
        mean_regret = (
            sum(float(d.get("mean_regret_cents", 0.0)) for d in dec if d.get("n", 0) > 0) / max(1, len(dec))
            if dec
            else None
        )
        flips = [float(d["format_flip_rate"]) for d in dec if d.get("format_flip_rate") is not None]
        nat_cogs = []
        for n in nat:
            rp = (n.get("rating_profiles") or {}).get("cognitive_capabilities")
            val = rp.get("score_0_100") if isinstance(rp, Mapping) else rp
            if val is not None:
                nat_cogs.append(float(val))

        generation_rows.append(
            {
                "generation": gen,
                "evaluated_checkpoints": len(models),
                "distinct_seeds": distinct_seeds,
                "split_name": split_name,
                "benchmark_id": "v3_decision_fresh_v2" if dec else None,
                "benchmark_identical": bool(dec),
                "representation_compatible": True,
                "resources_matched": False,  # Checkpoints span different training scales/updates
                "causal_interpretation_justified": False,
                "best_fresh_joint_accuracy": round(best_joint, 6) if best_joint is not None else None,
                "mean_fresh_regret_cents": round(mean_regret, 4) if mean_regret is not None else None,
                "mean_format_flip_rate": round(sum(flips) / len(flips), 6) if flips else None,
                "best_compositional_accuracy": max((float(c["overall_accuracy"]) for c in comp), default=None),
                "best_fewshot_unrestricted": max((float(f["unrestricted_accuracy"]) for f in few), default=None),
                "best_fewshot_constrained": max(
                    (float(f["constrained_accuracy"]) for f in few if f.get("constrained_accuracy") is not None),
                    default=None,
                ),
                "mean_native_cognitive_profile": round(sum(nat_cogs) / len(nat_cogs), 2) if nat_cogs else None,
            }
        )

    regressions: list[dict[str, Any]] = []
    by_profile = [m for m in evaluated_models if m.get("profile")]
    # Group regressions across matching-seed pairs within V9.1
    v91_by_seed_trt: dict[tuple[Any, str], Mapping[str, Any]] = {
        (m.get("seed"), str(m.get("treatment", ""))): m for m in by_profile if m.get("generation") == "V9.1"
    }
    for s in sorted({m.get("seed") for m in by_profile if m.get("generation") == "V9.1" and m.get("seed") is not None}):
        for ctrl_t, trt_t in (("core:numeric", "core:value"), ("core:raw", "core:byte_value"), ("core:value", "core:byte_value")):
            if (s, ctrl_t) in v91_by_seed_trt and (s, trt_t) in v91_by_seed_trt:
                regressions.append(
                    detect_capability_regressions(v91_by_seed_trt[(s, ctrl_t)]["profile"], v91_by_seed_trt[(s, trt_t)]["profile"])
                )

    return {
        "schema": "gauntlet-historical-comparisons-v3",
        "generated_at": _utc_now_iso(),
        "live_generation_matrix": generation_rows,
        "capability_regressions": regressions,
    }


def build_capability_inheritance_registry(
    findings_payload: Mapping[str, Any],
    evaluated_models: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Derive capability registry strictly from evaluated treatments and Holm-adjusted findings."""
    entries: list[dict[str, Any]] = []
    by_gen_trt: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for m in evaluated_models:
        if m.get("decision_scores"):
            by_gen_trt.setdefault((str(m.get("generation")), str(m.get("treatment"))), []).append(m)

    holm_pvals = (findings_payload.get("holm_bonferroni") or {}).get("adjusted_p_values", {})
    for (gen, trt), grp in sorted(by_gen_trt.items()):
        joints = [float((m["decision_scores"].get("fresh_unseen") or m["decision_scores"]).get("joint_accuracy", 0.0)) for m in grp]
        seeds = sorted({m.get("seed") for m in grp if m.get("seed") is not None})
        n_seeds = len(seeds)
        # Determine status strictly from actual comparisons
        matching_findings = [
            f
            for f in findings_payload.get("findings", ())
            if trt in str(f.get("claim", "")) and not f.get("is_exploratory", False)
        ]
        if n_seeds >= 3 and any(float(f["effect_magnitude"].get("delta_joint_accuracy", 0.0)) > 0.05 for f in matching_findings):
            status = "DEMONSTRABLY_IMPROVES"
        elif any(m.get("comp_ladder_scores") or m.get("fewshot_scores") for m in grp):
            status = "WORTH_INVESTIGATING"
        else:
            status = "WORTH_INVESTIGATING" if n_seeds < 3 else "MEASURED_NO_DOMINANT_GAIN"

        entries.append(
            {
                "capability_id": f"CAP-{gen}-{trt}".replace(":", "-").upper(),
                "generation": gen,
                "treatment": trt,
                "status": status,
                "n_checkpoints_evaluated": len(grp),
                "n_distinct_seeds": n_seeds,
                "mean_fresh_joint_accuracy": round(sum(joints) / len(joints), 6),
                "supporting_checkpoints": [m["checkpoint_id"] for m in grp],
                "known_limitations": (
                    ["n_distinct_seeds < 3; cannot generalize across initializations"] if n_seeds < 3 else []
                ),
                "holm_adjusted_p_refs": {k: v for k, v in holm_pvals.items() if trt in k},
            }
        )

    return {
        "schema": "gauntlet-capability-registry-v3",
        "entries_count": len(entries),
        "entries": entries,
        "findings_count_linked": findings_payload.get("findings_count", 0),
    }


class ModelResearchAtlas:
    """Incremental Research Atlas linking models, parameters, architectures, findings & lineage."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.state: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "schema": "gauntlet-research-atlas-v3",
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
            "campaigns": [],
            "checkpoints": {},
            "unique_parameter_hashes": {},
            "profiles": {},
            "findings": [],
            "capability_registry": [],
        }

    def update_from_campaign(
        self,
        *,
        campaign_id: str,
        inventory: Mapping[str, Any],
        evaluated_models: Sequence[Mapping[str, Any]],
        findings_payload: Mapping[str, Any],
        capability_registry: Mapping[str, Any],
    ) -> dict[str, Any]:
        existing_campaigns = {c.get("campaign_id") for c in self.state["campaigns"]}
        if campaign_id not in existing_campaigns:
            self.state["campaigns"].append(
                {
                    "campaign_id": campaign_id,
                    "recorded_at": _utc_now_iso(),
                    "total_checkpoints": inventory.get("total_checkpoints", 0),
                    "distinct_parameter_hashes": inventory.get("distinct_parameter_hashes", 0),
                    "evaluated_count": len(evaluated_models),
                }
            )
        for rec in inventory.get("records", ()):
            cid = str(rec["checkpoint_id"])
            self.state["checkpoints"][cid] = {
                "generation": rec.get("generation"),
                "architecture_id": rec.get("architecture_id"),
                "treatment": rec.get("treatment"),
                "scale": rec.get("scale"),
                "seed": rec.get("seed"),
                "updates": rec.get("updates"),
                "parameter_sha256": rec.get("parameter_sha256"),
                "duplicate_of_checkpoint_id": rec.get("duplicate_of_checkpoint_id"),
                "replication_group_id": rec.get("replication_group_id"),
            }
            psha = rec.get("parameter_sha256")
            if psha:
                grp = self.state["unique_parameter_hashes"].setdefault(str(psha), [])
                if cid not in grp:
                    grp.append(cid)

        for m in evaluated_models:
            cid = str(m["checkpoint_id"])
            if m.get("profile"):
                self.state["profiles"][cid] = m["profile"]

        existing_claims = {f.get("claim") for f in self.state["findings"]}
        for f in findings_payload.get("findings", ()):
            if f.get("claim") not in existing_claims:
                self.state["findings"].append(f)
                existing_claims.add(f.get("claim"))

        self.state["capability_registry"] = list(capability_registry.get("entries", ()))
        self.state["updated_at"] = _utc_now_iso()
        self.state["atlas_digest"] = canonical_sha256(
            {
                "n_checkpoints": len(self.state["checkpoints"]),
                "n_profiles": len(self.state["profiles"]),
                "n_findings": len(self.state["findings"]),
            }
        )
        return self.save()

    def save(self) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(serialize_json(self.state), encoding="utf-8")
        return self.state
