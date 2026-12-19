"""Incremental Model Research Atlas, Cross-Generation Matrix & Automatic Regression Detector."""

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
    """Compare two 18-axis profiles and separate real regressions from unmeasured historical gaps."""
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
    historical_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct cross-generation capability comparison matrix preserving compatibility contracts."""
    by_gen: dict[str, list[Mapping[str, Any]]] = {}
    for m in evaluated_models:
        by_gen.setdefault(str(m.get("generation", "Unknown")), []).append(m)

    generation_rows: list[dict[str, Any]] = []
    # Live GAUNTLET-measured generations
    for gen in ("V9.1", "V9", "X9A"):
        models = by_gen.get(gen, [])
        if not models:
            continue
        dec = [m["decision_scores"] for m in models if m.get("decision_scores")]
        comp = [m["comp_ladder_scores"] for m in models if m.get("comp_ladder_scores")]
        best_joint = max((float(d.get("joint_accuracy", 0.0)) for d in dec), default=None)
        best_single = max((float(d.get("single_action_accuracy", 0.0)) for d in dec), default=None)
        mean_flip = (
            sum(float(d["format_flip_rate"]) for d in dec if d.get("format_flip_rate") is not None)
            / max(1, sum(1 for d in dec if d.get("format_flip_rate") is not None))
            if any(d.get("format_flip_rate") is not None for d in dec)
            else None
        )
        best_comp = max((float(c.get("overall_accuracy", 0.0)) for c in comp), default=None)
        generation_rows.append(
            {
                "generation": gen,
                "evaluated_checkpoints": len(models),
                "benchmark_id": "v3_decision_fresh_v1" if dec else "none",
                "benchmark_identical": bool(dec),
                "representation_compatible": gen in ("V9.1", "V9", "X9A"),
                "resources_matched": gen == "V9.1",  # V9/V9.1 differed in updates/scales vs X9A byte-LM
                "causal_interpretation_justified": False,
                "best_fresh_joint_accuracy": best_joint,
                "best_fresh_single_accuracy": best_single,
                "mean_format_flip_rate": mean_flip,
                "best_compositional_ladder_accuracy": best_comp,
                "notes": (
                    "Frozen 4-action head directly evaluated under v3_decision_fresh_v1"
                    if gen in ("V9.1", "V9")
                    else "Byte-LM scored via normalized 4-candidate logprob + open byte generation on C-ladder"
                ),
            }
        )

    # Historical pre-X9A anchors preserved explicitly as HISTORICAL_EVIDENCE_ONLY unless hydrated locally
    historical_anchors = list(historical_records or ()) or [
        {
            "generation": "X8",
            "status": "HISTORICAL_AUDITED_DEFECTS",
            "benchmark_identical": False,
            "representation_compatible": True,
            "resources_matched": False,
            "causal_interpretation_justified": False,
            "notes": "69 X8 checkpoints audited for substring scoring, Curator split leak, and S20/S50 8192 vs 4096 mismatch.",
        },
        {
            "generation": "V7.15 / V7 / V6 / V5",
            "status": "HISTORICAL_EVIDENCE_ONLY",
            "benchmark_identical": False,
            "representation_compatible": False,
            "resources_matched": False,
            "causal_interpretation_justified": False,
            "notes": "Archived outside current Elendril worktree ZIPs; add local directory/archive to qualify via GAUNTLET v3.",
        },
        {
            "generation": "Hitchhiker",
            "status": "SIBLING_BRANCH_ARCHIVE",
            "benchmark_identical": False,
            "representation_compatible": False,
            "resources_matched": False,
            "causal_interpretation_justified": False,
            "notes": "Dual-route symbolic-neural experiments on Hitchhiker branch; interface adapter stubbed for future hydration.",
        },
    ]

    # Automatic within/cross-generation regressions on evaluated models
    regressions: list[dict[str, Any]] = []
    by_profile = [m for m in evaluated_models if m.get("profile")]
    # Compare each matched seed once. Never let the last row win.
    by_seed = {}
    for model in by_profile:
        if model.get("generation") == "V9.1" and model.get("seed") is not None:
            by_seed.setdefault(model["seed"], {}).setdefault(model.get("treatment"), []).append(model)
    for seed, arms in sorted(by_seed.items()):
        for baseline, candidate in (("numeric", "value"), ("raw", "byte_value"), ("value", "byte_value")):
            left, right = arms.get("core:" + baseline, []), arms.get("core:" + candidate, [])
            if len(left) == len(right) == 1:
                result = detect_capability_regressions(left[0]["profile"], right[0]["profile"])
                regressions.append(dict(result, seed=seed))

    return {
        "schema": "gauntlet-historical-comparisons-v3",
        "generated_at": _utc_now_iso(),
        "live_generation_matrix": generation_rows,
        "historical_generation_anchors": historical_anchors,
        "capability_regressions": regressions,
    }


def build_capability_inheritance_registry(
    findings_payload: Mapping[str, Any],
    evaluated_models: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Produce evidence-backed transferable capability registry (V9 statue-with-many-arms support)."""
    v91_raw = [m for m in evaluated_models if m.get("generation") == "V9.1" and m.get("treatment") == "core:raw" and m.get("decision_scores")]
    v91_bv = [m for m in evaluated_models if m.get("generation") == "V9.1" and m.get("treatment") == "core:byte_value" and m.get("decision_scores")]
    v91_val = [m for m in evaluated_models if m.get("generation") == "V9.1" and m.get("treatment") == "core:value" and m.get("decision_scores")]
    x9a_cl = [m for m in evaluated_models if m.get("generation") == "X9A" and "A13" in str(m.get("checkpoint_id", ""))]

    entries: list[dict[str, Any]] = [
        {
            "capability_id": "CAP-AUX-VALUE-HEAD",
            "mechanism": "Auxiliary Value Head (Utility(mode='value'))",
            "status": "MEASURED_ONLY" if v91_val else "WORTH_INVESTIGATING",
            "source_branch": "Elendril (experiments/v91/model.py)",
            "supporting_experiments": [m["checkpoint_id"] for m in v91_val[:4]],
            "known_confounds": ["Check recall and regret on each stake split before drawing conclusions."],
            "integration_recommendation": "Retain auxiliary utility head ONLY alongside explicit abstention & regret calibration.",
        },
        {
            "capability_id": "CAP-BYTE-VALUE-REPRESENTATION",
            "mechanism": "Unified Byte Stream + Utility Supervision (core:byte_value)",
            "status": "MEASURED_ONLY" if v91_bv else "WORTH_INVESTIGATING",
            "source_branch": "Elendril (experiments/v91/model.py)",
            "supporting_experiments": [m["checkpoint_id"] for m in v91_bv[:4]],
            "known_confounds": ["Requires testing post-observation Step-2 revision and decimal-padding invariance."],
            "integration_recommendation": "Candidate replacement for separate unmasked float numeric branch.",
        },
        {
            "capability_id": "CAP-RAW-BYTE-CORE",
            "mechanism": "Unaugmented Byte Decision Core (core:raw)",
            "status": "WORTH_INVESTIGATING",
            "source_branch": "Elendril (experiments/v91/model.py)",
            "supporting_experiments": [m["checkpoint_id"] for m in v91_raw[:4]],
            "known_confounds": ["Observed seen-vs-unseen stake generalization degradation in V9.1; verify against all 5 seeds."],
            "integration_recommendation": "Preserve as clean control baseline before claiming specialized numerical modules help.",
        },
        {
            "capability_id": "CAP-A13-EXECUTED-METACOG",
            "mechanism": "A13 ExecutedMetacognitiveController / S20 Curator Split",
            "status": "REFUTED",
            "source_branch": "Elendril (X8 / X9A historical discovery)",
            "supporting_experiments": [m["checkpoint_id"] for m in x9a_cl[:4]] or ["X9A_DISC_A13"],
            "known_confounds": ["Memorized training catalog + halted class imbalance + stale evidence shortcut."],
            "integration_recommendation": "DO NOT INTEGRATE. Guarded permanently by I09, A18, L11, C01-C16.",
        },
        {
            "capability_id": "CAP-HEXCORE-D20-D23-TESTERS",
            "mechanism": "Policy Observability, Two-Class Stopping Balance, Bellman Acquisition, Semigroup Barrier, DTSG Stack, D23 n_eff",
            "status": "TEST_INFRASTRUCTURE",
            "source_branch": "HEXCORE / GAUNTLET v3.0 (A18, L11, C15, D12, C16, I09)",
            "supporting_experiments": ["gauntlet/selfcheck.py", "tests/test_gauntlet_v3_knowledge_extraction.py"],
            "known_confounds": ["Analytical mathematical barriers & synthetic unit verification; neural learnability tested separately."],
            "integration_recommendation": "Active in permanent GAUNTLET v3.0 73-tester suite.",
        },
    ]
    return {
        "schema": "gauntlet-capability-registry-v3",
        "entries_count": len(entries),
        "entries": entries,
        "findings_count_linked": findings_payload.get("findings_count", 0),
    }


class ModelResearchAtlas:
    """Incremental Research Atlas linking models, parameters, architectures, findings & historical lineage."""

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
        """Incrementally merge campaign evidence without rebuilding history from scratch."""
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

        existing_fids = {f.get("claim") for f in self.state["findings"]}
        for f in findings_payload.get("findings", ()):
            if f.get("claim") not in existing_fids:
                self.state["findings"].append(f)
                existing_fids.add(f.get("claim"))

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
