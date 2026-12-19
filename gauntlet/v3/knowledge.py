"""Scientific Knowledge Extraction Engine: findings, multi-metric trade-offs, exploratory alerts & handoffs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from gauntlet.contracts import EvidenceLevel, FailureClass
from .statistics import crossed_seed_parent_bootstrap


@dataclass(frozen=True, slots=True)
class ScientificFinding:
    """Structured 10-field scientific finding preserving trade-offs, uncertainty & falsification criteria."""

    finding_id: str
    claim: str
    evidence_level: EvidenceLevel
    failure_class: FailureClass | None
    supporting_evidence: dict[str, Any]
    relevant_control: str
    effect_magnitude: dict[str, Any]
    uncertainty: dict[str, Any]
    alternative_explanations: tuple[str, ...]
    known_limitations: tuple[str, ...]
    confidence: str  # HIGH | MEDIUM | LOW | EXPLORATORY_ONLY
    falsification_conditions: tuple[str, ...]
    recommended_next_investigation: str
    is_exploratory: bool = False
    tradeoffs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence_level"] = self.evidence_level.value
        d["failure_class"] = self.failure_class.value if self.failure_class is not None else None
        return d


def _paired(rows, control, treatment, split):
    """Keep parents aligned across seeds. Never infer a missing observation."""
    arms = {control: {}, treatment: {}}
    for model in rows:
        name = model.get("treatment")
        if model.get("generation") != "V9.1" or name not in arms:
            continue
        seed = model.get("seed")
        if seed is None or seed in arms[name]:
            raise ValueError("missing or ambiguous seed")
        arms[name][seed] = model
    left, right = arms.values()
    if not left or not right:
        return None
    if left.keys() != right.keys():
        raise ValueError("unmatched seeds")
    seeds = sorted(left)
    scores = []
    matrix = []
    parents = None
    for seed in seeds:
        pair = []
        for model in (left[seed], right[seed]):
            ds = model.get("decision_scores") or {}
            pair.append(ds if split == "pooled" else ds.get("by_split", {}).get(split, {}))
        a, b = [s.get("parent_joint_outcomes", {}) for s in pair]
        if not a or a.keys() != b.keys() or (parents is not None and parents != a.keys()):
            raise ValueError("incomplete or unequal parent roster")
        parents = a.keys()
        matrix.append([int(b[k]) - int(a[k]) for k in sorted(a)])
        scores.append(pair)

    distinct = {s.get("distinct_pairs", len(parents)) for pair in scores for s in pair}
    if len(distinct) != 1:
        raise ValueError("inconsistent unique-pair counts")
    n_unique = distinct.pop()
    effect = crossed_seed_parent_bootstrap(matrix)
    if n_unique != len(parents):
        effect.update(status="SUPPRESSED_REPEATED_PROMPTS", ci95=None,
                      note="Repeated prompt pairs cannot be resampled as independent parents.")
    metrics = {}
    for key in ("query_recall", "abstain_recall", "mean_regret_cents"):
        if all(s.get(key) is not None for pair in scores for s in pair):
            c, t = [sum(s[key] for s in arm) / len(seeds) for arm in zip(*scores)]
            metrics[key] = {"control": c, "treatment": t, "delta": t - c}
    if all("equal_pair_weight" in s for pair in scores for s in pair):
        for metric in ("joint_accuracy", "query_recall"):
            c, t = [sum(s["equal_pair_weight"][metric] for s in arm) / len(seeds) for arm in zip(*scores)]
            metrics["equal_weight_" + metric] = {"control": c, "treatment": t, "delta": t - c}
    return {"shared_seeds": seeds, "distinct_pairs": n_unique, "split": split, "delta_joint_rate": effect["mean"],
            "parents_per_seed": len(parents), "joint_uncertainty": effect, "metrics": metrics,
            "gains": sum(row.count(1) for row in matrix), "losses": sum(row.count(-1) for row in matrix)}


def extract_campaign_knowledge(
    evaluated_models: Sequence[Mapping[str, Any]],
    *,
    historical_summaries: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Report only observations from this cohort. History has its own ledger."""
    comparisons, gaps, findings = {}, {}, []
    for control, treatment in (("numeric", "value"), ("value", "byte_value"), ("value", "raw")):
        for split in ("pooled", "fresh", "seen"):
            key = f"V9.1_{treatment}_vs_{control}" + ("" if split == "pooled" else "_" + split)
            try:
                result = _paired(evaluated_models, "core:" + control, "core:" + treatment, split)
            except ValueError as error:
                gaps[key] = str(error)
                continue
            if result is None:
                continue
            comparisons[key] = result
            changes = [f"joint {100 * result['delta_joint_rate']:+.1f} pp"]
            for metric, item in result["metrics"].items():
                value = item["delta"]
                changes.append(f"regret {value:+.3f} cents" if metric == "mean_regret_cents"
                               else f"{metric} {100 * value:+.1f} pp")
            claim = (f"{treatment} minus {control} on {split} stakes "
                     f"(seeds {result['shared_seeds']}, {result['parents_per_seed']} pairs each, {result['distinct_pairs']} distinct). "
                     + ", ".join(changes) + ".")
            findings.append(ScientificFinding(
                finding_id=key, claim=claim, evidence_level=EvidenceLevel.OBSERVED_ASSOCIATION,
                failure_class=None, supporting_evidence={"comparison": key, "seeds": result["shared_seeds"]},
                relevant_control=control, effect_magnitude=result["metrics"] | {"delta_joint_rate": result["delta_joint_rate"]},
                uncertainty=result["joint_uncertainty"], alternative_explanations=("Seed or stake selection",),
                known_limitations=("Exploratory checkpoint comparison. Seed labels alone do not prove independence.",),
                confidence="EXPLORATORY_ONLY", is_exploratory=True,
                falsification_conditions=("Sign reverses on matched independent seeds or worlds.",),
                recommended_next_investigation="Check per-stake results and held-out matched seeds.",
            ).to_dict())

    return {"schema": "gauntlet-scientific-findings-v3.1", "findings_count": len(findings),
            "findings": findings, "pairwise_comparisons": comparisons, "comparison_gaps": gaps,
            "recommendations": {"Elendril": sorted({f["recommended_next_investigation"] for f in findings}),
                                "Palantiri": [f"{key} blocked by {why}" for key, why in gaps.items()]}}
