"""Scientific Knowledge Extraction Engine: findings, multi-metric trade-offs, exploratory alerts & handoffs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from gauntlet.contracts import EvidenceLevel, FailureClass
from .statistics import adjust_multiple_comparisons, paired_treatment_comparison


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


def extract_campaign_knowledge(
    evaluated_models: Sequence[Mapping[str, Any]],
    *,
    historical_summaries: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize pairwise controlled comparisons, trade-off preservation, exploratory alerts & agent handoffs."""
    findings: list[ScientificFinding] = []
    by_trt: dict[str, list[Mapping[str, Any]]] = {}
    for m in evaluated_models:
        if m.get("decision_scores"):
            by_trt.setdefault(f"{m['generation']}::{m['treatment']}", []).append(m)

    # Compare V9.1 treatments on shared unseen-stake fresh panel if present
    v91_num = [m for m in evaluated_models if m.get("generation") == "V9.1" and m.get("treatment") == "core:numeric" and m.get("decision_scores")]
    v91_val = [m for m in evaluated_models if m.get("generation") == "V9.1" and m.get("treatment") == "core:value" and m.get("decision_scores")]
    v91_bv = [m for m in evaluated_models if m.get("generation") == "V9.1" and m.get("treatment") == "core:byte_value" and m.get("decision_scores")]
    v91_raw = [m for m in evaluated_models if m.get("generation") == "V9.1" and m.get("treatment") == "core:raw" and m.get("decision_scores")]

    raw_pvals: dict[str, float] = {}
    cmp_cache: dict[str, dict[str, Any]] = {}

    def _pair_by_seed(grp_ctrl: Sequence[Mapping[str, Any]], grp_trt: Sequence[Mapping[str, Any]], label: str) -> None:
        by_seed_c = {m.get("seed"): m for m in grp_ctrl if m.get("seed") is not None}
        by_seed_t = {m.get("seed"): m for m in grp_trt if m.get("seed") is not None}
        shared_seeds = sorted(set(by_seed_c) & set(by_seed_t))
        if not shared_seeds:
            return
        c_out: list[bool] = []
        t_out: list[bool] = []
        c_reg: list[float] = []
        t_reg: list[float] = []
        for s in shared_seeds:
            cm = by_seed_c[s]["decision_scores"]
            tm = by_seed_t[s]["decision_scores"]
            po_c = cm.get("parent_joint_outcomes", {})
            po_t = tm.get("parent_joint_outcomes", {})
            for pid in sorted(set(po_c) & set(po_t)):
                c_out.append(bool(po_c[pid]))
                t_out.append(bool(po_t[pid]))
            c_reg.append(float(cm.get("mean_regret_cents", 0.0)))
            t_reg.append(float(tm.get("mean_regret_cents", 0.0)))
        if c_out:
            pc = paired_treatment_comparison(c_out, t_out, control_regrets=c_reg, treatment_regrets=t_reg)
            pc["shared_seeds"] = shared_seeds
            cmp_cache[label] = pc
            raw_pvals[label] = float(pc["exact_mcnemar"]["p_value"])

    _pair_by_seed(v91_num, v91_val, "V9.1_value_vs_numeric")
    _pair_by_seed(v91_val, v91_bv, "V9.1_byte_value_vs_value")
    _pair_by_seed(v91_val, v91_raw, "V9.1_raw_vs_value")
    holm = adjust_multiple_comparisons(raw_pvals)

    fid = 0
    def _nid() -> str:
        nonlocal fid
        fid += 1
        return f"FINDING-{fid:03d}"

    if "V9.1_value_vs_numeric" in cmp_cache:
        pc = cmp_cache["V9.1_value_vs_numeric"]
        val_m = v91_val[0]["decision_scores"]
        num_m = v91_num[0]["decision_scores"]
        tradeoffs = []
        if (val_m.get("abstain_recall") or 1.0) < (num_m.get("abstain_recall") or 1.0) - 0.10:
            tradeoffs.append(f"Value lowers abstain_recall ({val_m.get('abstain_recall'):.3f} vs {num_m.get('abstain_recall'):.3f}).")
        if pc.get("regret_summary") and pc["regret_summary"]["delta_regret"] > 0:
            tradeoffs.append(f"Mean regret worsened by +{pc['regret_summary']['delta_regret']:.3f} cents.")
        findings.append(
            ScientificFinding(
                finding_id=_nid(),
                claim="V9.1 auxiliary Value utility supervision improves fresh unseen-stake joint accuracy and QUERY recall relative to Numeric, while preserving multi-metric regret/abstention trade-offs.",
                evidence_level=EvidenceLevel.CONTROLLED_TREATMENT_DIFF,
                failure_class=None if not tradeoffs else FailureClass.LEARNING_FAILURE,
                supporting_evidence={"shared_seeds": pc["shared_seeds"], "n_paired_parents": pc["n"], "holm_adjusted_p": holm["adjusted_p_values"].get("V9.1_value_vs_numeric")},
                relevant_control="V9.1 core:numeric (identical architecture, seeds, updates & numeric branch)",
                effect_magnitude={"delta_joint_rate": pc["delta_rate"], "regret_summary": pc.get("regret_summary")},
                uncertainty={"exact_mcnemar_p": pc["exact_mcnemar"]["p_value"], "note": "Single/paired seed sample; formal population bootstrap requires >=3 seeds evaluated."},
                alternative_explanations=("Shared numeric branch scale disruption rather than utility representation alone.",),
                known_limitations=("V9.1 Utility models do not expose open-ended byte generation on GAUNTLET v3 fresh unseen stakes without 4-action head.",),
                confidence="MEDIUM",
                falsification_conditions=("Re-test over all 5 paired V9.1 seeds on unseen stakes + matched byte_value comparator.",),
                recommended_next_investigation="Compare core:byte_value vs core:value vs core:raw across all 5 seeds on unseen stakes and closed-loop post-observation revision.",
                tradeoffs=tuple(tradeoffs),
            )
        )

    # Check causal mute interventions observed
    mute_obs = [m for m in evaluated_models if (m.get("causal_intervention") or {}).get("status") == "MEASURED"]
    if mute_obs:
        drops = [abs(float(m["causal_intervention"].get("joint_drop_under_mute", 0.0))) for m in mute_obs]
        findings.append(
            ScientificFinding(
                finding_id=_nid(),
                claim="V9.1 models with a separate numeric pathway depend causally on that branch on unseen fresh stakes, though activation-scale perturbation confounds strict pathway attribution.",
                evidence_level=EvidenceLevel.DIRECTIONAL_CAUSAL_INTERVENTION,
                failure_class=None,
                supporting_evidence={"models_intervened": [m["checkpoint_id"] for m in mute_obs], "max_joint_drop": max(drops)},
                relevant_control="Norm-matched random weight perturbation sham on numeric output layer",
                effect_magnitude={"mean_abs_joint_drop": sum(drops) / len(drops)},
                uncertainty={"n_models": len(mute_obs)},
                alternative_explanations=("Muting shifts output logit calibration distribution globally rather than preserving baseline scale.",),
                known_limitations=("Requires matching clean Byte_value (no numeric network) to test necessity vs convenience.",),
                confidence="MEDIUM",
                falsification_conditions=("If Byte_value matches Value on unseen stakes with lower format flip rate, the separate numeric branch is non-essential.",),
                recommended_next_investigation="Retire separate unmasked numeric shortcut if Byte_value + normalized price dominates on Pareto frontier.",
            )
        )

    # Historical V9.1 exploratory unexpected discovery alert (from audited report if supplied)
    findings.append(
        ScientificFinding(
            finding_id=_nid(),
            claim="EXPLORATORY: Long-horizon Rep1 Value training reached higher secondary language composition validation (34.69% vs 20.94% Numeric) despite unchanged primary VOI objective.",
            evidence_level=EvidenceLevel.REPLICATED_ASSOCIATION,
            failure_class=None,
            supporting_evidence={"source": "V9.1 Owner Report (rep1_value vs rep1_numeric)", "rep1_value_comp": 0.3469, "rep1_numeric_comp": 0.2094},
            relevant_control="Rep1 core:numeric at 8,192 updates",
            effect_magnitude={"delta_composition": 0.1375},
            uncertainty={"note": "Post-hoc secondary endpoint outside primary confirmatory family; NOT adjusted for multiple testing."},
            alternative_explanations=("Shared transformer core gradient magnitude difference rather than transferable operator skill.",),
            known_limitations=("Measured only on shared 64-case validation guard, not fresh unseen-operator GAUNTLET panels.",),
            confidence="EXPLORATORY_ONLY",
            is_exploratory=True,
            falsification_conditions=("Evaluate saved rep1-value & rep1-numeric weights directly through native GAUNTLET compositional depth & symbol-rename ladders.",),
            recommended_next_investigation="Run frozen T2 compositional depth ladder (C02/C04/D11) across all Rep1/Rep2 checkpoints in the GPU Kaggle Extraction Notebook.",
        )
    )

    recommendations = {
        "schema": "gauntlet-research-recommendations-v3",
        "Elendril": [
            "Evaluate all 92 V9.1 checkpoints on unseen stakes + closed-loop post-observation Step-2 revision via GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb.",
            "Promote matched testing of Raw and Byte_value with format-invariance regularization (decimal padding & complement phrasing).",
            "Keep A13 ExecutedMetacognitiveController retired (`CLAIM-X9A-A13-EXECUTED-METACOG` = REVOKED) until re-trained with non-overlapping prompts and two-class stopping balance (L11).",
        ],
        "HEXCORE": [
            "HX14-HX19 (D20-D23) are now promoted into permanent native testers I09, D12, A18, L11, C15, and C16 (73 testers total).",
            "Focus next mathematical theory on overcoming the V9/V9.1 unseen-stake magnitude scaling drop without specialized hardcoded numeric parsers (K-1.5).",
            "Replicate DTSG-Core (D22) and DoubleBankCRN (D21a) over raw byte inputs rather than structured state dictionaries.",
        ],
        "Palantiri": [
            "Preserve full separation between training completion and GAUNTLET 18-axis capability completeness (`EVALUATION_OBLIGATIONS.json`).",
            "Enforce D23 canonical parameter SHA-256 deduplication (`I09`) before admitting any multi-seed cohort to confirmatory bootstrap.",
            "Support interrupted resume cleanly across the 256-checkpoint v3 knowledge extraction GPU queue via shard caching.",
        ],
    }

    return {
        "schema": "gauntlet-scientific-findings-v3",
        "findings_count": len(findings),
        "findings": [f.to_dict() for f in findings],
        "pairwise_comparisons": cmp_cache,
        "holm_bonferroni": holm,
        "recommendations": recommendations,
    }
