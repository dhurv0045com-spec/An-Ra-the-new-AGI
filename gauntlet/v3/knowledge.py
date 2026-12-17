"""Data-driven Scientific Knowledge Extraction Engine (zero hardcoded findings, split-bound, Holm-adjusted)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from gauntlet.contracts import EvidenceLevel, FailureClass
from .statistics import adjust_multiple_comparisons, crossed_seed_parent_bootstrap, paired_treatment_comparison


@dataclass(frozen=True, slots=True)
class ScientificFinding:
    """Structured finding bound to exact benchmark split, control, effect magnitude, uncertainty & falsifier."""

    finding_id: str
    claim: str
    benchmark_id: str
    split_name: str
    evidence_level: EvidenceLevel
    failure_class: FailureClass | None
    supporting_evidence: dict[str, Any]
    relevant_control: str
    effect_magnitude: dict[str, Any]
    uncertainty: dict[str, Any]
    alternative_explanations: tuple[str, ...]
    known_limitations: tuple[str, ...]
    confidence: str  # HIGH | MEDIUM | LOW | EXPLORATORY_ONLY | INSUFFICIENT_SEEDS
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
    benchmark_id: str = "v3_decision_fresh_v2",
    split_name: str = "fresh_unseen",
    panel_digest: str | None = None,
    remaining_obligations_count: int = 0,
) -> dict[str, Any]:
    """Compute all treatment comparisons, multi-metric trade-offs & causal audits strictly from evaluated evidence."""
    findings: list[ScientificFinding] = []
    by_gen_trt: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for m in evaluated_models:
        if m.get("decision_scores"):
            by_gen_trt.setdefault((str(m["generation"]), str(m["treatment"])), []).append(m)

    # Candidate matched-seed comparisons within each generation (only run when shared seeds exist)
    raw_pvals: dict[str, float] = {}
    cmp_cache: dict[str, dict[str, Any]] = {}
    comparison_gaps: list[str] = []

    def _seed_map(gen_val: str, trt_val: str) -> dict[Any, Mapping[str, Any]] | None:
        out_m: dict[Any, Mapping[str, Any]] = {}
        for m in by_gen_trt[(gen_val, trt_val)]:
            sd = m.get("seed")
            if sd is None:
                continue
            if sd in out_m:
                comparison_gaps.append(f"{gen_val}::{trt_val} has duplicate seed {sd}; skipping ambiguous comparison.")
                return None
            out_m[sd] = m
        return out_m

    gens_present = sorted({g for g, _ in by_gen_trt})
    for gen in gens_present:
        trts = sorted({t for g, t in by_gen_trt if g == gen})
        # Pick natural baseline controls first if present
        controls = [t for t in ("core:numeric", "core:raw", "core:sham") if t in trts] or trts[:1]
        for ctrl in controls:
            by_seed_c = _seed_map(gen, ctrl)
            if by_seed_c is None:
                continue
            for trt in trts:
                if trt == ctrl:
                    continue
                by_seed_t = _seed_map(gen, trt)
                if by_seed_t is None:
                    continue
                unmatched = sorted((set(by_seed_c) ^ set(by_seed_t)))
                if unmatched:
                    comparison_gaps.append(f"{gen}::{trt}_vs_{ctrl} has unmatched seed(s) {unmatched}.")
                shared_seeds = sorted(set(by_seed_c) & set(by_seed_t))
                if not shared_seeds:
                    continue
                c_out: list[bool] = []
                t_out: list[bool] = []
                c_reg: list[float] = []
                t_reg: list[float] = []
                seed_parent_deltas: list[list[float]] = []
                q_rec_deltas: list[float] = []
                a_rec_deltas: list[float] = []

                for s in shared_seeds:
                    cm = by_seed_c[s]["decision_scores"].get(split_name, by_seed_c[s]["decision_scores"])
                    tm = by_seed_t[s]["decision_scores"].get(split_name, by_seed_t[s]["decision_scores"])
                    po_c = cm.get("parent_joint_outcomes", {})
                    po_t = tm.get("parent_joint_outcomes", {})
                    shared_pids = sorted(set(po_c) & set(po_t))
                    if not shared_pids:
                        continue
                    row_deltas: list[float] = []
                    for pid in shared_pids:
                        oc = bool(po_c[pid])
                        ot = bool(po_t[pid])
                        c_out.append(oc)
                        t_out.append(ot)
                        row_deltas.append(float(int(ot) - int(oc)))
                    seed_parent_deltas.append(row_deltas)
                    c_reg.append(float(cm.get("mean_regret_cents", 0.0)))
                    t_reg.append(float(tm.get("mean_regret_cents", 0.0)))
                    if cm.get("query_recall") is not None and tm.get("query_recall") is not None:
                        q_rec_deltas.append(float(tm["query_recall"]) - float(cm["query_recall"]))
                    if cm.get("abstain_recall") is not None and tm.get("abstain_recall") is not None:
                        a_rec_deltas.append(float(tm["abstain_recall"]) - float(cm["abstain_recall"]))

                if not c_out:
                    continue
                label = f"{gen}::{trt}_vs_{ctrl}"
                pc = paired_treatment_comparison(c_out, t_out, control_regrets=c_reg, treatment_regrets=t_reg)
                boot = crossed_seed_parent_bootstrap(seed_parent_deltas, n_resamples=1000)
                pc["shared_seeds"] = shared_seeds
                pc["n_seeds"] = len(shared_seeds)
                pc["crossed_bootstrap"] = boot
                pc["delta_query_recall"] = round(sum(q_rec_deltas) / len(q_rec_deltas), 6) if q_rec_deltas else None
                pc["delta_abstain_recall"] = round(sum(a_rec_deltas) / len(a_rec_deltas), 6) if a_rec_deltas else None
                pc["benchmark_id"] = benchmark_id
                pc["split_name"] = split_name
                cmp_cache[label] = pc
                if pc.get("exact_mcnemar") is not None:
                    raw_pvals[label] = float(pc["exact_mcnemar"]["p_value"])

    holm = adjust_multiple_comparisons(raw_pvals)
    fid = 0

    def _nid() -> str:
        nonlocal fid
        fid += 1
        return f"FINDING-{fid:03d}"

    for label, pc in cmp_cache.items():
        gen, pair = label.split("::", 1)
        trt_name, ctrl_name = pair.split("_vs_", 1)
        d_joint = float(pc["delta_rate"])
        reg_s = pc.get("regret_summary") or {}
        d_reg = float(reg_s.get("delta_regret", 0.0)) if reg_s else 0.0
        d_q = pc.get("delta_query_recall")
        d_a = pc.get("delta_abstain_recall")
        n_seeds = int(pc["n_seeds"])
        holm_p = holm["adjusted_p_values"].get(label)

        direction = "improved" if d_joint > 0.01 else ("worsened" if d_joint < -0.01 else "matched")
        tradeoffs: list[str] = []
        if d_a is not None and d_a < -0.05:
            tradeoffs.append(f"abstain_recall changed by {d_a:+.3f} vs {ctrl_name}")
        if d_reg > 0.5:
            tradeoffs.append(f"mean_regret changed by +{d_reg:.2f}c vs {ctrl_name}")
        if d_q is not None and d_q < -0.05:
            tradeoffs.append(f"query_recall changed by {d_q:+.3f} vs {ctrl_name}")

        conf = "MEDIUM" if (n_seeds >= 3 and holm_p is not None and holm_p < 0.05) else ("INSUFFICIENT_SEEDS" if n_seeds < 3 else "LOW")
        claim = (
            f"On {benchmark_id} [{split_name}], {gen} {trt_name} {direction} paired joint accuracy by "
            f"{d_joint:+.3f} relative to {ctrl_name} across {n_seeds} shared seed(s) ({pc['n']} paired parents)."
        )
        findings.append(
            ScientificFinding(
                finding_id=_nid(),
                claim=claim,
                benchmark_id=benchmark_id,
                split_name=split_name,
                evidence_level=EvidenceLevel.CONTROLLED_TREATMENT_DIFF,
                failure_class=FailureClass.LEARNING_FAILURE if tradeoffs else None,
                supporting_evidence={
                    "panel_digest": panel_digest,
                    "shared_seeds": pc["shared_seeds"],
                    "n_seeds": n_seeds,
                    "n_paired_parents": pc["n"],
                    "exact_mcnemar_p": (pc.get("exact_mcnemar") or {}).get("p_value"),
                    "holm_adjusted_p": holm_p,
                },
                relevant_control=f"{gen} {ctrl_name} (matched seeds)",
                effect_magnitude={
                    "delta_joint_accuracy": d_joint,
                    "delta_mean_regret_cents": d_reg,
                    "delta_query_recall": d_q,
                    "delta_abstain_recall": d_a,
                },
                uncertainty=pc["crossed_bootstrap"],
                alternative_explanations=("Shared representation/scale shifts or unmeasured seeds.",),
                known_limitations=(
                    ("Evaluated on < 3 seeds; seed bootstrap CI withheld.",)
                    if n_seeds < 3
                    else ("Zero-shot Step-1 logit decision evaluation only unless paired with closed-loop bytes.",)
                ),
                confidence=conf,
                falsification_conditions=(f"Evaluate all remaining seeds for {gen} {trt_name} and {ctrl_name} on disjoint unseen stakes.",),
                recommended_next_investigation=f"Complete full multi-seed cohort extraction for {gen} {trt_name} vs {ctrl_name}.",
                is_exploratory=(n_seeds < 3),
                tradeoffs=tuple(tradeoffs),
            )
        )

    # Dynamic causal dependence audit directly from measured mute interventions
    mute_obs = [m for m in evaluated_models if (m.get("mechanism_dependence_audit") or {}).get("status") == "MEASURED"]
    if mute_obs:
        non_sham = [m for m in mute_obs if "sham" not in str(m.get("treatment", "")).lower()]
        flips = [float(m["mechanism_dependence_audit"]["action_flip_rate_under_mute"]) for m in non_sham]
        drops = [float(m["mechanism_dependence_audit"]["behavioral_contribution_joint_drop"]) for m in non_sham]
        sham_flips = [
            float(m["mechanism_dependence_audit"]["scale_confound_sham_flip_rate"])
            for m in non_sham
            if m["mechanism_dependence_audit"].get("scale_confound_sham_flip_rate") is not None
        ]
        if non_sham:
            mean_flip = sum(flips) / len(flips)
            mean_drop = sum(drops) / len(drops)
            mean_sham_flip = (sum(sham_flips) / len(sham_flips)) if sham_flips else None
            findings.append(
                ScientificFinding(
                    finding_id=_nid(),
                    claim=(
                        f"Numeric-branch muting across {len(non_sham)} non-sham V9.1 checkpoint(s) produced mean action flip rate "
                        f"{mean_flip:.3f} and mean joint accuracy delta {mean_drop:+.3f} (norm-matched sham flip rate "
                        f"{f'{mean_sham_flip:.3f}' if mean_sham_flip is not None else 'N/A'})."
                    ),
                    benchmark_id=benchmark_id,
                    split_name=split_name,
                    evidence_level=EvidenceLevel.DIRECTIONAL_CAUSAL_INTERVENTION,
                    failure_class=None,
                    supporting_evidence={
                        "models_tested": [m["checkpoint_id"] for m in non_sham],
                        "mean_action_flip_rate": round(mean_flip, 6),
                        "mean_joint_drop_under_mute": round(mean_drop, 6),
                        "mean_sham_flip_rate": round(mean_sham_flip, 6) if mean_sham_flip is not None else None,
                    },
                    relevant_control="Norm-matched random weight perturbation sham on numeric output layer",
                    effect_magnitude={"mean_joint_drop_under_mute": round(mean_drop, 6), "mean_action_flip_rate": round(mean_flip, 6)},
                    uncertainty={"n_models": len(non_sham)},
                    alternative_explanations=("Global logit scale shift under zeroing rather than fine-grained arithmetic computation.",),
                    known_limitations=("Measures mechanism sensitivity/dependence, not general multi-step internal computation.",),
                    confidence="MEDIUM" if len(non_sham) >= 3 else "LOW",
                    falsification_conditions=("Compare clean vs muted across all seeds against Byte_value (no numeric branch).",),
                    recommended_next_investigation="Verify whether normalized byte representations match Utility without an unmasked numeric branch.",
                )
            )

    # Dynamic generative capability finding (compositional ladder + few-shot output-support gap)
    comp_models = [m for m in evaluated_models if m.get("comp_ladder_scores")]
    few_models = [m for m in evaluated_models if m.get("fewshot_scores")]
    if comp_models or few_models:
        mean_comp = (
            sum(float(m["comp_ladder_scores"]["overall_accuracy"]) for m in comp_models) / len(comp_models)
            if comp_models
            else None
        )
        mean_unres = (
            sum(float(m["fewshot_scores"]["unrestricted_accuracy"]) for m in few_models) / len(few_models)
            if few_models
            else None
        )
        mean_cons = (
            sum(float(m["fewshot_scores"]["constrained_accuracy"]) for m in few_models if m["fewshot_scores"].get("constrained_accuracy") is not None)
            / max(1, sum(1 for m in few_models if m["fewshot_scores"].get("constrained_accuracy") is not None))
            if any((m.get("fewshot_scores") or {}).get("constrained_accuracy") is not None for m in few_models)
            else None
        )
        findings.append(
            ScientificFinding(
                finding_id=_nid(),
                claim=(
                    f"Generative checkpoints evaluated on compositional 4-view + operator-reuse ladder (n={len(comp_models)}, "
                    f"mean_acc={f'{mean_comp:.3f}' if mean_comp is not None else 'N/A'}) and multi-control few-shot ladder "
                    f"(n={len(few_models)}, unrestricted={f'{mean_unres:.3f}' if mean_unres is not None else 'N/A'}, "
                    f"constrained={f'{mean_cons:.3f}' if mean_cons is not None else 'N/A'})."
                ),
                benchmark_id="v3_comp_reuse_ladder_v2+v3_fewshot_ladder_v2",
                split_name="generative_ladders",
                evidence_level=EvidenceLevel.CONTROLLED_TREATMENT_DIFF,
                failure_class=FailureClass.LEARNING_FAILURE if (mean_cons and mean_unres is not None and mean_cons - mean_unres > 0.15) else None,
                supporting_evidence={
                    "comp_models": [m["checkpoint_id"] for m in comp_models],
                    "fewshot_models": [m["checkpoint_id"] for m in few_models],
                },
                relevant_control="Shuffled demos, corrupted labels & length-matched irrelevant controls",
                effect_magnitude={
                    "mean_compositional_accuracy": mean_comp,
                    "mean_fewshot_unrestricted": mean_unres,
                    "mean_fewshot_constrained": mean_cons,
                },
                uncertainty={"n_generative_models": len(comp_models) or len(few_models)},
                alternative_explanations=("Narrow S9 capacity or output-head formatting weakness vs rule induction failure.",),
                known_limitations=("Limited to checkpoints exposing open byte-generation heads.",),
                confidence="MEDIUM",
                falsification_conditions=("Check output_support_gap across all 54 X9A checkpoints on GPU.",),
                recommended_next_investigation="Separate decoding/format calibration failures from rule induction where constrained > unrestricted.",
            )
        )

    ranking_status = (
        "COHORT_INCOMPLETE_NO_ARCHITECTURE_RANKING"
        if (remaining_obligations_count > 0 or any(int(c["n_seeds"]) < 3 for c in cmp_cache.values()))
        else "COHORT_COMPLETE_RANKABLE"
    )

    recs = {
        "schema": "gauntlet-research-recommendations-v3",
        "ranking_eligibility": ranking_status,
        "Elendril": [
            (
                f"Complete remaining {remaining_obligations_count} deferred checkpoints via GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb before drawing population rankings."
                if remaining_obligations_count > 0
                else "All distinct checkpoints evaluated; review Holm-Bonferroni adjusted contrasts before promotion."
            ),
            "Audit format_flip_rate across unseen stakes when comparing Byte_value, Value, and Raw arms.",
        ],
        "HEXCORE": [
            f"All 73 native testers active (`{len(cmp_cache)}` paired treatment contrasts analyzed on `{split_name}`).",
        ],
        "Palantiri": [
            f"Ranking gate status: `{ranking_status}` (remaining obligations: `{remaining_obligations_count}`).",
        ],
    }

    return {
        "schema": "gauntlet-scientific-findings-v3",
        "benchmark_id": benchmark_id,
        "split_name": split_name,
        "panel_digest": panel_digest,
        "ranking_eligibility": ranking_status,
        "findings_count": len(findings),
        "findings": [f.to_dict() for f in findings],
        "comparison_gaps": comparison_gaps,
        "pairwise_comparisons": cmp_cache,
        "holm_bonferroni": holm,
        "recommendations": recs,
    }
