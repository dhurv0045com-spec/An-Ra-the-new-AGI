"""GAUNTLET-DIA evaluator: 10 developmental metrics (A..J) & preregistered gates."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from experiments.dia import DIA_BRANCH, DIA_PROTOCOL_ID


def _mean(vals: list[float]) -> float:
    return sum(vals) / float(len(vals)) if vals else 0.0


def score_gauntlet_dia(results: dict[str, Any]) -> dict[str, Any]:
    """Compute all 10 developmental metrics (A..J) and strict preregistered promotion verdicts."""
    f1 = results["F1_transfer"]
    f2 = results["F2_active_teacher"]
    f3 = results["F3_growth"]
    f4 = results["F4_metacog"]

    # F1 Gate: DIA-0 reaches 90% on Stage 4 in <=60% updates of from-scratch AND extra-FLOPs
    # across canonical & reversed orders, retains >=85% on S1..S3, and bridge beats flat >=+30pp.
    dia_u = _mean(f1["summary"]["dia0"]["s4_steps_to_90"])
    scr_u = _mean(f1["summary"]["from_scratch"]["s4_steps_to_90"])
    ext_u = _mean(f1["summary"]["extra_flops_control"]["s4_steps_to_90"])
    dia_ret = _mean(f1["summary"]["dia0"]["retention_s1_s3"])
    ren_dia = _mean(f1["summary"]["dia0"]["s4_renamed_acc"])
    ren_flat = _mean(f1["summary"]["flat_continual"]["s4_renamed_acc"])
    ratio_vs_scratch = dia_u / max(1.0, scr_u)
    ratio_vs_extra = dia_u / max(1.0, ext_u)
    f1_pass = (
        f1["summary"]["dia0"]["s4_reached_90_rate"] >= 1.0
        and ratio_vs_scratch <= 0.60
        and ratio_vs_extra <= 0.60
        and dia_ret >= 0.85
        and (ren_dia - ren_flat) >= 0.30
    )

    # F2 Gate: bayesian_eig beats BOTH random AND passive by >=+15pp at matched budget K=2!
    eig_k2 = float(f2["summary"]["bayesian_eig"]["by_budget"]["2"])
    rnd_k2 = float(f2["summary"]["random"]["by_budget"]["2"])
    pas_k2 = float(f2["summary"]["passive"]["by_budget"]["2"])
    f2_pass = (eig_k2 - rnd_k2) >= 0.15 and (eig_k2 - pas_k2) >= 0.15

    # F3 Gate: immediate preservation >=99% (max_diff < 1e-4), expanded beats fixed small,
    # and uses fewer lifetime FLOPs than fixed large at >=95% of fixed large final acc.
    max_diff = max(f3["summary"]["expanded"]["max_preservation_diff"])
    pres_ok = max_diff < 1e-4
    exp_acc = float(f3["summary"]["expanded"]["final_mean_acc"])
    sml_acc = float(f3["summary"]["fixed_small"]["final_mean_acc"])
    lrg_acc = float(f3["summary"]["fixed_large"]["final_mean_acc"])
    exp_flops = float(f3["summary"]["expanded"]["lifetime_gflops"])
    lrg_flops = float(f3["summary"]["fixed_large"]["lifetime_gflops"])
    f3_pass = pres_ok and (exp_acc > sml_acc + 0.05) and (exp_flops < lrg_flops) and (exp_acc >= lrg_acc - 0.05)

    # F4 Gate: paired counterfactual >=70% across seeds & >=+10pp above always-ACT with lower regret,
    # AND belief revision >=90% with <=5% collateral forgetting.
    mc_pair = float(f4["summary"]["metacog"]["paired_both_correct_mean"])
    mc_min = float(f4["summary"]["metacog"]["paired_both_correct_min"])
    act_pair = float(f4["summary"]["always_act"]["paired_both_correct_mean"])
    mc_regret = float(f4["summary"]["metacog"]["utility_regret_mean"])
    act_regret = float(f4["summary"]["always_act"]["utility_regret_mean"])
    rev_acc = float(f4["summary"]["belief_revision"]["revised_skill_acc_mean"])
    rev_col = float(f4["summary"]["belief_revision"]["collateral_forgetting_mean"])
    f4_pass = (
        mc_min >= 0.70
        and (mc_pair - act_pair) >= 0.10
        and mc_regret < act_regret
        and rev_acc >= 0.90
        and rev_col <= 0.05
    )

    metrics_aj = {
        "A_acquisition_efficiency_s4_steps": {
            "dia0": round(dia_u, 2),
            "from_scratch": round(scr_u, 2),
            "extra_flops_control": round(ext_u, 2),
        },
        "B_knowledge_retention_s1_s3": {
            "dia0": round(dia_ret, 4),
            "plain_continual": round(_mean(f1["summary"]["plain_continual"]["retention_s1_s3"]), 4),
            "replay_only": round(_mean(f1["summary"]["replay_only"]["retention_s1_s3"]), 4),
            "flat_continual": round(_mean(f1["summary"]["flat_continual"]["retention_s1_s3"]), 4),
        },
        "C_transfer_efficiency_ratio": {
            "dia0_vs_from_scratch": round(ratio_vs_scratch, 4),
            "dia0_vs_extra_flops": round(ratio_vs_extra, 4),
        },
        "D_compositional_development_s4_acc": {
            "dia0": round(_mean(f1["summary"]["dia0"]["s4_final_acc"]), 4),
            "dia0_renamed_bridge": round(ren_dia, 4),
            "flat_renamed": round(ren_flat, 4),
            "episodic_only": round(_mean(f1["summary"]["episodic_only"]["s4_final_acc"]), 4),
        },
        "E_learning_acceleration_order_gap": {
            "canonical_s4_steps": round(_mean(f1["summary"]["dia0_canonical"]["s4_steps_to_90"]), 2),
            "reversed_s4_steps": round(_mean(f1["summary"]["dia0_reversed"]["s4_steps_to_90"]), 2),
        },
        "F_autonomous_learning_k2_post_teacher": {
            "bayesian_eig": round(eig_k2, 4),
            "learning_progress": round(float(f2["summary"]["learning_progress"]["by_budget"]["2"]), 4),
            "naive_entropy": round(float(f2["summary"]["naive_entropy"]["by_budget"]["2"]), 4),
            "random": round(rnd_k2, 4),
            "passive": round(pas_k2, 4),
            "oracle_teacher": round(float(f2["summary"]["oracle_teacher"]["by_budget"]["2"]), 4),
        },
        "G_correction_and_belief_revision": {
            "revised_skill_acc": round(rev_acc, 4),
            "collateral_forgetting": round(rev_col, 4),
        },
        "H_resource_efficiency_gflops": {
            "fixed_small": round(float(f3["summary"]["fixed_small"]["lifetime_gflops"]), 4),
            "expanded": round(exp_flops, 4),
            "fixed_large": round(lrg_flops, 4),
        },
        "I_structural_development": {
            "max_preservation_diff": max_diff,
            "expanded_final_acc": round(exp_acc, 4),
            "fixed_small_final_acc": round(sml_acc, 4),
            "fixed_large_final_acc": round(lrg_acc, 4),
        },
        "J_developmental_stability": {
            "dia0_s1_s3_min_retention": round(min(f1["summary"]["dia0"]["retention_s1_s3"]), 4),
            "metacog_paired_both_correct": round(mc_pair, 4),
            "metacog_utility_regret": round(mc_regret, 4),
        },
    }

    gates = {
        "F1_transfer": {
            "verdict": "PROMOTE" if f1_pass else "HOLD_OR_REJECT",
            "passed": bool(f1_pass),
            "checks": {
                "ratio_vs_scratch_le_0.60": round(ratio_vs_scratch, 4),
                "ratio_vs_extra_flops_le_0.60": round(ratio_vs_extra, 4),
                "retention_ge_0.85": round(dia_ret, 4),
                "renamed_bridge_gain_ge_0.30": round(ren_dia - ren_flat, 4),
            },
        },
        "F2_active_teacher": {
            "verdict": "PROMOTE" if f2_pass else "HOLD_OR_REJECT",
            "passed": bool(f2_pass),
            "checks": {
                "eig_minus_random_ge_0.15": round(eig_k2 - rnd_k2, 4),
                "eig_minus_passive_ge_0.15": round(eig_k2 - pas_k2, 4),
            },
        },
        "F3_growth": {
            "verdict": "PROMOTE" if f3_pass else "HOLD_OR_REJECT",
            "passed": bool(f3_pass),
            "checks": {
                "max_preservation_diff_lt_1e-4": max_diff,
                "expanded_minus_small_gt_0.05": round(exp_acc - sml_acc, 4),
                "expanded_flops_lt_large": round(exp_flops - lrg_flops, 4),
                "expanded_minus_large_ge_-0.05": round(exp_acc - lrg_acc, 4),
            },
        },
        "F4_metacog": {
            "verdict": "PROMOTE" if f4_pass else "HOLD_OR_REJECT",
            "passed": bool(f4_pass),
            "checks": {
                "paired_min_ge_0.70": round(mc_min, 4),
                "paired_gain_vs_always_act_ge_0.10": round(mc_pair - act_pair, 4),
                "regret_lt_always_act": round(mc_regret - act_regret, 4),
                "belief_revision_ge_0.90": round(rev_acc, 4),
                "collateral_forgetting_le_0.05": round(rev_col, 4),
            },
        },
    }

    payload = {
        "protocol_id": DIA_PROTOCOL_ID,
        "branch": DIA_BRANCH,
        "metrics_A_to_J": metrics_aj,
        "gates": gates,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["gauntlet_dia_sha256"] = digest
    return payload


__all__ = ["score_gauntlet_dia"]
