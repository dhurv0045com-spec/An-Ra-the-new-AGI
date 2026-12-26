"""GAUNTLET-OP2 evaluator: 6 strict preregistered gates for Optimus-2 (branch BALAH)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from experiments.optimus2 import OP2_BRANCH, OP2_MODEL_NAME, OP2_PROTOCOL_ID


def score_gauntlet_op2(results: dict[str, Any]) -> dict[str, Any]:
    g1 = results["G1_latent_transfer"]
    g2 = results["G2_causal_dag_revision"]
    g3 = results["G3_noisy_active_teacher"]
    g4 = results["G4_compositional_growth"]
    g5 = results["G5_raw_parser_and_bridge"]
    g6 = results["G6_metacog"]

    g1_ok = (
        g1["s4_unseen_x_mean"] >= 0.90
        and g1["from_scratch_unseen_x_mean"] <= 0.10
        and g1["retention_s1_s3_mean"] >= 0.98
    )
    g2_ok = (
        g2["causal_parent_revised_mean"] >= 0.95
        and g2["causal_child16_zero_retrain_mean"] >= 0.95
        and g2["causal_child24_zero_retrain_mean"] >= 0.95
        and g2["causal_unrelated_collateral_mean"] <= 0.01
        and g2["local_override_child16_mean"] >= 0.95
        and g2["local_override_parent8_unchanged_mean"] >= 0.99
        and g2["local_override_sibling24_unchanged_mean"] >= 0.99
    )
    g3_ok = (
        (g3["eig_k3_clean_mean"] - g3["random_k3_clean_mean"]) >= 0.15
        and (g3["eig_k3_clean_mean"] - g3["passive_k3_clean_mean"]) >= 0.15
    )
    g4_ok = (
        g4["max_preservation_diff"] < 1e-4
        and (g4["expanded_final_mean"] - g4["fixed_small_final_mean"]) >= 0.30
        and g4["expanded_final_mean"] >= (g4["fixed_large_final_mean"] - 0.03)
        and g4["expanded_gflops"] < g4["fixed_large_gflops"]
    )
    g5_ok = (
        g5["raw_L2_acc_mean"] >= 0.90
        and g5["pad16_agreement_mean"] >= 0.999
        and g5["distractor_agreement_mean"] >= 0.98
        and g5["polarity_4to20_zeroshot_mean"] >= 0.90
    )
    g6_ok = (
        g6["paired_min"] >= 0.90
        and g6["utility_regret_mean"] < g6["always_act_regret_mean"]
    )

    gates = {
        "G1_latent_transfer_and_fewshot": {"verdict": "PROMOTE" if g1_ok else "HOLD_OR_REJECT", "passed": bool(g1_ok)},
        "G2_causal_dag_vs_local_override": {"verdict": "PROMOTE" if g2_ok else "HOLD_OR_REJECT", "passed": bool(g2_ok)},
        "G3_noisy_active_teacher": {"verdict": "PROMOTE" if g3_ok else "HOLD_OR_REJECT", "passed": bool(g3_ok)},
        "G4_compositional_growth": {"verdict": "PROMOTE" if g4_ok else "HOLD_OR_REJECT", "passed": bool(g4_ok)},
        "G5_raw_parser_and_interface_bridge": {"verdict": "PROMOTE" if g5_ok else "HOLD_OR_REJECT", "passed": bool(g5_ok)},
        "G6_metacog_counterfactual": {"verdict": "PROMOTE" if g6_ok else "HOLD_OR_REJECT", "passed": bool(g6_ok)},
    }
    payload = {
        "protocol_id": OP2_PROTOCOL_ID,
        "branch": OP2_BRANCH,
        "model_name": OP2_MODEL_NAME,
        "passed_gates": sum(1 for v in gates.values() if v["passed"]),
        "total_gates": len(gates),
        "gates": gates,
    }
    payload["gauntlet_op2_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return payload


__all__ = ["score_gauntlet_op2"]
