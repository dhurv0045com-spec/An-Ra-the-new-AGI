"""Unit tests for DIA-02 (`AnRqUnifiedMind`) on branch BALAH."""

from __future__ import annotations

import torch

from experiments.dia.dia_unified import AnRqUnifiedMind, Optimus1
from experiments.dia.gauntlet_dia import score_gauntlet_dia
from experiments.dia.world_dia import (
    MODULUS,
    STAGE1_IDS,
    make_polarity_flip_batch,
    make_polarity_perm,
)


def test_unified_mind_components_and_consolidation() -> None:
    assert Optimus1 is AnRqUnifiedMind
    assert Optimus1.MODEL_NAME == "Optimus-1"
    mind = Optimus1()
    assert mind.skill_core.num_values == MODULUS
    tbl = torch.eye(MODULUS)
    mind.skill_core.consolidate_single_skill(0, tbl)
    assert bool(mind.skill_core.consolidated_mask[0].item())
    assert torch.allclose(mind.skill_core.skill_table(0), tbl, atol=1e-6)


def test_polarity_flip_bijection_and_batch() -> None:
    pol = make_polarity_perm(MODULUS)
    assert sorted(pol) == list(range(MODULUS))
    assert pol[1] == MODULUS - 1
    b = make_polarity_flip_batch(STAGE1_IDS, 701, 0, 16)
    assert len(b["y"]) == 16


def test_gauntlet_dia_f5_gate() -> None:
    dummy = {
        "F1_transfer": {"summary": {
            "dia0": {"s4_steps_to_90": [20.0], "s4_final_acc": [0.95], "s4_unseen_x_acc": [0.95], "retention_s1_s3": [0.99], "s4_renamed_acc": [0.95], "s4_reached_90_rate": 1.0},
            "dia0_canonical": {"s4_steps_to_90": [20.0]},
            "dia0_reversed": {"s4_steps_to_90": [20.0]},
            "from_scratch": {"s4_steps_to_90": [80.0], "s4_unseen_x_acc": [0.05]},
            "extra_flops_control": {"s4_steps_to_90": [60.0]},
            "plain_continual": {"retention_s1_s3": [0.40]},
            "replay_only": {"retention_s1_s3": [0.75]},
            "flat_continual": {"retention_s1_s3": [0.20], "s4_renamed_acc": [0.10]},
            "episodic_only": {"s4_final_acc": [0.15]},
        }},
        "F2_active_teacher": {"summary": {
            st: {"by_budget": {"2": v}}
            for st, v in (("bayesian_eig", 0.9), ("learning_progress", 0.85), ("naive_entropy", 0.6), ("random", 0.4), ("passive", 0.2), ("oracle_teacher", 1.0))
        }},
        "F3_growth": {"summary": {
            "fixed_small": {"final_mean_acc": 0.70, "lifetime_gflops": 1.0},
            "expanded": {"final_mean_acc": 0.95, "lifetime_gflops": 3.0, "max_preservation_diff": [1e-6]},
            "fixed_large": {"final_mean_acc": 0.96, "lifetime_gflops": 8.0},
        }},
        "F4_metacog": {"summary": {
            "metacog": {"paired_both_correct_mean": 0.92, "paired_both_correct_min": 0.90, "utility_regret_mean": 0.01},
            "always_act": {"paired_both_correct_mean": 0.0, "utility_regret_mean": 0.20},
            "belief_revision": {"revised_skill_acc_mean": 0.98, "collateral_forgetting_mean": 0.0},
        }},
        "F5_unified_lifecycle": {"summary": {
            "stage5_renamed_2to16_zeroshot_acc": 0.96,
            "stage6_polarity_flip_recovery_acc": 0.97,
            "stage7_s4_unseen_x_acc": 0.95,
            "stage7_final_retention_s1_s3": 0.99,
            "stage4_revision_acc": 1.0,
            "stage4_collateral_forgetting": 0.0,
        }},
    }
    sc = score_gauntlet_dia(dummy)
    assert sc["model_name"] == "Optimus-1"
    assert sc["gates"]["F5_unified_lifecycle"]["passed"] is True
    assert all(g["passed"] for g in sc["gates"].values())
