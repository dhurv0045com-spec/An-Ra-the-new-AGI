"""Gauntlet deliberate positive/negative fixtures."""

from __future__ import annotations

from .defects import (
    DisconnectedGraftModel,
    DisconnectedMechanismModel,
    FP16OverflowModel,
    build_ambiguous_induction_dataset_adapter,
    build_broken_counterfactual_dataset_adapter,
    build_broken_gold_dataset_adapter,
    build_broken_objective_adapter,
    build_disconnected_graft_adapter,
    build_disconnected_mechanism_adapter,
    build_duplicated_leaked_dataset_adapter,
    build_fp16_overflow_adapter,
    build_leaked_dataset_adapter,
    build_nondeterministic_policy_adapter,
    build_shortcut_only_dataset_adapter,
    tamper_run_scores,
)

__all__ = [
    "DisconnectedGraftModel",
    "DisconnectedMechanismModel",
    "FP16OverflowModel",
    "build_ambiguous_induction_dataset_adapter",
    "build_broken_counterfactual_dataset_adapter",
    "build_broken_gold_dataset_adapter",
    "build_broken_objective_adapter",
    "build_disconnected_graft_adapter",
    "build_disconnected_mechanism_adapter",
    "build_duplicated_leaked_dataset_adapter",
    "build_fp16_overflow_adapter",
    "build_leaked_dataset_adapter",
    "build_nondeterministic_policy_adapter",
    "build_shortcut_only_dataset_adapter",
    "tamper_run_scores",
]
