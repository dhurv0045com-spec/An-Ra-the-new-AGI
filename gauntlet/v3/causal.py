"""Causal intervention framework, earliest observable failure localizer, and 8-level evidence hierarchy."""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import torch

from gauntlet.contracts import EvidenceLevel
from .benchmarks import score_decision_predictions


STAGE_ORDER: tuple[str, ...] = (
    "input_parsing",
    "representation",
    "variable_binding",
    "evidence_selection",
    "operator_selection",
    "execution",
    "intermediate_state",
    "memory_retrieval",
    "decision_calibration",
    "output_decoding",
)


def localize_earliest_failure(stage_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Identify the earliest stage in STAGE_ORDER where behavior degrades below contract threshold.

    If no stage is explicitly localized from the provided measurements, reports `CAUSE_UNRESOLVED` cleanly.
    """
    for stage in STAGE_ORDER:
        info = stage_metrics.get(stage)
        if not isinstance(info, Mapping):
            continue
        passed = info.get("passed")
        rate = info.get("rate")
        thresh = float(info.get("min_rate", 0.50))
        if passed is False or (rate is not None and float(rate) < thresh):
            return {
                "earliest_failing_stage": stage,
                "status": "LOCALIZED",
                "evidence": dict(info),
                "later_stages_unattributed": [s for s in STAGE_ORDER[STAGE_ORDER.index(stage) + 1 :] if s in stage_metrics],
            }
    return {
        "earliest_failing_stage": "CAUSE_UNRESOLVED",
        "status": "UNRESOLVED",
        "evidence": dict(stage_metrics),
    }


def run_numeric_branch_intervention(
    adapter: Any,
    cases: Sequence[Mapping[str, Any]],
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare clean vs muted numeric branch + norm-matched random perturbation control on V9.1 Utility models."""
    if not hasattr(adapter, "predict_decision_batch"):
        return {
            "status": "UNSUPPORTED",
            "evidence_level": EvidenceLevel.OBSERVED_ASSOCIATION.value,
            "reason": "Adapter lacks decision logit interface",
        }
    prompts = [str(c["prompt"]) for c in cases]
    clean_out = adapter.predict_decision_batch(prompts, mute_numeric=False)
    clean_scores = score_decision_predictions(cases, clean_out["actions"])

    if not hasattr(adapter, "supports_numeric_mute") or not adapter.supports_numeric_mute():
        return {
            "status": "UNSUPPORTED",
            "evidence_level": EvidenceLevel.OBSERVED_ASSOCIATION.value,
            "clean": clean_scores,
            "reason": "Subject has no separate numeric pathway to mute.",
        }

    muted_out = adapter.predict_decision_batch(prompts, mute_numeric=True)
    muted_scores = score_decision_predictions(cases, muted_out["actions"])
    action_flips = sum(1 for a, b in zip(clean_out["actions"], muted_out["actions"]) if a != b) / max(1, len(prompts))
    joint_drop = clean_scores["joint_accuracy"] - muted_scores["joint_accuracy"]
    regret_shift = muted_scores["mean_regret_cents"] - clean_scores["mean_regret_cents"]

    # Norm-matched random perturbation sham control on numeric output layer when torch module present
    sham_scores = None
    sham_flips = None
    mod = adapter.get_torch_module()
    if mod is not None and hasattr(mod, "numeric"):
        g = torch.Generator(device=mod.numeric[-1].weight.device).manual_seed(seed)
        clone = copy.deepcopy(mod)
        with torch.no_grad():
            last_w = clone.numeric[-1].weight
            norm = float(last_w.norm().item())
            if norm == 0.0:
                norm = 0.01
            noise = torch.randn(last_w.shape, generator=g, dtype=last_w.dtype, device=last_w.device)
            last_w.copy_(noise * (norm / max(1e-9, float(noise.norm().item()))))
        old_mod = adapter._model
        try:
            adapter._model = clone
            sham_out = adapter.predict_decision_batch(prompts, mute_numeric=False)
        finally:
            adapter._model = old_mod
        sham_scores = score_decision_predictions(cases, sham_out["actions"])
        sham_flips = sum(1 for a, b in zip(clean_out["actions"], sham_out["actions"]) if a != b) / max(1, len(prompts))

    # One random same-norm sham on one layer cannot isolate pathway specificity: never promote above sensitivity.
    causal_level = (EvidenceLevel.MECHANISTIC_SENSITIVITY if action_flips
                    else EvidenceLevel.OBSERVED_ASSOCIATION)
    return {
        "status": "MEASURED",
        "evidence_level": causal_level.value,
        "mute_drop_minus_sham_drop": None if sham_scores is None else sham_scores["joint_accuracy"] - muted_scores["joint_accuracy"],
        "clean_joint_accuracy": clean_scores["joint_accuracy"],
        "muted_joint_accuracy": muted_scores["joint_accuracy"],
        "joint_drop_under_mute": joint_drop,
        "clean_mean_regret_cents": clean_scores["mean_regret_cents"],
        "muted_mean_regret_cents": muted_scores["mean_regret_cents"],
        "regret_increase_under_mute": regret_shift,
        "action_flip_rate_under_mute": action_flips,
        "sham_control": {
            "joint_accuracy": sham_scores["joint_accuracy"],
            "mean_regret_cents": sham_scores["mean_regret_cents"],
            "action_flip_rate": sham_flips,
        }
        if sham_scores is not None
        else None,
        "caveat": "Muting alters internal activation scale; one random weight replacement cannot isolate pathway specificity.",
    }
