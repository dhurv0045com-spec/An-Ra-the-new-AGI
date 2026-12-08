"""Palantiri Level-7 ExperimentModule plugin for V8-X8 (supports init/validate/run/verify-bundle/replay-bundle)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.palantiri import ExperimentModule
from experiments.x6.module import x6_dataset_factory, x6_kernel_factory, x6_policy_factory
from experiments.x8.models import X8_ALL_ARCHITECTURES, build_x8_model
from experiments.x8.objectives import X8_OBJECTIVES, compute_x8_loss

X8_BACKEND_ID = "x8_hexcore_gauntlet"


def x8_model_factory(architecture: str, config: Mapping[str, Any], seed: int) -> nn.Module:
    scale = str(config.get("scale", "tiny"))
    return build_x8_model(architecture, scale=scale, seed=int(seed))


def x8_loss_fn(model: nn.Module, samples: Sequence[Mapping[str, Any]], recipe: Any) -> torch.Tensor:
    obj = str(getattr(recipe, "objective", "hexcore-combined"))
    if obj == "ce":
        obj = "pure-ce"
    loss, _ = compute_x8_loss(model, samples, objective=obj)
    return loss


def register_planthir_backends() -> ExperimentModule:
    module = ExperimentModule(
        backend_id=X8_BACKEND_ID,
        backend_version="elendril-v8-x8-1.0",
        program="elendril-v8-x8",
        architectures=X8_ALL_ARCHITECTURES,
        objectives=("ce",) + X8_OBJECTIVES,
        model_factory=x8_model_factory,
        dataset_factory=x6_dataset_factory,
        loss_fn=x8_loss_fn,
        kernel_factory=x6_kernel_factory,
        policy_factory=x6_policy_factory,
        default_model_config={"scale": "tiny"},
        treatment_architecture="H-INT+",
        treatment_model_config={"scale": "tiny"},
        extra_model_keys=("scale",),
        supports_grouped_loss=False,
        supports_fp16=True,
    )
    module.register()
    return module


register_planthir_backends()
