"""Palantiri Level-8 ExperimentModule registration for AN-RA V8-X9A."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.palantiri import ExperimentModule
from experiments.x6.module import x6_dataset_factory, x6_kernel_factory, x6_policy_factory
from experiments.x7b.models import X7BCognitiveModel
from experiments.x9.models import X9_ALL_ARCHITECTURES, build_x9_model
from experiments.x9.objectives import X9_OBJECTIVES, compute_x9_loss

X9A_BACKEND_ID = "x9a_discovery"


class _PolicyRichModelProxy:
    """Delegate nn.Module interface while returning X7B dict telemetry for X6CognitivePolicy replay."""

    def __init__(self, inner: nn.Module) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner(*args, **kwargs)

    def generate_bytes_batch(self, prompts: Sequence[str], **kwargs: Any) -> list[dict[str, Any]]:
        return X7BCognitiveModel.generate_bytes_batch(self._inner, prompts, **kwargs)


def x9_policy_factory(
    model: nn.Module,
    model_spec: Any = None,
    *,
    model_identity: str = "x9-cognitive",
    mode: str = "raw",
    copy_enabled_override: bool | None = None,
):
    wrapped = _PolicyRichModelProxy(model) if isinstance(model, X7BCognitiveModel) else model
    return x6_policy_factory(
        wrapped,  # type: ignore[arg-type]
        model_spec,
        model_identity=model_identity,
        mode=mode,
        copy_enabled_override=copy_enabled_override,
    )


def x9_model_factory(architecture: str, config: Mapping[str, Any], seed: int) -> nn.Module:
    scale = str(config.get("scale", "tiny"))
    return build_x9_model(architecture, scale=scale, seed=int(seed))


def x9_loss_fn(model: nn.Module, samples: Sequence[Mapping[str, Any]], recipe: Any) -> torch.Tensor:
    obj = str(getattr(recipe, "objective", "pure-ce"))
    if obj == "ce":
        obj = "pure-ce"
    if obj not in X9_OBJECTIVES:
        obj = "pure-ce"
    loss, _ = compute_x9_loss(model, samples, objective=obj)
    return loss


def register_planthir_backends() -> ExperimentModule:
    module = ExperimentModule(
        backend_id=X9A_BACKEND_ID,
        backend_version="elendril-v8-x9-1.0",
        program="elendril-v8-x9a",
        architectures=X9_ALL_ARCHITECTURES,
        objectives=("ce",) + X9_OBJECTIVES,
        model_factory=x9_model_factory,
        dataset_factory=x6_dataset_factory,
        loss_fn=x9_loss_fn,
        kernel_factory=x6_kernel_factory,
        policy_factory=x9_policy_factory,
        default_model_config={"scale": "tiny"},
        treatment_architecture="X9-ELMOL",
        treatment_model_config={"scale": "tiny"},
        extra_model_keys=("scale",),
        supports_grouped_loss=False,
        supports_fp16=True,
    )
    module.register()
    return module


register_planthir_backends()
