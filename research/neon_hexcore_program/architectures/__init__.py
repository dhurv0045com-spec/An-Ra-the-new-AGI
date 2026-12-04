"""Five genuinely distinct Generation C complete intelligence architectures."""
from __future__ import annotations

from .models import (
    SCALE_SPECS,
    BaselineRoPEModel,
    ElendrilHexcoreGraftWrapper,
    HitchhikerHexcoreDecomposedModel,
    NeonCDCEModel,
    PointerRoPEModel,
    QIOSv2Model,
    build_architecture,
    parameter_receipt,
)

__all__ = [
    "SCALE_SPECS",
    "BaselineRoPEModel",
    "ElendrilHexcoreGraftWrapper",
    "HitchhikerHexcoreDecomposedModel",
    "NeonCDCEModel",
    "PointerRoPEModel",
    "QIOSv2Model",
    "build_architecture",
    "parameter_receipt",
]
