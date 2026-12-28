"""Xavier 16 — Integrated Neural Generalization and Continual Intelligence."""

from .model import (
    METACOG_ACTIONS,
    Xavier16,
    Xavier16Config,
    audit_grad_connectivity,
    build_xavier16_ivil_subject,
    build_xavier16_v4_hooks,
    load_xavier16_bundle,
    load_x16_checkpoint,
    save_x16_checkpoint,
    x16_composite_loss,
)

__all__ = [
    "METACOG_ACTIONS",
    "Xavier16",
    "Xavier16Config",
    "audit_grad_connectivity",
    "build_xavier16_ivil_subject",
    "build_xavier16_v4_hooks",
    "load_xavier16_bundle",
    "load_x16_checkpoint",
    "save_x16_checkpoint",
    "x16_composite_loss",
]
