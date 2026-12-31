"""Configuration dataclass for JANUS NOVA ONE."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class JanusConfig:
    """Complete reproducible configuration for `JanusNovaOne`."""

    version: str = "v1.0"
    # Lightweight neural router / salience encoder (~35K params at hidden_dim=96)
    coord_in_dim: int = 8
    global_in_dim: int = 8
    hidden_dim: int = 96
    # Epistemic calibration & routing thresholds
    abstain_null_thresh: float = 0.55
    fast_linear_log_bf: float = 7.0
    gf2_min_log_bf: float = 4.5
    gf2_trials: int = 256
    gf2_max_dim: int = 60
    enable_full_d_gf2: bool = True
    enable_depth2_comp: bool = True
    # Tightened continual memory (DIA-85 upgrade)
    memory_max_slots: int = 16
    memory_admit_w_null: float = 0.15
    memory_admit_log_bf: float = 5.0
    memory_recall_log_bf: float = 5.0
    # Temporal world model (DIA-86)
    rls_gamma_normal: float = 0.98
    rls_gamma_surprise: float = 0.68
    rls_surprise_ratio: float = 3.0
    vi_gamma: float = 0.90
    vi_iters: int = 40
    # Non-binary unified basis (DIA-88)
    basis_clip: float = 6.0
    modular_max_dim: int = 8
    modular_val_thresh: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> JanusConfig:
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})
