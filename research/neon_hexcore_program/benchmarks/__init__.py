"""HEX-V3 Identifiable, Shortcut-Proof Multi-Regime Benchmark Suite."""
from __future__ import annotations

from .identifiable_worlds import (
    ALL_EXECUTION_FAMILIES,
    DEFAULT_STATES,
    REGIME_I_DEFAULT_CFG,
    audit_benchmark_integrity,
    build_continual_retention_tasks,
    build_epistemic_voi_episode,
    build_fixed_monoid_batch,
    build_geometry_dynamics_task,
    build_incontext_4view_family,
    collate_execution_batch,
    detect_diagonal_schedule,
    public_oracle_solve,
    sample_execution_dataset,
    stream_execution_batch,
)

__all__ = [
    "ALL_EXECUTION_FAMILIES",
    "DEFAULT_STATES",
    "REGIME_I_DEFAULT_CFG",
    "audit_benchmark_integrity",
    "build_continual_retention_tasks",
    "build_epistemic_voi_episode",
    "build_fixed_monoid_batch",
    "build_geometry_dynamics_task",
    "build_incontext_4view_family",
    "collate_execution_batch",
    "detect_diagonal_schedule",
    "public_oracle_solve",
    "sample_execution_dataset",
    "stream_execution_batch",
]
