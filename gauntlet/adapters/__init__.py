"""Gauntlet subject adapters and loaders."""

from __future__ import annotations

from .base import EvaluatedContext, PredictionOutput, SubjectAdapter, score_case_prediction
from .loaders import (
    build_branch_subject_manifest,
    discover_local_subjects,
    load_builtin_policy,
    load_subject_from_manifest,
)
from .models import (
    ArchiveReceiptAdapter,
    CheckpointArtifactAdapter,
    DatasetAdapter,
    ObjectiveAlgorithmAdapter,
    PalantiriPolicyAdapter,
    X7ModelAdapter,
    compute_module_weight_sha256,
    save_x7_checkpoint_for_gauntlet,
)
from .oracles import (
    AbstainingPolicy,
    CorruptedOutputPolicy,
    ExactOraclePolicy,
    FamilyShortcutPolicy,
    LastRowCopyPolicy,
    RandomBytePolicy,
    SymbolicPolicyAdapter,
)

__all__ = [
    "AbstainingPolicy",
    "ArchiveReceiptAdapter",
    "CheckpointArtifactAdapter",
    "CorruptedOutputPolicy",
    "DatasetAdapter",
    "EvaluatedContext",
    "ExactOraclePolicy",
    "FamilyShortcutPolicy",
    "LastRowCopyPolicy",
    "ObjectiveAlgorithmAdapter",
    "PalantiriPolicyAdapter",
    "PredictionOutput",
    "RandomBytePolicy",
    "SubjectAdapter",
    "SymbolicPolicyAdapter",
    "X7ModelAdapter",
    "build_branch_subject_manifest",
    "compute_module_weight_sha256",
    "discover_local_subjects",
    "load_builtin_policy",
    "load_subject_from_manifest",
    "save_x7_checkpoint_for_gauntlet",
    "score_case_prediction",
]
