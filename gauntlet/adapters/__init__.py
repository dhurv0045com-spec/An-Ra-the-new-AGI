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
    TorchByteModelAdapter,
    X7ModelAdapter,
    compute_module_weight_sha256,
    save_checkpoint_for_gauntlet,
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
from .reference_model import (
    REFERENCE_ABLATIONS,
    REFERENCE_ARCHITECTURES,
    GauntletReferenceByteModel,
    batched_byte_candidate_scores,
    build_gauntlet_model,
    compute_reference_objective_losses,
    encode_byte_prompt_and_target,
    get_default_objective_fn,
    swap_core_hidden_context,
)

__all__ = [
    "REFERENCE_ABLATIONS",
    "REFERENCE_ARCHITECTURES",
    "AbstainingPolicy",
    "ArchiveReceiptAdapter",
    "CheckpointArtifactAdapter",
    "CorruptedOutputPolicy",
    "DatasetAdapter",
    "EvaluatedContext",
    "ExactOraclePolicy",
    "FamilyShortcutPolicy",
    "GauntletReferenceByteModel",
    "LastRowCopyPolicy",
    "ObjectiveAlgorithmAdapter",
    "PalantiriPolicyAdapter",
    "PredictionOutput",
    "RandomBytePolicy",
    "SubjectAdapter",
    "SymbolicPolicyAdapter",
    "TorchByteModelAdapter",
    "X7ModelAdapter",
    "batched_byte_candidate_scores",
    "build_branch_subject_manifest",
    "build_gauntlet_model",
    "compute_module_weight_sha256",
    "compute_reference_objective_losses",
    "discover_local_subjects",
    "encode_byte_prompt_and_target",
    "get_default_objective_fn",
    "load_builtin_policy",
    "load_subject_from_manifest",
    "save_checkpoint_for_gauntlet",
    "save_x7_checkpoint_for_gauntlet",
    "score_case_prediction",
    "swap_core_hidden_context",
]
