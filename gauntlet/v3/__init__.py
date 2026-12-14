"""GAUNTLET v3.0 Universal Scientific Intelligence Measurement & Knowledge Extraction Subsystem."""

from __future__ import annotations

from .adapters import (
    ModelQualificationRecord,
    V91UtilityCheckpointAdapter,
    V9PriceReadoutCheckpointAdapter,
    X9ByteLMCheckpointAdapter,
    available_compute_devices,
    qualify_and_hydrate_checkpoint,
    resolve_torch_device,
    verify_source_pinned_semantics,
)
from .atlas import (
    ModelResearchAtlas,
    build_capability_inheritance_registry,
    build_cross_generation_matrix,
    detect_capability_regressions,
)
from .benchmarks import (
    DIAGNOSTIC_SEEN_STAKES_CENTS,
    FRESH_UNSEEN_STAKES_CENTS,
    V3_BENCHMARK_VERSION,
    build_compositional_depth_ladder,
    build_fewshot_adaptation_ladder,
    build_v3_fresh_decision_panel,
    evaluate_engineered_decision_baselines,
    evaluate_fewshot_adaptation,
    exact_rational_voi_q_values,
    score_compositional_ladder,
    score_decision_predictions,
)
from .campaign import SUPPORTED_CAMPAIGN_MODES, run_knowledge_extraction_campaign
from .causal import STAGE_ORDER, localize_earliest_failure, run_numeric_branch_intervention
from .custody import (
    CheckpointAncestryRecord,
    compute_canonical_parameter_sha256,
    compute_d23_effective_n,
    inspect_checkpoint_archive,
    merge_inventories,
    safe_load_torch_bytes,
)
from .failures import ClaimLedger, ClaimLedgerEntry, FAILURE_SIGNATURE_CATALOG, detect_failure_signatures
from .knowledge import ScientificFinding, extract_campaign_knowledge
from .profiles import CAPABILITY_AXES_18, assemble_18_axis_profile, compute_pareto_frontier, make_axis_measurement
from .statistics import (
    adjust_multiple_comparisons,
    crossed_seed_parent_bootstrap,
    paired_treatment_comparison,
    summarize_replication_accounting,
)

__all__ = [
    "CAPABILITY_AXES_18",
    "CheckpointAncestryRecord",
    "ClaimLedger",
    "ClaimLedgerEntry",
    "DIAGNOSTIC_SEEN_STAKES_CENTS",
    "FAILURE_SIGNATURE_CATALOG",
    "FRESH_UNSEEN_STAKES_CENTS",
    "ModelQualificationRecord",
    "ModelResearchAtlas",
    "STAGE_ORDER",
    "SUPPORTED_CAMPAIGN_MODES",
    "ScientificFinding",
    "V3_BENCHMARK_VERSION",
    "V91UtilityCheckpointAdapter",
    "V9PriceReadoutCheckpointAdapter",
    "X9ByteLMCheckpointAdapter",
    "adjust_multiple_comparisons",
    "assemble_18_axis_profile",
    "available_compute_devices",
    "build_capability_inheritance_registry",
    "build_compositional_depth_ladder",
    "build_cross_generation_matrix",
    "build_fewshot_adaptation_ladder",
    "build_v3_fresh_decision_panel",
    "compute_canonical_parameter_sha256",
    "compute_d23_effective_n",
    "compute_pareto_frontier",
    "crossed_seed_parent_bootstrap",
    "detect_capability_regressions",
    "detect_failure_signatures",
    "evaluate_engineered_decision_baselines",
    "evaluate_fewshot_adaptation",
    "exact_rational_voi_q_values",
    "extract_campaign_knowledge",
    "inspect_checkpoint_archive",
    "localize_earliest_failure",
    "make_axis_measurement",
    "merge_inventories",
    "paired_treatment_comparison",
    "qualify_and_hydrate_checkpoint",
    "resolve_torch_device",
    "run_knowledge_extraction_campaign",
    "run_numeric_branch_intervention",
    "safe_load_torch_bytes",
    "score_compositional_ladder",
    "score_decision_predictions",
    "summarize_replication_accounting",
    "verify_source_pinned_semantics",
]
