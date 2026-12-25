"""GAUNTLET IVIL v2.0 — First-Principles AGI Discovery & Cross-Language Runtime Engine."""

from __future__ import annotations

from gauntlet.ivil.calibration import run_ivil_self_calibration
from gauntlet.ivil.contracts import (
    GAUNTLET_IVIL_VERSION,
    IVIL_CALIBRATION_SCHEMA,
    IVIL_CROSS_RUNTIME_SCHEMA,
    IVIL_SCHEMA_VERSION,
    AgiPrimitiveAssessment,
    BottleneckDiagnosis,
    HybridProposal,
    IvilContractError,
    IvilFinding,
    IvilProbeResult,
    IvilProbeSpec,
    IvilStatus,
    IvilSubject,
)
from gauntlet.ivil.cross_runtime import (
    compute_pareto_frontier,
    detect_crossover_batch,
    run_cross_runtime_comparison,
)
from gauntlet.ivil.diagnostics import (
    audit_activation_interchange,
    audit_causal_future_mask,
    audit_noncommutative_separation,
    audit_objective_cancellation,
    audit_optimizer_invariants,
    audit_signal_propagation,
    build_ivil_subject_from_torch_module,
    compute_gradient_conflict_matrix,
    estimate_hessian_top_eigenvalue,
)
from gauntlet.ivil.discovery import (
    AGI_PRIMITIVES,
    compare_agi_architectures,
    decompose_agi_primitives,
    localize_earliest_agi_bottleneck,
)
from gauntlet.ivil.engine import run_ivil_suite, synthesize_agi_infra_findings
from gauntlet.ivil.notebook import build_ivil_notebook
from gauntlet.ivil.probes import (
    IVIL_PROBE_SPECS,
    IVIL_PROBES_BY_ID,
    execute_ivil_probe,
)
from gauntlet.ivil.subjects import (
    build_briareus_v4_subject,
    build_xavier12_subject,
    build_xavier_c_plus_subject,
    build_xavier_iron_subject,
)

__all__ = [
    "AGI_PRIMITIVES",
    "GAUNTLET_IVIL_VERSION",
    "IVIL_CALIBRATION_SCHEMA",
    "IVIL_CROSS_RUNTIME_SCHEMA",
    "IVIL_PROBES_BY_ID",
    "IVIL_PROBE_SPECS",
    "IVIL_SCHEMA_VERSION",
    "AgiPrimitiveAssessment",
    "BottleneckDiagnosis",
    "HybridProposal",
    "IvilContractError",
    "IvilFinding",
    "IvilProbeResult",
    "IvilProbeSpec",
    "IvilStatus",
    "IvilSubject",
    "audit_activation_interchange",
    "audit_causal_future_mask",
    "audit_noncommutative_separation",
    "audit_objective_cancellation",
    "audit_optimizer_invariants",
    "audit_signal_propagation",
    "build_briareus_v4_subject",
    "build_ivil_notebook",
    "build_ivil_subject_from_torch_module",
    "build_xavier12_subject",
    "build_xavier_c_plus_subject",
    "build_xavier_iron_subject",
    "compare_agi_architectures",
    "compute_gradient_conflict_matrix",
    "compute_pareto_frontier",
    "decompose_agi_primitives",
    "detect_crossover_batch",
    "estimate_hessian_top_eigenvalue",
    "execute_ivil_probe",
    "localize_earliest_agi_bottleneck",
    "run_cross_runtime_comparison",
    "run_ivil_self_calibration",
    "run_ivil_suite",
    "synthesize_agi_infra_findings",
]
