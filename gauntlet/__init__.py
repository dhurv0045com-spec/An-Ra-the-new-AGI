"""GAUNTLET — Universal, versioned scientific evaluation instrument for AN-RA."""

from __future__ import annotations

from .contracts import (
    GAUNTLET_VERSION,
    SCHEMA_VERSION,
    AdapterCapabilities,
    BudgetSpec,
    ComparisonReport,
    DiagnosticFinding,
    EpistemicStatus,
    EvidenceRecord,
    ExclusionRecord,
    ExecutionPlan,
    RunManifest,
    Scorecard,
    SubjectManifest,
    T4ExperimentProposal,
    TestContract,
    TestResult,
    TestStatus,
    TestTier,
    VerificationReceipt,
)

__version__ = GAUNTLET_VERSION

__all__ = [
    "GAUNTLET_VERSION",
    "SCHEMA_VERSION",
    "AdapterCapabilities",
    "BudgetSpec",
    "ComparisonReport",
    "DiagnosticFinding",
    "EpistemicStatus",
    "EvidenceRecord",
    "ExclusionRecord",
    "ExecutionPlan",
    "RunManifest",
    "Scorecard",
    "SubjectManifest",
    "T4ExperimentProposal",
    "TestContract",
    "TestResult",
    "TestStatus",
    "TestTier",
    "VerificationReceipt",
    "__version__",
]
