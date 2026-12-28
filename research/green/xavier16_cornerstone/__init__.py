"""Xavier 16 Cornerstone — Scientifically Defensible Reference Architecture & Benchmark Suite.

Completely separate package from `research/green/xavier16/` (preserved frozen as legacy baseline).
"""

from .benchmark import (
    clustered_bootstrap_ci,
    eval_exact_generation,
    eval_full_domain_likelihood,
    eval_unbiased_4choice,
    make_split_dataset,
    make_unbiased_4choice,
    replay_historical_23_failures,
    reproduce_legacy_900_shortcut,
    run_adversarial_controls,
)
from .evidence_registry import (
    BASELINE_SNAPSHOTS,
    CHALLENGER_REGISTRY,
    MECHANISM_REGISTRY,
    SHORTCUT_AUDIT_LOCATIONS,
    export_evidence_registry,
)

__all__ = [
    "BASELINE_SNAPSHOTS",
    "CHALLENGER_REGISTRY",
    "MECHANISM_REGISTRY",
    "SHORTCUT_AUDIT_LOCATIONS",
    "clustered_bootstrap_ci",
    "eval_exact_generation",
    "eval_full_domain_likelihood",
    "eval_unbiased_4choice",
    "export_evidence_registry",
    "make_split_dataset",
    "make_unbiased_4choice",
    "replay_historical_23_failures",
    "reproduce_legacy_900_shortcut",
    "run_adversarial_controls",
]
