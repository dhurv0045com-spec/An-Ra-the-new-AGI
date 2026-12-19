"""Gauntlet scoring, statistical uncertainty, comparison, and verification exports."""

from __future__ import annotations

from .rescore import verify_run
from .scorecard import build_scorecard, compare_cohorts, compare_runs, export_comparison_csv
from .stats import (
    bootstrap_paired_families,
    cluster_bootstrap_ci,
    cohens_h,
    compute_ece_and_brier,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    wilson_ci,
)

__all__ = [
    "bootstrap_paired_families",
    "build_scorecard",
    "cluster_bootstrap_ci",
    "cohens_h",
    "compare_cohorts",
    "compare_runs",
    "compute_ece_and_brier",
    "exact_mcnemar_test",
    "export_comparison_csv",
    "holm_bonferroni_adjust",
    "verify_run",
    "wilson_ci",
]
