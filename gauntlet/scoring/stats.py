"""Statistical uncertainty, calibration, and Palantiri-integrated paired comparison helpers."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from anra_v5.planthir.design import (
    bootstrap_paired_families,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)


def wilson_ci(successes: int, total: int, *, z: float = 1.959963984540054) -> dict[str, Any]:
    """Compute exact Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return {
            "rate": None,
            "ci_low": None,
            "ci_high": None,
            "n": 0,
            "method": "wilson_95",
            "small_sample_warning": True,
        }
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    ci_low = 0.0 if successes <= 0 else min(p, max(0.0, center - half))
    ci_high = 1.0 if successes >= total else max(p, min(1.0, center + half))
    return {
        "rate": p,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n": int(total),
        "method": "wilson_95",
        "small_sample_warning": total < 30,
    }


def cluster_bootstrap_ci(
    cluster_scores: Sequence[float],
    *,
    n_resamples: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """Nonparametric bootstrap 95% CI over independent semantic parent clusters."""
    vals = [float(x) for x in cluster_scores]
    n = len(vals)
    if n == 0:
        return {
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "n_clusters": 0,
            "method": "cluster_bootstrap_95",
            "small_sample_warning": True,
        }
    mean_v = sum(vals) / n
    if n == 1:
        return {
            "mean": mean_v,
            "ci_low": mean_v,
            "ci_high": mean_v,
            "n_clusters": 1,
            "method": "cluster_bootstrap_95",
            "small_sample_warning": True,
        }
    rng = random.Random(int(seed))
    means: list[float] = []
    for _ in range(int(n_resamples)):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int(0.025 * len(means)))
    hi_idx = min(len(means) - 1, int(0.975 * len(means)))
    return {
        "mean": mean_v,
        "ci_low": means[lo_idx],
        "ci_high": means[hi_idx],
        "n_clusters": n,
        "method": "cluster_bootstrap_95",
        "small_sample_warning": n < 15,
    }


def cohens_h(p_treat: float, p_ctrl: float) -> float:
    """Arcsine effect size Cohen's h between two proportions."""
    p1 = min(1.0, max(0.0, float(p_treat)))
    p0 = min(1.0, max(0.0, float(p_ctrl)))
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p0))


def compute_ece_and_brier(
    confidences: Sequence[float | None],
    outcomes: Sequence[bool],
    *,
    num_bins: int = 10,
) -> dict[str, float | int | None]:
    """Compute Expected Calibration Error (ECE) and Brier score over valid predictions."""
    if num_bins < 1 or len(confidences) != len(outcomes):
        raise ValueError("Calibration requires aligned observations and positive bin count")
    if any(c is not None and not 0 <= float(c) <= 1 for c in confidences):
        raise ValueError("Confidence must be finite and in [0,1]")
    pairs = [
        (float(c), 1.0 if y else 0.0)
        for c, y in zip(confidences, outcomes)
        if c is not None and math.isfinite(float(c))
    ]
    if not pairs:
        return {"ece": None, "brier": None, "n_calibrated": 0}
    n = len(pairs)
    brier = sum((c - y) ** 2 for c, y in pairs) / n
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        bucket = [(c, y) for c, y in pairs if (lo <= c < hi) or (b == num_bins - 1 and c == 1.0)]
        if not bucket:
            continue
        avg_c = sum(c for c, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_c - avg_y)
    return {"ece": ece, "brier": brier, "n_calibrated": n}


__all__ = [
    "bootstrap_paired_families",
    "cluster_bootstrap_ci",
    "cohens_h",
    "compute_ece_and_brier",
    "exact_mcnemar_test",
    "holm_bonferroni_adjust",
    "wilson_ci",
]
