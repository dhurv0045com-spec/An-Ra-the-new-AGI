"""Hierarchical & crossed statistical comparison engine for AN-RA experiments."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

from gauntlet.scoring.stats import exact_mcnemar_test, holm_bonferroni_adjust, wilson_ci
from .custody import compute_d23_effective_n


def crossed_seed_parent_bootstrap(
    seed_parent_deltas: Sequence[Sequence[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 2026,
    min_independent_seeds: int = 3,
) -> dict[str, Any]:
    """Crossed bootstrap resampling BOTH independent seeds and latent problem parents simultaneously.

    When fewer than `min_independent_seeds` (default 3) exist, suppresses formal bootstrap CI and reports
    descriptive mean/min/max instead so degenerate tiny-seed intervals cannot be misrepresented as population certainty.
    """
    matrix = [list(map(float, row)) for row in seed_parent_deltas]
    if len({len(row) for row in matrix}) > 1 or any(not math.isfinite(x) for row in matrix for x in row):
        raise ValueError("Expected a rectangular finite seed-by-parent matrix")
    n_seeds = len(matrix)
    n_parents = min((len(r) for r in matrix), default=0)
    if n_seeds == 0 or n_parents == 0:
        return {"status": "INSUFFICIENT_EVIDENCE", "n_seeds": n_seeds, "n_parents": n_parents, "mean": None, "ci95": None}

    flat = [matrix[s][p] for s in range(n_seeds) for p in range(n_parents)]
    mean_val = sum(flat) / len(flat)
    if n_seeds < min_independent_seeds:
        seed_means = [sum(matrix[s][:n_parents]) / n_parents for s in range(n_seeds)]
        return {
            "status": "SUPPRESSED_BELOW_MIN_SEEDS",
            "n_seeds": n_seeds,
            "n_parents": n_parents,
            "mean": mean_val,
            "seed_means": seed_means,
            "ci95": None,
            "note": f"Bootstrap CI suppressed: {n_seeds} independent seeds < minimum {min_independent_seeds}.",
        }

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(max(100, int(n_resamples))):
        s_idx = [rng.randrange(n_seeds) for _ in range(n_seeds)]
        p_idx = [rng.randrange(n_parents) for _ in range(n_parents)]
        tot = 0.0
        for si in s_idx:
            row = matrix[si]
            for pi in p_idx:
                tot += row[pi]
        draws.append(tot / (n_seeds * n_parents))
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
    return {
        "status": "COMPUTED",
        "n_seeds": n_seeds,
        "n_parents": n_parents,
        "mean": mean_val,
        "ci95": [lo, hi],
        "seed_means": [sum(matrix[s][:n_parents]) / n_parents for s in range(n_seeds)],
    }


def paired_treatment_comparison(
    control_outcomes: Sequence[bool],
    treatment_outcomes: Sequence[bool],
    *,
    control_regrets: Sequence[float] | None = None,
    treatment_regrets: Sequence[float] | None = None,
    parent_ids: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired gains/losses, exact McNemar p-value, parent-clustered delta & regret shift."""
    n = len(control_outcomes)
    if len(treatment_outcomes) != n or (parent_ids is not None and len(parent_ids) != n):
        raise ValueError("Unequal paired observation counts")
    if (control_regrets is None) != (treatment_regrets is None) or (
        control_regrets is not None and (len(control_regrets) != n or len(treatment_regrets) != n)
    ):
        raise ValueError("Expected one regret per paired observation")
    if n == 0:
        return {"status": "INSUFFICIENT_EVIDENCE", "n": 0}
    c_vec = [bool(x) for x in control_outcomes[:n]]
    t_vec = [bool(x) for x in treatment_outcomes[:n]]
    clustered = parent_ids is not None and len(set(parent_ids)) < n
    mcnemar = None if clustered else exact_mcnemar_test(c_vec, t_vec)
    c_rate = sum(c_vec) / n
    t_rate = sum(t_vec) / n
    delta = t_rate - c_rate

    gains = sum(1 for c, t in zip(c_vec, t_vec) if (not c) and t)
    losses = sum(1 for c, t in zip(c_vec, t_vec) if c and (not t))

    parent_clusters = None
    if parent_ids is not None and len(parent_ids) >= n:
        by_p: dict[str, list[tuple[bool, bool]]] = {}
        for idx, pid in enumerate(parent_ids[:n]):
            by_p.setdefault(str(pid), []).append((c_vec[idx], t_vec[idx]))
        p_deltas = [
            (sum(1 for _, t in grp if t) - sum(1 for c, _ in grp if c)) / len(grp)
            for grp in by_p.values()
        ]
        parent_clusters = {
            "n_parents": len(by_p),
            "mean_parent_delta": sum(p_deltas) / max(1, len(p_deltas)),
            "wilson_control": wilson_ci(sum(c_vec), n),
            "wilson_treatment": wilson_ci(sum(t_vec), n),
        }

    regret_summary = None
    if control_regrets is not None and treatment_regrets is not None:
        nr = min(len(control_regrets), len(treatment_regrets))
        if nr > 0:
            c_reg = sum(float(x) for x in control_regrets[:nr]) / nr
            t_reg = sum(float(x) for x in treatment_regrets[:nr]) / nr
            regret_summary = {
                "control_mean_regret": c_reg,
                "treatment_mean_regret": t_reg,
                "delta_regret": t_reg - c_reg,
            }

    return {
        "status": "COMPUTED",
        "experimental_unit": "parent" if parent_ids is not None else "case",
        "n": n,
        "control_rate": c_rate,
        "treatment_rate": t_rate,
        "delta_rate": delta,
        "gains": gains,
        "losses": losses,
        "exact_mcnemar": mcnemar,
        "significant_unadjusted": None if clustered else float(mcnemar["p_value"]) < alpha,
        "parent_summary": parent_clusters,
        "regret_summary": regret_summary,
    }


def adjust_multiple_comparisons(pvalues: Mapping[str, float]) -> dict[str, Any]:
    """Wrapper over Holm-Bonferroni adjustment labeling exploratory vs confirmatory scope cleanly."""
    if not pvalues:
        return {"adjusted_p_values": {}, "rejected": {}, "family_size": 0}
    adj = holm_bonferroni_adjust(dict(pvalues))
    adj["family_size"] = len(pvalues)
    adj["scope_note"] = "Holm-Bonferroni adjusts strictly within this declared comparison family; exploratory reruns remain unadjusted."
    return adj


def summarize_replication_accounting(
    entries: Sequence[Mapping[str, Any]],
    *,
    intra_group_rho: float = 0.0,
) -> dict[str, Any]:
    """D23 effective sample size and pseudoreplication check across an experimental cohort."""
    groups: dict[str, int] = {}
    unique_hashes: set[str] = set()
    for i, e in enumerate(entries):
        gid = str(e.get("replication_group_id") or e.get("seed") or f"entry-{i}")
        groups[gid] = groups.get(gid, 0) + 1
        if e.get("parameter_sha256"):
            unique_hashes.add(str(e["parameter_sha256"]))
    n_groups = len(groups)
    m_avg = len(entries) / max(1, n_groups)
    n_eff = compute_d23_effective_n(n_groups, m_avg, intra_group_rho)
    return {
        "total_entries": len(entries),
        "independent_groups": n_groups,
        "unique_parameter_hashes": len(unique_hashes),
        "m_per_group": m_avg,
        "intra_group_rho": intra_group_rho,
        "n_eff": n_eff,
    }
