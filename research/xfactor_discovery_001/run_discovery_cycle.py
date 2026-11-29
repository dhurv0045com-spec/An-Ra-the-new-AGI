"""Main Cycle 1 Autonomous Discovery Runner (AN-RA X-Factor / HEXCORE-CCGA).

Enforces live local compute verification BEFORE every stage, tracks CPU/RAM/time
budgets, persists resumable JSON checkpoints, and executes Phases 1-4:
  Phase 1: Exact Algebraic Audit (Parikh-SNF, Ambient Centralizer, KI, Exact CSP)
  Phase 2: Architecture x Algorithm Coupling Matrix (A1-A6 across environments)
  Phase 3: Automated Counterexample Hunt (CE-1 through CE-6)
  Phase 4: Zero-Retraining Few-Shot Composition Inference (m = 1..3 demos)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .algebra_analyzer import audit_environment_split
from .compute_guard import BudgetTracker, ComputeBudget, check_local_compute
from .counterexample_hunter import run_all_counterexamples
from .environments import build_all_environments, make_split
from .learners import (
    evaluate_model,
    train_a1_monolithic_mlp,
    train_a2_linear_modular,
    train_a3_simplex_modular,
    train_a4_homotopy_modular,
    train_a5_csp_symbolic,
    train_a6_evolutionary_monoid,
)
from .zero_retrain_solver import evaluate_zero_retrain_curve


STATE_DIR = Path(__file__).resolve().parent / "state"
CHECKPOINT_PATH = STATE_DIR / "checkpoint.json"
RESULTS_PATH = STATE_DIR / "cycle1_results.json"


def run_phase1_algebraic_audit() -> list[dict[str, Any]]:
    envs = build_all_environments()
    plan = [
        ("c4_cycle", "fixed_length2"),
        ("c4_cycle", "unimodular_anchored"),
        ("s3_natural", "fixed_length2"),
        ("s3_regular", "fixed_length2"),
        ("s4_natural", "fixed_length2"),
        ("s4_natural", "unimodular_anchored"),
        ("aperiodic_monoid", "fixed_length2"),
        ("aperiodic_monoid", "unimodular_anchored"),
        ("mixed_group_proj", "sabotage_mixed"),
        ("s4_natural", "partial_states"),
    ]
    return [audit_environment_split(envs[ename], make_split(envs[ename], sp)) for ename, sp in plan]


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    k = len(runs)
    r_opt = sum(1 for r in runs if r["converged_train"]) / k
    mean_train = sum(r["train_acc"] for r in runs) / k
    unseen_vals = [r["unseen_len2_acc"] for r in runs if r["unseen_len2_acc"] is not None]
    mean_unseen2 = (sum(unseen_vals) / len(unseen_vals)) if unseen_vals else None
    mean_len3 = sum(r["len3_acc"] for r in runs) / k
    mean_len4 = sum(r["len4_acc"] for r in runs) / k
    # Gauge alignment among converged runs
    conv_runs = [r for r in runs if r["converged_train"]]
    conv_len3 = (sum(r["len3_acc"] for r in conv_runs) / len(conv_runs)) if conv_runs else 0.0
    sv_vals = [r["op_min_sv"] for r in runs if r["op_min_sv"] is not None]
    mean_min_sv = (sum(sv_vals) / len(sv_vals)) if sv_vals else None
    return {
        "seeds": k,
        "R_opt": round(r_opt, 4),
        "mean_train_acc": round(mean_train, 4),
        "mean_unseen_len2_acc": None if mean_unseen2 is None else round(mean_unseen2, 4),
        "mean_len3_acc": round(mean_len3, 4),
        "mean_len4_acc": round(mean_len4, 4),
        "S_gauge_len3_given_converged": round(conv_len3, 4),
        "mean_op_min_sv": None if mean_min_sv is None else round(mean_min_sv, 5),
    }


def run_phase2_coupling_matrix() -> list[dict[str, Any]]:
    envs = build_all_environments()
    targets = [
        ("c4_cycle", "fixed_length2"),
        ("s3_natural", "fixed_length2"),
        ("s4_natural", "fixed_length2"),
        ("s4_natural", "unimodular_anchored"),
        ("aperiodic_monoid", "fixed_length2"),
        ("mixed_group_proj", "sabotage_mixed"),
    ]
    seeds = [0, 1, 2]
    matrix_rows: list[dict[str, Any]] = []

    for ename, sp_name in targets:
        env = envs[ename]
        split = make_split(env, sp_name)
        learners = [
            ("A1_monolithic_mlp", "adam_ce", lambda s: train_a1_monolithic_mlp(env, split, seed=s, steps=220, hidden=20)),
            ("A2_linear_modular", "L1_adam", lambda s: train_a2_linear_modular(env, split, "L1_adam", seed=s, fixed_ed=True, steps=1100)),
            ("A2_linear_modular", "L2_adam_wd", lambda s: train_a2_linear_modular(env, split, "L2_adam_wd", seed=s, fixed_ed=True, steps=1100, weight_decay=0.008)),
            ("A2_linear_modular", "L3_gauge_balanced", lambda s: train_a2_linear_modular(env, split, "L3_gauge_balanced", seed=s, fixed_ed=True, steps=1100)),
            ("A3_simplex_modular", "softmax_ce_anneal", lambda s: train_a3_simplex_modular(env, split, seed=s, steps=900)),
            ("A4_homotopy_modular", "homotopy_smooth_to_simplex", lambda s: train_a4_homotopy_modular(env, split, seed=s, steps=1100)),
            ("A5_csp_symbolic", "exact_csp", lambda s: train_a5_csp_symbolic(env, split, seed=s)),
            ("A6_evolutionary_monoid", "discrete_1_plus_lambda_es", lambda s: train_a6_evolutionary_monoid(env, split, seed=s)),
        ]
        for paradigm, alg, fn in learners:
            runs = [evaluate_model(fn(s), env, split) for s in seeds]
            agg = _aggregate_runs(runs)
            matrix_rows.append(
                {
                    "env": ename,
                    "split": sp_name,
                    "paradigm": paradigm,
                    "algorithm": alg,
                    **agg,
                }
            )
        print(f"  [Phase2] completed {ename}:{sp_name}", flush=True)
    return matrix_rows


def run_phase4_zero_retrain() -> dict[str, Any]:
    envs = build_all_environments()
    configs = [
        ("s3_natural", "fixed_length2"),
        ("s4_natural", "unimodular_anchored"),
        ("aperiodic_monoid", "unimodular_anchored"),
        ("c4_cycle", "fixed_length2"),
    ]
    out: dict[str, Any] = {}
    for ename, sp_name in configs:
        env = envs[ename]
        split = make_split(env, sp_name)
        m_a2_l1 = train_a2_linear_modular(env, split, "L1_adam", seed=0, fixed_ed=True)
        m_a4 = train_a4_homotopy_modular(env, split, seed=0)
        m_a5 = train_a5_csp_symbolic(env, split, seed=0)

        words = split.test_len3[:18]
        out[f"{ename}:{sp_name}"] = {
            "A2_L1_continuous": evaluate_zero_retrain_curve(m_a2_l1, env, words, (1, 2, 3), mode="continuous_soft"),
            "A4_homotopy_continuous": evaluate_zero_retrain_curve(m_a4, env, words, (1, 2, 3), mode="continuous_soft"),
            "A5_csp_mitm": evaluate_zero_retrain_curve(m_a5, env, words, (1, 2, 3), mode="rounded_mitm"),
        }
    return out


def main() -> None:
    budget = ComputeBudget(
        max_ram_mb=512.0,
        min_free_ram_gb=1.0,
        min_free_disk_gb=1.0,
        max_stage_seconds=90.0,
        max_total_seconds=300.0,
        max_storage_mb=20.0,
    )
    pre_snap = check_local_compute(budget, stage_label="cycle1_start", state_dir=STATE_DIR)
    tracker = BudgetTracker(budget=budget, checkpoint_path=CHECKPOINT_PATH)

    results: dict[str, Any] = {"pre_run_compute": pre_snap}

    p1 = tracker.run_stage("phase1_algebraic_audit", run_phase1_algebraic_audit)
    results["phase1_algebraic_audit"] = p1
    tracker.save_checkpoint(results)

    p2 = tracker.run_stage("phase2_coupling_matrix", run_phase2_coupling_matrix)
    results["phase2_coupling_matrix"] = p2
    tracker.save_checkpoint(results)

    p3 = tracker.run_stage("phase3_counterexamples", run_all_counterexamples)
    results["phase3_counterexamples"] = p3
    tracker.save_checkpoint(results)

    p4 = tracker.run_stage("phase4_zero_retrain", run_phase4_zero_retrain)
    results["phase4_zero_retrain"] = p4
    results["budget_summary"] = {
        "total_elapsed_s": round(tracker.total_elapsed(), 4),
        "stage_logs": tracker.stage_logs,
    }
    tracker.save_checkpoint(results)

    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[CYCLE1_COMPLETE] Saved results to {RESULTS_PATH} in {tracker.total_elapsed():.2f}s")


if __name__ == "__main__":
    main()
