#!/usr/bin/env python3
"""
Problem 1 Addendum: Supercritical Logit-Shock Phase Transition (matching Y8 d=3091 kappa = eta * d^(3/2))

Directly tests a genuinely collapsed wide model (d=64, supercritical lr=0.05 => kappa = 0.05 * 64^1.5 = 25.6,
same dimensionless shock regime as Y8 d=3091 at standard AdamW lr) vs matched small (d=16, lr=0.05 -> kappa=3.2)
and Theorem-1 muP-repaired wide (d=64, lr_w = 0.05 * (16/64)^1.5 = 0.00625, lr_e = 0.05 * (16/64)^0.5 = 0.025).
Runs ALL 5 frozen diagnostic interventions on the collapsed wide model.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from run_p1_y8_scaling_audit import (
    OUT_DIR,
    VOCAB_SIZE,
    PurePythonY7Executor,
    build_dataset,
)


def main():
    t0 = time.time()
    seeds = [7, 19, 41]
    d_small = 16
    d_wide = 64
    base_lr = 0.05  # Supercritical at d=64 (kappa = 25.6), well-conditioned at d=16 (kappa = 3.2)!
    n_updates = 140
    batch_size = 4

    interventions = [
        "native",
        "cosine_1.0",
        "cosine_8.0",
        "temp_0.25",
        "temp_0.5",
        "temp_2.0",
        "temp_4.0",
        "temp_8.0",
        "first_edge_gold_oracle",
        "every_step_oracle",
    ]

    rows: list[dict] = []
    arm_meta = {}

    for arm in ("small_supercrit_ref", "wide_supercrit_collapsed", "wide_supercrit_mup_repaired"):
        width = d_small if arm == "small_supercrit_ref" else d_wide
        if arm == "wide_supercrit_mup_repaired":
            lr_w = base_lr * ((d_small / d_wide) ** 1.5)
            lr_e = base_lr * ((d_small / d_wide) ** 0.5)
        else:
            lr_w = base_lr
            lr_e = base_lr

        iv_list = interventions if arm != "wide_supercrit_mup_repaired" else ["native", "cosine_8.0", "temp_4.0"]
        losses_by_seed = {}

        for seed in seeds:
            train_eps, confirm_eps = build_dataset(seed=seed, n_train=160, n_confirm_families=32)
            model = PurePythonY7Executor(VOCAB_SIZE, width, seed=seed)
            rng_b = random.Random(seed * 777 + 13)
            losses = []
            for upd in range(n_updates):
                batch = [train_eps[rng_b.randrange(len(train_eps))] for _ in range(batch_size)]
                loss = model.train_batch(batch, lr_w=lr_w, lr_e=lr_e, weight_decay=0.01)
                if upd in (0, 34, 69, 104, n_updates - 1):
                    losses.append(round(loss, 4))
            losses_by_seed[str(seed)] = losses

            for iv in iv_list:
                for ep in confirm_eps:
                    res = model.evaluate_episode(ep, iv)
                    res["seed"] = seed
                    res["model_arm"] = arm
                    res["width"] = width
                    res["intervention"] = iv
                    rows.append(res)

        arm_meta[arm] = {
            "width": width,
            "kappa_eta_d15": round(lr_w * (width ** 1.5), 3),
            "lr_w": round(lr_w, 6),
            "lr_e": round(lr_e, 6),
            "train_loss_checkpoints": losses_by_seed,
        }

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["model_arm"], r["intervention"])].append(r)

    evals = {}
    for (arm, iv), grp in sorted(grouped.items()):
        fam_ok = defaultdict(lambda: True)
        for r in grp:
            fam_ok[(r["seed"], r["family_id"])] &= bool(r["final_correct"])
        n_fam = len(fam_ok)
        fam_solved = sum(1 for v in fam_ok.values() if v)
        case_solved = sum(1 for r in grp if r["final_correct"])
        hop0_ok = sum(1 for r in grp if r["hop0_correct_edge_rank"] == 1)
        mean_rank = sum(r["hop0_correct_edge_rank"] for r in grp) / len(grp)
        mean_margin = sum(r["hop0_correct_edge_margin"] for r in grp) / len(grp)
        mean_leak = sum(r["soft_transport_leak_step0"] for r in grp) / len(grp)
        first_wrong = Counter(r["first_wrong_transition"] for r in grp)
        argmax_chg = sum(r["argmax_changed_vs_native_same_state"] for r in grp)

        nat_map = {(r["seed"], r["case_id"]): r["final_correct"] for r in grouped[(arm, "native")]}
        rescues = sum(1 for r in grp if (not nat_map[(r["seed"], r["case_id"])]) and r["final_correct"])
        regs = sum(1 for r in grp if nat_map[(r["seed"], r["case_id"])] and (not r["final_correct"]))

        nat_fam = defaultdict(lambda: True)
        for r in grouped[(arm, "native")]:
            nat_fam[(r["seed"], r["family_id"])] &= bool(r["final_correct"])
        fam_resc = sum(1 for k, v in fam_ok.items() if (not nat_fam[k]) and v)
        fam_regs = sum(1 for k, v in fam_ok.items() if nat_fam[k] and (not v))

        evals[f"{arm}__{iv}"] = {
            "families_solved": fam_solved,
            "families_total": n_fam,
            "family_acc_pct": round(100.0 * fam_solved / n_fam, 2),
            "cases_solved": case_solved,
            "cases_total": len(grp),
            "case_acc_pct": round(100.0 * case_solved / len(grp), 2),
            "hop0_top1_acc_pct": round(100.0 * hop0_ok / len(grp), 2),
            "mean_hop0_rank": round(mean_rank, 3),
            "mean_hop0_margin": round(mean_margin, 3),
            "mean_soft_transport_leak_step0": round(mean_leak, 4),
            "first_wrong_transition_counts": {str(k): int(v) for k, v in sorted(first_wrong.items())},
            "case_rescues_vs_native": rescues,
            "case_regressions_vs_native": regs,
            "family_rescues_vs_native": fam_resc,
            "family_regressions_vs_native": fam_regs,
            "temp_same_state_argmax_changes": argmax_chg,
        }

    # Append rows to p1_per_case.jsonl and merge into p1_summary.json
    per_case_path = OUT_DIR / "p1_per_case.jsonl"
    with per_case_path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary_path = OUT_DIR / "p1_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["supercritical_phase_transition_experiment"] = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "arms": arm_meta,
        "evaluations": evals,
    }
    summary["per_case_jsonl_rows"] = sum(1 for _ in per_case_path.open())
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"[P1 Supercritical DONE in {round(time.time() - t0, 2)}s] Total rows={summary['per_case_jsonl_rows']}")
    for k, v in evals.items():
        print(
            f"  {k:48s} | fam={v['families_solved']:2d}/{v['families_total']} ({v['family_acc_pct']:5.1f}%) "
            f"| case={v['cases_solved']:3d}/{v['cases_total']} ({v['case_acc_pct']:5.1f}%) "
            f"| hop0={v['hop0_top1_acc_pct']:5.1f}% | leak0={v['mean_soft_transport_leak_step0']:.3f} "
            f"| resc/reg={v['case_rescues_vs_native']:3d}/{v['case_regressions_vs_native']:3d} "
            f"| argmax_chg={v['temp_same_state_argmax_changes']}"
        )


if __name__ == "__main__":
    main()
