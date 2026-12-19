"""Controlled V7 shared-basis stream: overlap, saturation, and task routing."""
from __future__ import annotations
import math
import random
from research.gen_c_v7_breakthroughs.hexcore_v7_mechanisms import LayerwiseCSBGSNPAdapter


def run(seed: int) -> dict:
    rng = random.Random(seed)
    d, tasks, cap = 8, 32, 4
    # Paired scales, signs and evaluation inputs across the two streams.
    scales = [rng.uniform(0.5, 1.5) * (-1 if rng.random() < 0.5 else 1) for _ in range(tasks)]
    xs = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(tasks)]
    def experiment(n_directions: int) -> dict:
        adapter = LayerwiseCSBGSNPAdapter(d, d, novelty_energy_threshold=1e-8, max_atoms=cap)
        initial = []
        reports = []
        for tid in range(tasks):
            direction = tid % n_directions
            mat = [[scales[tid] if i == direction and j == direction else 0.0 for j in range(d)] for i in range(d)]
            # Repeated identical sketches deliberately make task identity unobservable.
            adapter.consolidate_task_delta(tid, mat, mean_input_sketch=[1.0] + [0.0] * (d - 1), max_new_atoms=1)
            initial.append(adapter.forward_delta(xs[tid], task_id=tid))
            reports.append({"task": tid, "direction": direction, "atoms": len(adapter.atoms),
                            "residual_ratio": float(sum((adapter.forward_delta([1.0 if k == j else 0.0 for k in range(d)], task_id=tid)[i] - mat[i][j]) ** 2 for i in range(d) for j in range(d)) / max(1e-12, scales[tid] ** 2))})
        drift = max(abs(a - b) for tid in range(tasks) for a,b in zip(initial[tid], adapter.forward_delta(xs[tid], task_id=tid)))
        oracle_sse = inferred_sse = 0.0
        correct_route = 0
        for tid in range(tasks):
            direction = tid % n_directions
            target = [scales[tid] * xs[tid][direction] if i == direction else 0.0 for i in range(d)]
            oracle = adapter.forward_delta(xs[tid], task_id=tid)
            inferred = adapter.forward_delta(xs[tid])
            correct_route += int(adapter.route_task(xs[tid]) == tid)
            oracle_sse += sum((a-b)**2 for a,b in zip(oracle,target))
            inferred_sse += sum((a-b)**2 for a,b in zip(inferred,target))
        return {"tasks": reports, "atoms_final": len(adapter.atoms), "parameter_count": adapter.param_count(),
                "oracle_max_retention_drift": drift, "oracle_mse": oracle_sse / (tasks*d),
                "inferred_mse": inferred_sse / (tasks*d), "routing_accuracy": correct_route / tasks,
                "mean_new_task_residual_ratio": sum(r['residual_ratio'] for r in reports)/tasks,
                "at_capacity_tasks": sum(r['atoms'] == cap for r in reports)}
    overlap, novel = experiment(2), experiment(8)
    return {"seed": seed, "tests": {"oracle_retention_overlap": overlap['oracle_max_retention_drift'] < 1e-10,
                                   "oracle_retention_novel": novel['oracle_max_retention_drift'] < 1e-10,
                                   "capacity_respected": novel['atoms_final'] <= cap},
            "paired_outcomes": {"overlap": overlap, "novel": novel},
            "limits": ["Synthetic supplied rank-one task matrices, not trained task discovery or real data.",
                       "Sketches are intentionally indistinguishable: routing accuracy is an observability stress test, not a universal estimate.",
                       "Frozen old outputs under oracle IDs do not imply plasticity after capacity saturates."]}
