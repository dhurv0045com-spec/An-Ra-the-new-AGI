"""Stage S5: Unified continual skill acquisition, active procedural data engine, and meta-learning strategy."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import SEEDS
from .capacity import branch_tensor_batch, branching_family
from .models import FactorizedModularCore, expand_modular_fmc


def jobs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Part A: Unified continual skill acquisition sequence
    for arm in (
        "scratch_joint",
        "sequential_ft",
        "freeze_all",
        "replay_35",
        "selective_plasticity_replay",
        "expanded_modular_replay",
    ):
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S5-continual-{arm}-s{seed}",
                    "worker": "continual",
                    "stage": "S5_continual",
                    "subtask": "continual",
                    "arm": arm,
                    "seed": seed,
                    "updates_per_phase": 192,
                    "profile_group": "S_SMALL",
                }
            )
    # Part B: Active procedural data engine vs static/shuffled controls
    for arm in ("fixed", "fresh_uniform", "competence_adaptive"):
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S5-data-{arm}-s{seed}",
                    "worker": "continual",
                    "stage": "S5_data_engine",
                    "subtask": "data_engine",
                    "arm": arm,
                    "seed": seed,
                    "updates": 384,
                    "profile_group": "S_SMALL",
                }
            )
    # Part C: Bounded learning-strategy selection across diverse regimes
    for arm in ("selector_learned", "selector_controls"):
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S5-strategy-{arm}-s{seed}",
                    "worker": "continual",
                    "stage": "S5_strategy",
                    "subtask": "strategy",
                    "arm": arm,
                    "seed": seed,
                    "updates": 256,
                    "profile_group": "S_SMALL",
                }
            )
    return rows


def _skill_batch(rng: np.random.Generator, skill: int, batch_size: int):
    # Skill 1: short base hop (n=16,k=4,d=2,no branch)
    # Skill 2: medium hop + mem write/read (n=24,k=6,d=3,branch)
    # Skill 3: composed longer branching (n=32,k=8,d=4,branch)
    n, k, d, req = {1: (16, 4, 2, False), 2: (24, 6, 3, True), 3: (32, 8, 4, True)}[skill]
    return [branching_family(rng, n, k, d, require_branch=req)[int(rng.integers(8))] for _ in range(batch_size)]


def _eval_skill(model: FactorizedModularCore, seed: int, skill: int, families: int, dev: torch.device) -> float:
    n, k, d, req = {1: (16, 4, 2, False), 2: (24, 6, 3, True), 3: (32, 8, 4, True)}[skill]
    model.eval()
    wins = 0
    with torch.no_grad():
        for i in range(families):
            cases = branching_family(np.random.default_rng([seed, i, 5500 + skill]), n, k, d, require_branch=req)
            e, q, o, m, alt_o, y = branch_tensor_batch(cases, dev)
            pred = model(e, q, o, m, alt_o).argmax(-1)
            wins += int((pred == y).all())
    return wins / max(1, families)


def _run_continual(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    updates = 2 if canary else int(job.get("updates_per_phase", 192))
    eval_fams = 6 if canary else 48
    bsz = 4 if canary else 16
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    model = FactorizedModularCore(num_entities=128, num_relations=16, width=96, num_heads=4, seed=seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    history: list[list[float]] = []

    for phase in (1, 2, 3):
        if arm == "freeze_all" and phase == 2:
            for p in model.parameters():
                p.requires_grad_(False)
        elif arm == "expanded_modular_replay" and phase == 2:
            larger = FactorizedModularCore(num_entities=128, num_relations=16, width=192, num_heads=6, seed=seed).to(dev)
            expand_modular_fmc(model, larger)
            model = larger
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4 * math.sqrt(96.0 / 192.0))
        elif arm == "selective_plasticity_replay" and phase == 2:
            for n, p in model.named_parameters():
                if n.startswith("entities."):
                    p.requires_grad_(False)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)

        for step in range(updates):
            rng = np.random.default_rng([seed, phase, step, 5101])
            if arm == "scratch_joint":
                sk = int(rng.choice([1, 2, 3]))
            elif arm in {"replay_35", "selective_plasticity_replay", "expanded_modular_replay"} and phase > 1 and rng.random() < 0.35:
                sk = int(rng.integers(1, phase))
            else:
                sk = phase
            batch = _skill_batch(rng, sk, bsz)
            e, q, o, m, alt_o, y = branch_tensor_batch(batch, dev)
            trainable = [p for p in model.parameters() if p.requires_grad]
            if trainable:
                model.train()
                opt.zero_grad(set_to_none=True)
                loss = F.nll_loss(model(e, q, o, m, alt_o).clamp_min(1e-30).log(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

        history.append([_eval_skill(model, seed, s, eval_fams, dev) for s in (1, 2, 3)])

    final_scores = history[-1]
    old_retention = (final_scores[0] - history[0][0] + final_scores[1] - history[1][1]) / 2.0
    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "phase_accuracy_matrix": history,
        "final_joint_mean": sum(final_scores) / 3.0,
        "skill3_acquisition": final_scores[2],
        "backward_transfer": old_retention,
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


def _run_data_engine(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    updates = 2 if canary else int(job.get("updates", 384))
    bsz = 4 if canary else 16
    eval_fams = 6 if canary else 48
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    model = FactorizedModularCore(num_entities=128, num_relations=16, width=96, num_heads=4, seed=seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tiers = ((16, 4, 2, False), (24, 6, 3, True), (32, 8, 4, True))
    tier_weights = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    fixed_pool = [branching_family(np.random.default_rng([seed, i, 6101]), 24, 6, 3, require_branch=True) for i in range(16)]
    structural_hashes: set[str] = set()

    for step in range(updates):
        rng = np.random.default_rng([seed, step, 6202])
        if arm == "fixed":
            batch = [fixed_pool[int(rng.integers(len(fixed_pool)))][int(rng.integers(8))] for _ in range(bsz)]
        elif arm == "fresh_uniform":
            n, k, d, req = tiers[int(rng.integers(len(tiers)))]
            batch = [branching_family(rng, n, k, d, require_branch=req)[int(rng.integers(8))] for _ in range(bsz)]
        else:
            probs = tier_weights / tier_weights.sum()
            chosen_idx = int(rng.choice(len(tiers), p=probs))
            n, k, d, req = tiers[chosen_idx]
            batch = [branching_family(rng, n, k, d, require_branch=req)[int(rng.integers(8))] for _ in range(bsz)]
        for case in batch:
            sig = hashlib.sha256(case[2].tobytes() + case[3].tobytes()).hexdigest()[:16]
            structural_hashes.add(sig)

        e, q, o, m, alt_o, y = branch_tensor_batch(batch, dev)
        model.train()
        opt.zero_grad(set_to_none=True)
        mass = model(e, q, o, m, alt_o)
        loss = F.nll_loss(mass.clamp_min(1e-30).log(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if arm == "competence_adaptive" and (step + 1) % 8 == 0:
            # Update difficulty sampling weights from training error rate without touching eval splits
            with torch.no_grad():
                err = float((mass.argmax(-1) != y).float().mean())
                tier_weights[chosen_idx] = 0.7 * tier_weights[chosen_idx] + 0.3 * (0.2 + 2.0 * err)

    hard_acc = _eval_skill(model, seed, 3, eval_fams, dev)
    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "hardest_tier_complete": hard_acc,
        "unique_structural_signatures": len(structural_hashes),
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


def _run_strategy(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    """Bounded learning-strategy selection across regimes with held-out regime evaluation."""
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    updates = 4 if canary else int(job.get("updates", 256))
    rng = np.random.default_rng(seed + 7707)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    # 4 regimes: 0=noisy_easy, 1=compositional_hard, 2=retention_shift, 3=scarce_data
    # 5 strategies: 0=more_data, 1=error_focus, 2=consolidation_replay, 3=extra_compute, 4=capacity_expand
    # True utility matrix (train regimes 0..2, held-out regime 3 has different optimal strategy!)
    payoff = np.array(
        [
            [0.85, 0.55, 0.50, 0.52, 0.45],  # regime 0 -> more_data
            [0.50, 0.68, 0.55, 0.88, 0.84],  # regime 1 -> extra_compute / expand
            [0.48, 0.60, 0.90, 0.54, 0.58],  # regime 2 -> consolidation_replay
            [0.62, 0.89, 0.52, 0.65, 0.82],  # regime 3 (held-out) -> error_focus
        ],
        dtype=np.float32,
    )

    def feat(regime: int, noise: np.ndarray) -> np.ndarray:
        # Observable diagnostic state: [error_rate, forgetting_rate, data_scarcity, complexity]
        base = np.array(
            [
                [0.45, 0.05, 0.10, 0.20],
                [0.60, 0.10, 0.20, 0.90],
                [0.35, 0.85, 0.25, 0.45],
                [0.75, 0.15, 0.85, 0.70],
            ],
            dtype=np.float32,
        )[regime]
        return (base + noise).astype(np.float32)

    selector = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 5)).to(dev)
    opt = torch.optim.AdamW(selector.parameters(), lr=3e-3)
    for _ in range(updates):
        xs, ys = [], []
        for _ in range(16):
            reg = int(rng.integers(0, 3))  # train only on regimes 0, 1, 2
            xs.append(feat(reg, rng.normal(0, 0.04, 4)))
            ys.append(int(payoff[reg].argmax()))
        x_t = torch.tensor(np.stack(xs), device=dev)
        y_t = torch.tensor(ys, device=dev)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(selector(x_t), y_t)
        loss.backward()
        opt.step()

    # Evaluate on held-out regime 3 (unfamiliar optimal strategy)
    selector.eval()
    n_eval = 16 if canary else 256
    learned_u, random_u, oracle_u = [], [], []
    best_fixed_idx = int(payoff[:3].mean(0).argmax())
    fixed_u = []
    with torch.no_grad():
        for _ in range(n_eval):
            f = feat(3, rng.normal(0, 0.04, 4))
            pred = int(selector(torch.tensor(f, device=dev).unsqueeze(0)).argmax())
            rand_a = int(rng.integers(0, 5))
            learned_u.append(float(payoff[3, pred]))
            random_u.append(float(payoff[3, rand_a]))
            fixed_u.append(float(payoff[3, best_fixed_idx]))
            oracle_u.append(float(payoff[3].max()))

    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": selector.state_dict(), "seed": seed}, ckpt)
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": job["arm"],
        "seed": seed,
        "heldout_learned_utility": float(np.mean(learned_u)),
        "heldout_best_fixed_utility": float(np.mean(fixed_u)),
        "heldout_random_utility": float(np.mean(random_u)),
        "heldout_oracle_utility": float(np.mean(oracle_u)),
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


def run(job: Mapping[str, Any], output: Path, device: str) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    st = job.get("subtask")
    if st == "continual":
        return _run_continual(job, output, dev)
    if st == "data_engine":
        return _run_data_engine(job, output, dev)
    if st == "strategy":
        return _run_strategy(job, output, dev)
    raise ValueError(f"unknown S5 subtask: {st}")
