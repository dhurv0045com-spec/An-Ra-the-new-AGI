"""Stage S2: Deconfounded curriculum vs shuffled order & Useful Capacity (FactorizedModularCore)."""
from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.palantiri import amp_autocast_context
from experiments.avendi_y8b.surface import TypedExecutor, family as typed_family, tensor_batch
from . import SEEDS
from .models import FactorizedModularCore


def jobs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Part A: Deconfounded typed surface (width x routing x lr_scaled + staged vs exact-multiset shuffled curriculum)
    for seed in SEEDS:
        for width in (96, 3091):
            for route in ("joint", "factorized"):
                rows.append(
                    {
                        "id": f"S2-surface-{route}-w{width}-lr_scaled-s{seed}",
                        "worker": "capacity",
                        "stage": "S2_deconfound",
                        "subtask": "surface",
                        "arm": f"{route}_lr_scaled",
                        "route": route,
                        "width": width,
                        "seed": seed,
                        "lr": 3e-4 * math.sqrt(96.0 / width),
                        "updates": 512,
                        "profile_group": "S_LARGE" if width >= 512 else "S_SMALL",
                    }
                )
        for order_mode in ("staged_curriculum", "shuffled_curriculum"):
            rows.append(
                {
                    "id": f"S2-curriculum-{order_mode}-w96-s{seed}",
                    "worker": "capacity",
                    "stage": "S2_curriculum",
                    "subtask": "surface",
                    "arm": order_mode,
                    "route": "factorized",
                    "schedule_mode": order_mode,
                    "width": 96,
                    "seed": seed,
                    "lr": 3e-4,
                    "updates": 512,
                    "profile_group": "S_SMALL",
                }
            )

    # Part B: Genuine Useful-Capacity Compositional Memory-Branching Benchmark
    # Compare FMC-small (~80K), TypedExecutor-3091 (~19M width-only), FMC-large (~19M), and FMC-large-ablated
    for seed in SEEDS:
        for arm, width, heads in (
            ("fmc_small", 96, 4),
            ("typed_width_only_3091", 3091, 1),
            ("fmc_large", 1536, 8),
            ("fmc_large_ablated", 1536, 8),
            ("fmc_large_sham_router", 1536, 8),
            ("fmc_small_branch_test", 192, 4),
        ):
            rows.append(
                {
                    "id": f"S2-useful-{arm}-w{width}-s{seed}",
                    "worker": "capacity",
                    "stage": "S2_useful_capacity",
                    "subtask": "compositional_branch",
                    "arm": arm,
                    "width": width,
                    "num_heads": heads,
                    "seed": seed,
                    "updates": 512,
                    "profile_group": "S_LARGE" if width >= 512 else "S_SMALL",
                }
            )
    return rows


def curriculum_schedule(seed: int, updates: int, mode: str) -> list[tuple[int, int, int]]:
    """Exact multiset of (n, k, d) tiers for staged vs shuffled curriculum."""
    tiers = ((8, 2, 1), (16, 2, 2), (32, 4, 4), (64, 8, 6))
    staged = [tiers[min(3, 4 * step // max(1, updates))] for step in range(updates)]
    if mode == "staged_curriculum":
        return staged
    if mode == "shuffled_curriculum":
        rng = random.Random(seed * 997 + updates)
        shuffled = list(staged)
        rng.shuffle(shuffled)
        return shuffled
    raise ValueError(f"unknown schedule mode: {mode}")


def branching_family(
    rng: np.random.Generator,
    n: int = 32,
    relations: int = 8,
    depth: int = 4,
    *,
    require_branch: bool = True,
) -> list[tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Generate a compositional graph task with working-memory write, conditional branch, and read.

    Returns 8 conjugated/permuted sibling cases per family so memorization of surface IDs fails.
    """
    tables = np.stack([rng.permutation(n) for _ in range(relations)])
    ops = rng.integers(relations, size=depth)
    alt_ops = rng.integers(relations, size=depth)
    op_modes = np.zeros(depth, dtype=np.int64)
    if require_branch and depth >= 3:
        # Step 0 writes to working memory, optional penultimate step reads mem,
        # and the final step performs a conditional branch on mem so cond_proj receives direct gradient.
        op_modes[0] = 1  # write_mem_follow
        if depth >= 4:
            op_modes[depth - 2] = 3  # read_mem_hop
        op_modes[depth - 1] = 2  # cond_branch_on_mem

    start = int(rng.integers(n))
    alternate = (start + 1) % n

    def follow(tab: np.ndarray, q_ent: int) -> int:
        cur = q_ent
        mem0 = q_ent
        for t in range(depth):
            m = int(op_modes[t])
            active = mem0 if m == 3 else cur
            r_idx = int(alt_ops[t]) if (m == 2 and (mem0 % 2 == 1)) else int(ops[t])
            nxt = int(tab[r_idx, active])
            if m == 1:
                mem0 = nxt
            cur = nxt
        return int(cur)

    rename = rng.permutation(n)
    renamed = np.empty_like(tables)
    renamed[:, rename] = rename[tables]
    cases = []
    for tab, perm in ((tables, np.arange(n)), (renamed, rename)):
        for q in (start, alternate):
            ans = follow(tab, int(perm[q]))
            r_idx, s_idx = np.indices(tab.shape)
            edges = np.stack((s_idx.flatten(), r_idx.flatten(), tab.flatten()), axis=1)
            order = rng.permutation(len(edges))
            for ix in (order, order[::-1]):
                cases.append((edges[ix].copy(), int(perm[q]), ops.copy(), op_modes.copy(), alt_ops.copy(), ans))
    return cases


def branch_tensor_batch(cases: list[tuple], device: torch.device) -> tuple[torch.Tensor, ...]:
    cols = list(zip(*cases))
    return tuple(torch.as_tensor(np.stack(c), device=device) for c in cols)


def _run_surface(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    width = int(job["width"])
    route = str(job.get("route", "joint"))
    sched_mode = str(job.get("schedule_mode", "random"))
    updates = 2 if canary else int(job.get("updates", 512))
    families_eval = 8 if canary else 128

    torch.manual_seed(seed)
    model = TypedExecutor(width, route=route).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(job.get("lr", 3e-4)))
    schedule = curriculum_schedule(seed, updates, sched_mode) if sched_mode in {"staged_curriculum", "shuffled_curriculum"} else None

    ckpt = output / f"{job['id']}.pt"
    t0 = time.perf_counter()
    for step in range(updates):
        rng = np.random.default_rng([seed, step, 431])
        if schedule is not None:
            n, k, d = schedule[step]
        else:
            n, k, d = int(rng.choice([8, 16, 32])), int(rng.choice([2, 4])), int(rng.choice([1, 2, 4]))
        batch = [typed_family(rng, n, k, d)[int(rng.integers(8))] for _ in range(4 if canary else 16)]
        e, q, o, y = tensor_batch(batch, dev)
        opt.zero_grad(set_to_none=True)
        mass = model(e, q, o)
        loss = F.nll_loss(mass.clamp_min(1e-30).log(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    torch.save({"job_id": job["id"], "model": model.state_dict(), "width": width, "route": route, "seed": seed}, ckpt)

    tiers = [(16, 2, 2), (64, 4, 4), (16, 8, 4)] if canary else [(16, 2, 2), (64, 2, 2), (128, 2, 2), (16, 8, 2), (16, 2, 8), (64, 4, 8)]
    model.eval()
    tier_scores: dict[str, int] = {}
    total_complete = 0
    with torch.no_grad():
        for n, k, d in tiers:
            wins = 0
            for i in range(families_eval):
                cases = typed_family(np.random.default_rng([seed, i, 817, n, k, d]), n, k, d)
                e, q, o, y = tensor_batch(cases, dev)
                pred = model(e, q, o).argmax(-1)
                wins += int((pred == y).all())
            tier_scores[f"{n}x{k}x{d}"] = wins
            total_complete += wins
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": job["arm"],
        "seed": seed,
        "width": width,
        "parameters": sum(p.numel() for p in model.parameters()),
        "updates_completed": updates,
        "tier_complete": tier_scores,
        "complete_families": total_complete,
        "total_families": len(tiers) * families_eval,
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


def _run_useful_capacity(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    width = int(job["width"])
    heads = int(job.get("num_heads", 4))
    updates = 2 if canary else int(job.get("updates", 512))
    families_eval = 8 if canary else 128

    torch.manual_seed(seed)
    if arm == "typed_width_only_3091":
        model: nn.Module = TypedExecutor(width, route="factorized").to(dev)
    else:
        model = FactorizedModularCore(num_entities=128, num_relations=16, width=width, num_heads=heads, seed=seed).to(dev)

    lr = 3e-4 * math.sqrt(96.0 / max(96, width))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    t0 = time.perf_counter()
    for step in range(updates):
        rng = np.random.default_rng([seed, step, 901])
        n = int(rng.choice([16, 32, 64]))
        k = int(rng.choice([4, 8, 12]))
        d = int(rng.choice([3, 4, 6]))
        batch = [branching_family(rng, n, k, d, require_branch=True)[int(rng.integers(8))] for _ in range(4 if canary else 16)]
        e, q, o, m, alt_o, y = branch_tensor_batch(batch, dev)
        opt.zero_grad(set_to_none=True)
        with amp_autocast_context(dev, use_amp=False):
            if arm == "typed_width_only_3091":
                mass = model(e, q, o)
            else:
                mass = model(e, q, o, m, alt_o)
            loss = F.nll_loss(mass.clamp_min(1e-30).log(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "width": width, "seed": seed}, ckpt)

    model.eval()
    wins = 0
    ablated_wins = 0
    with torch.no_grad():
        for i in range(families_eval):
            cases = branching_family(np.random.default_rng([seed, i, 9901]), 64, 12, 5, require_branch=True)
            e, q, o, m, alt_o, y = branch_tensor_batch(cases, dev)
            if arm == "typed_width_only_3091":
                pred = model(e, q, o).argmax(-1)
                wins += int((pred == y).all())
                ablated_wins = wins
            else:
                if arm == "fmc_large_sham_router":
                    with model.ablate_mechanism("shuffle_router"):
                        pred = model(e, q, o, m, alt_o).argmax(-1)
                elif arm == "fmc_large_ablated":
                    with model.ablate_mechanism("erase_memory"):
                        pred = model(e, q, o, m, alt_o).argmax(-1)
                else:
                    pred = model(e, q, o, m, alt_o).argmax(-1)
                wins += int((pred == y).all())
                with model.ablate_mechanism("shuffle_router"):
                    apred = model(e, q, o, m, alt_o).argmax(-1)
                ablated_wins += int((apred == y).all())

    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "width": width,
        "parameters": sum(p.numel() for p in model.parameters()),
        "updates_completed": updates,
        "complete_families": wins,
        "total_families": families_eval,
        "complete_rate": wins / max(1, families_eval),
        "ablated_complete_families": ablated_wins,
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


def run(job: Mapping[str, Any], output: Path, device: str) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    if job.get("subtask") == "compositional_branch":
        return _run_useful_capacity(job, output, dev)
    return _run_surface(job, output, dev)
