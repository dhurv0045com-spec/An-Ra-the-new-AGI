"""Stage S3: Function-preserving growth into genuinely new intelligence (single + repeated S->M->L growth)."""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch.nn import functional as F

from . import SEEDS
from .capacity import branch_tensor_batch, branching_family
from .models import FactorizedModularCore, expand_modular_fmc


def jobs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Stage-A donor + 6 matched arms on Stage-B (conditional branching + memory-bind)
    arms = (
        "compact_continued",
        "scratch_large",
        "expanded_unfrozen",
        "expanded_selective_freeze",
        "expanded_gradual_unfreeze",
        "expanded_replay_consolidation",
        "two_step_repeated_growth",
    )
    for arm in arms:
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S3-{arm}-s{seed}",
                    "worker": "growth",
                    "stage": "S3_growth",
                    "arm": arm,
                    "seed": seed,
                    "updates_a": 256,
                    "updates_b": 256,
                    "profile_group": "S_SMALL" if arm == "compact_continued" else "S_LARGE",
                }
            )
    return rows


def _eval_stage_a(model: FactorizedModularCore, seed: int, families: int, dev: torch.device) -> float:
    model.eval()
    wins = 0
    with torch.no_grad():
        for i in range(families):
            cases = branching_family(np.random.default_rng([seed, i, 3101]), 32, 6, 3, require_branch=False)
            e, q, o, m, alt_o, y = branch_tensor_batch(cases, dev)
            pred = model(e, q, o, m, alt_o).argmax(-1)
            wins += int((pred == y).all())
    return wins / max(1, families)


def _eval_stage_b(model: FactorizedModularCore, seed: int, families: int, dev: torch.device, *, ablate: str | None = None) -> float:
    model.eval()
    wins = 0
    with torch.no_grad():
        for i in range(families):
            cases = branching_family(np.random.default_rng([seed, i, 3202]), 48, 12, 5, require_branch=True)
            e, q, o, m, alt_o, y = branch_tensor_batch(cases, dev)
            if ablate and hasattr(model, "ablate_mechanism"):
                with model.ablate_mechanism(ablate):
                    pred = model(e, q, o, m, alt_o).argmax(-1)
            else:
                pred = model(e, q, o, m, alt_o).argmax(-1)
            wins += int((pred == y).all())
    return wins / max(1, families)


def _train_steps(
    model: FactorizedModularCore,
    opt: torch.optim.Optimizer,
    seed: int,
    updates: int,
    *,
    require_branch: bool,
    canary: bool,
    dev: torch.device,
    replay_ratio: float = 0.0,
    unfreeze_at: int | None = None,
    hooks: list | None = None,
) -> int:
    rows_seen = 0
    model.train()
    for step in range(updates):
        if unfreeze_at is not None and step == unfreeze_at and hooks:
            for h in hooks:
                h.remove()
            hooks.clear()
        rng = np.random.default_rng([seed, step, 7101 if require_branch else 7001])
        use_branch = require_branch and (rng.random() >= replay_ratio)
        n = 32 if not use_branch else 48
        k = 6 if not use_branch else 12
        d = 3 if not use_branch else 5
        batch = [branching_family(rng, n, k, d, require_branch=use_branch)[int(rng.integers(8))] for _ in range(4 if canary else 16)]
        rows_seen += len(batch)
        e, q, o, m, alt_o, y = branch_tensor_batch(batch, dev)
        opt.zero_grad(set_to_none=True)
        mass = model(e, q, o, m, alt_o)
        loss = F.nll_loss(mass.clamp_min(1e-30).log(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return rows_seen


def run(job: Mapping[str, Any], output: Path, device: str) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    dev = torch.device(device)
    torch.manual_seed(seed)

    updates_a = 2 if canary else int(job.get("updates_a", 256))
    updates_b = 2 if canary else int(job.get("updates_b", 256))
    eval_fams = 8 if canary else 64
    t0 = time.perf_counter()
    donor_rows = 0
    child_rows = 0
    preservation_max_diff = 0.0

    # Train compact Stage-A learner (except scratch_large which starts fresh on Stage-B)
    small = FactorizedModularCore(num_entities=128, num_relations=16, width=96, num_heads=4, seed=seed).to(dev)
    if arm != "scratch_large":
        opt_a = torch.optim.AdamW(small.parameters(), lr=3e-4)
        donor_rows += _train_steps(small, opt_a, seed, updates_a, require_branch=False, canary=canary, dev=dev)
    stage_a_before = _eval_stage_a(small, seed, eval_fams, dev)

    hooks = []
    if arm == "compact_continued":
        model = small
        opt_b = torch.optim.AdamW(model.parameters(), lr=3e-4)
    elif arm == "scratch_large":
        model = FactorizedModularCore(num_entities=128, num_relations=16, width=768, num_heads=8, seed=seed).to(dev)
        opt_b = torch.optim.AdamW(model.parameters(), lr=3e-4 * math.sqrt(96.0 / 768.0))
    elif arm == "two_step_repeated_growth":
        med = FactorizedModularCore(num_entities=128, num_relations=16, width=256, num_heads=6, seed=seed).to(dev)
        expand_modular_fmc(small, med)
        opt_m = torch.optim.AdamW(med.parameters(), lr=3e-4 * math.sqrt(96.0 / 256.0))
        child_rows += _train_steps(med, opt_m, seed + 100, updates_b // 2, require_branch=True, canary=canary, dev=dev, replay_ratio=0.3)
        model = FactorizedModularCore(num_entities=128, num_relations=16, width=768, num_heads=8, seed=seed).to(dev)
        # Measure preservation at Step 2 expansion
        probe_cases = branching_family(np.random.default_rng([seed, 0, 3101]), 32, 6, 3, require_branch=False)
        pe, pq, po, pm, pa, _ = branch_tensor_batch(probe_cases, dev)
        with torch.no_grad():
            pre = med(pe, pq, po, pm, pa).clone()
            expand_modular_fmc(med, model)
            post = model(pe, pq, po, pm, pa)
            preservation_max_diff = float((pre - post).abs().max())
        opt_b = torch.optim.AdamW(model.parameters(), lr=3e-4 * math.sqrt(96.0 / 768.0))
    else:
        model = FactorizedModularCore(num_entities=128, num_relations=16, width=768, num_heads=8, seed=seed).to(dev)
        probe_cases = branching_family(np.random.default_rng([seed, 0, 3101]), 32, 6, 3, require_branch=False)
        pe, pq, po, pm, pa, _ = branch_tensor_batch(probe_cases, dev)
        with torch.no_grad():
            pre = small(pe, pq, po, pm, pa).clone()
            expand_modular_fmc(small, model)
            post = model(pe, pq, po, pm, pa)
            preservation_max_diff = float((pre - post).abs().max())
        if arm in {"expanded_selective_freeze", "expanded_gradual_unfreeze"}:
            # Freeze original head projections and core embedding slice
            for h in range(small.num_heads):
                for pname in ("q_heads", "k_heads", "rq_heads", "rk_heads"):
                    p = getattr(model, pname)[h].weight
                    m = torch.ones_like(p)
                    m[: small.head_dim, : small.width] = 0.0
                    hooks.append(p.register_hook(lambda g, mask=m: g * mask))
        opt_b = torch.optim.AdamW(model.parameters(), lr=3e-4 * math.sqrt(96.0 / 768.0))

    replay_r = 0.35 if arm == "expanded_replay_consolidation" else 0.0
    unfreeze_step = (updates_b // 3) if arm == "expanded_gradual_unfreeze" else None
    child_rows += _train_steps(
        model,
        opt_b,
        seed + 200,
        updates_b if arm != "two_step_repeated_growth" else updates_b // 2,
        require_branch=True,
        canary=canary,
        dev=dev,
        replay_ratio=replay_r,
        unfreeze_at=unfreeze_step,
        hooks=hooks,
    )

    stage_a_after = _eval_stage_a(model, seed, eval_fams, dev)
    stage_b_after = _eval_stage_b(model, seed, eval_fams, dev)
    stage_b_ablated = _eval_stage_b(model, seed, eval_fams, dev, ablate="drop_new_heads")

    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)

    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "donor_rows_seen": donor_rows,
        "child_rows_seen": child_rows,
        "total_rows_seen": donor_rows + child_rows,
        "preservation_max_diff": preservation_max_diff,
        "stage_a_before": stage_a_before,
        "stage_a_after": stage_a_after,
        "retention_delta": stage_a_after - stage_a_before,
        "stage_b_after": stage_b_after,
        "new_pathway_lesion_drop": stage_b_after - stage_b_ablated,
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }
