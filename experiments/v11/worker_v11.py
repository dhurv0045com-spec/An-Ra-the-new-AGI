"""ELENDIL V11 · Briareus V5 training worker (auxiliary parse, unseen-rows R3, always-on CSB-GSNP v3)."""

from __future__ import annotations

import math
import random
from typing import Any

import torch

from experiments.v10.world_v10 import make_v10_multitask_continual_batch, make_v10_r3_in_r2_composed_episode
from experiments.v11.world_v11 import (
    make_v11_binding_episode,
    make_v11_code_trace_episode,
    make_v11_r3_mod11_episode,
)


def lr_schedule_mult(step: int, total_updates: int) -> float:
    if total_updates < 20:
        return 1.0
    warmup = max(1, int(0.05 * total_updates))
    if step < warmup:
        return float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total_updates - warmup)))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_v11_optimizer(
    model: torch.nn.Module,
    *,
    main_lr: float,
    bank_lr: float,
    bank_wd: float = 0.15,
) -> torch.optim.AdamW:
    bank_params = list(model.bank_parameters()) if hasattr(model, "bank_parameters") else []
    bank_ids = {id(p) for p in bank_params}
    main_params = [p for p in model.parameters() if id(p) not in bank_ids and p.requires_grad]
    groups = [{"params": main_params, "lr": main_lr, "weight_decay": 0.01, "group_name": "main", "base_lr": main_lr}]
    if bank_params:
        groups.append({"params": bank_params, "lr": bank_lr, "weight_decay": bank_wd, "group_name": "demo_bank", "base_lr": bank_lr})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def _pad_raw(seqs: list[list[int]]) -> list[list[int]]:
    max_t = max(len(s) for s in seqs)
    return [s + [0] * (max_t - len(s)) for s in seqs]


def make_r2_raw_batch(seed: int, step: int, bsz: int, total_u: int, rng: random.Random, *, raw_prob: float = 0.7) -> dict[str, Any]:
    frac = step / float(max(1, total_u))
    if frac < 0.20:
        length = rng.choice((1, 2, 4))
    elif frac < 0.50:
        length = rng.choice((4, 6, 8))
    else:
        length = rng.choice((4, 6, 8, 12))
    use_raw = rng.random() < raw_prob
    eps = [
        make_v11_binding_episode(
            f"v11r2-{seed}-{step}-{i}",
            length=length,
            slots=4,
            modulus=7,
            inert_pad=(rng.choice((0, 4, 8, 12)) if use_raw else 0),
            distractor_tokens=(rng.choice((0, 2, 4)) if use_raw and i % 3 == 2 else 0),
            interleave_pad=False,
            all_written=True,
        )
        for i in range(bsz)
    ]
    if use_raw:
        return {
            "initial": [e["initial"] for e in eps],
            "raw_tokens": _pad_raw([e["raw_tokens"] for e in eps]),
            "adj": [e["adj"] for e in eps],
            "final": [e["final"] for e in eps],
            "n_steps": length,
            "step_dst": [e["step_dst"] for e in eps],
            "step_src": [e["step_src"] for e in eps],
            "step_a": [e["step_a"] for e in eps],
            "step_b": [e["step_b"] for e in eps],
            "step_branch_taken": [[1.0] * length for _ in eps],
            "step_trace": [e["step_trace"] for e in eps],
        }
    return {
        "initial": [e["initial"] for e in eps],
        "program": [[list(op) for op in e["program"]] for e in eps],
        "adj": [e["adj"] for e in eps],
        "final": [e["final"] for e in eps],
    }


def make_code_batch(seed: int, step: int, bsz: int, total_u: int, rng: random.Random) -> dict[str, Any]:
    frac = step / float(max(1, total_u))
    if frac < 0.20:
        length = rng.choice((1, 2))
    elif frac < 0.50:
        length = rng.choice((2, 3, 4))
    else:
        length = rng.choice((3, 4, 6))
    eps = [
        make_v11_code_trace_episode(
            f"v11code-{seed}-{step}-{i}",
            length=length,
            slots=4,
            modulus=7,
            with_branch=True,
            with_distractor=(i % 2 == 1),
            all_written=(i % 2 == 0 and length >= 4),
        )
        for i in range(bsz)
    ]
    return {
        "initial": [e["initial"] for e in eps],
        "raw_tokens": _pad_raw([e["raw_bytes"] for e in eps]),
        "final": [e["final"] for e in eps],
        "n_steps": length,
        "step_dst": [e["step_dst"] for e in eps],
        "step_src": [e["step_src"] for e in eps],
        "step_a": [e["step_a"] for e in eps],
        "step_b": [e["step_b"] for e in eps],
        "step_cond_r": [e["step_cond_r"] for e in eps],
        "step_branch_taken": [e["step_branch_taken"] for e in eps],
        "step_trace": [e["step_trace"] for e in eps],
    }


def make_r3_batch(seed: int, step: int, bsz: int) -> dict[str, Any]:
    eps = [make_v11_r3_mod11_episode(f"v11r3-{seed}-{step}-{i}", ambiguous=(i % 4 == 3)) for i in range(bsz)]
    max_k = max(len(e["model_demos"]) for e in eps)
    demos_pad = [e["model_demos"] + [e["model_demos"][-1]] * (max_k - len(e["model_demos"])) for e in eps]
    return {
        "initial": [[e["model_query_x"]] for e in eps],
        "demos": demos_pad,
        "final": [[e["model_query_y"]] for e in eps],
        "abstain_target": [1.0 if e["abstain_expected"] else 0.0 for e in eps],
        "all_unseen_xs": [e["all_unseen_xs"] for e in eps],
        "all_unseen_ys": [e["all_unseen_ys"] for e in eps],
    }


def make_r3_in_r2_batch(seed: int, step: int, bsz: int) -> dict[str, Any]:
    eps = [make_v10_r3_in_r2_composed_episode(f"v11r3r2-{seed}-{step}-{i}", length=4, slots=4, split="train") for i in range(bsz)]
    return {
        "initial": [e["initial"] for e in eps],
        "demos": [e["model_demos"] for e in eps],
        "program": [[list(op) for op in e["program"]] for e in eps],
        "adj": [e["adj"] for e in eps],
        "final": [e["final"] for e in eps],
    }


def make_r4_abc_batch(seed: int, step: int, bsz: int, total_u: int, rep_pol: str) -> dict[str, Any]:
    b1 = max(1, total_u // 3)
    b2 = max(b1 + 1, (2 * total_u) // 3)
    phase = 0 if step < b1 else (1 if step < b2 else 2)
    task = ("A", "B", "C")[phase]
    batch = make_v10_multitask_continual_batch(task, seed=seed, step=step, batch_size=bsz)
    if phase >= 1 and rep_pol != "none":
        prev_tasks = ("A",) if phase == 1 else ("A", "B")
        take = max(1, bsz // 2)
        keep = bsz - take
        primary_len = len(batch["program"][0])
        rep_init, rep_prog, rep_final, rep_mask = [], [], [], []
        for i in range(take):
            old_t = prev_tasks[i % len(prev_tasks)]
            rb = make_v10_multitask_continual_batch(old_t, seed=seed + 77 + i, step=step, batch_size=1, length=1)
            p = rb["program"][0]
            rep_init.append(rb["initial"][0])
            rep_prog.append(p + [[0, 0, 0]] * (primary_len - len(p)))
            rep_final.append(rb["final"][0])
            rep_mask.append([1.0] * len(p) + [0.0] * (primary_len - len(p)))
        batch["initial"] = batch["initial"][:keep] + rep_init
        batch["program"] = batch["program"][:keep] + rep_prog
        batch["final"] = batch["final"][:keep] + rep_final
        batch["step_mask"] = [[1.0] * primary_len for _ in range(keep)] + rep_mask
    return batch


def make_v11_step_batch(job: dict[str, Any], step: int) -> dict[str, Any]:
    seed = int(job["seed"])
    bsz = int(job["batch"])
    family = str(job["family"])
    rid = str(job["recipe_id"])
    total_u = max(1, int(job["updates"]))
    rep_pol = str(job.get("replay_policy", "none"))
    rng = random.Random(f"v11-batch-{rid}-{seed}-{step}")

    if family == "R2_RAW":
        return make_r2_raw_batch(seed, step, bsz, total_u, rng, raw_prob=0.75)
    if family == "CODE":
        return make_code_batch(seed, step, bsz, total_u, rng)
    if family == "R3":
        if step % 5 == 4:
            return make_r3_in_r2_batch(seed, step, max(8, bsz // 2))
        return make_r3_batch(seed, step, bsz)
    if family == "R4_ABC":
        return make_r4_abc_batch(seed, step, bsz, total_u, rep_pol)
    if family == "UNIFIED":
        slot = step % 9
        if slot in (0, 1):
            return make_r2_raw_batch(seed, step, bsz, total_u, rng, raw_prob=0.70)
        if slot in (2, 3):
            return make_code_batch(seed, step, bsz, total_u, rng)
        if slot in (4, 5):
            r3_bsz = bsz if job.get("tiny") else max(64, bsz * 4)
            return make_r3_batch(seed, step, r3_bsz)
        if slot == 6:
            return make_r3_in_r2_batch(seed, step, bsz)
        return make_r4_abc_batch(seed, step, bsz, total_u, rep_pol)
    raise ValueError(f"Unknown V11 family: {family!r}")


__all__ = ["build_v11_optimizer", "lr_schedule_mult", "make_v11_step_batch"]
