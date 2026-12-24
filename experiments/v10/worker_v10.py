"""ELENDIL V10 · Briareus V4 worker with multi-group AdamW, A->B->C continual protection,
unified multi-capability training stream, and exact Palantiri checkpoint/resume.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping

import torch

from anra_v5.palantiri import (
    restore_exact_training_snapshot,
    save_exact_training_snapshot,
)
from experiments.v10.briareus_v4 import build_v10_model, compute_v10_loss
from experiments.v10.eval_v10 import eval_r4_abc_retention, evaluate_v10_panels
from experiments.v10.gauntlet_v10_stress import evaluate_v10_gauntlet_stress
from experiments.v10.judge_v10 import evaluate_v10_with_gauntlet
from experiments.v10.world_v10 import (
    make_v10_binding_episode,
    make_v10_code_trace_episode,
    make_v10_multitask_continual_batch,
    make_v10_r3_in_r2_composed_episode,
    make_v10_r3_mod11_episode,
)


def _lr_schedule_mult(step: int, total_updates: int) -> float:
    if total_updates < 20:
        return 1.0
    warmup = max(1, int(0.05 * total_updates))
    if step < warmup:
        return float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total_updates - warmup)))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_v10_optimizer(model: torch.nn.Module, *, main_lr: float, bank_lr: float) -> torch.optim.AdamW:
    """Build multi-param-group AdamW giving FactorizedBayesianBankV2 unscaled high LR."""
    bank_params = list(model.bank_parameters()) if hasattr(model, "bank_parameters") else []
    bank_ids = {id(p) for p in bank_params}
    main_params = [p for p in model.parameters() if id(p) not in bank_ids and p.requires_grad]
    groups = [{"params": main_params, "lr": main_lr, "weight_decay": 0.01, "group_name": "main", "base_lr": main_lr}]
    if bank_params:
        groups.append({"params": bank_params, "lr": bank_lr, "weight_decay": 0.01, "group_name": "demo_bank", "base_lr": bank_lr})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def _pad_raw_batch(seqs: list[list[int]]) -> list[list[int]]:
    max_t = max(len(s) for s in seqs)
    return [s + [0] * (max_t - len(s)) for s in seqs]


def _make_r2_batch(seed: int, step: int, bsz: int, total_u: int, tiny: bool, rng: random.Random, *, raw_prob: float = 0.5) -> dict[str, Any]:
    if tiny:
        length = 3
    else:
        frac = step / float(max(1, total_u))
        if frac < 0.20:
            length = rng.choice((1, 2))
        elif frac < 0.50:
            length = rng.choice((2, 4, 6))
        else:
            length = rng.choice((4, 6, 8, 12, 16))
    use_raw = rng.random() < raw_prob
    eps = [
        make_v10_binding_episode(
            f"v10r2-{seed}-{step}-{i}",
            length=length,
            slots=4,
            modulus=7,
            split="train",
            inert_pad=(rng.choice((0, 2, 4)) if use_raw else 0),
            distractor_tokens=(rng.choice((0, 2, 3)) if use_raw and i % 3 == 2 else 0),
            interleave_pad=(use_raw and i % 4 == 1),
        )
        for i in range(bsz)
    ]
    if use_raw:
        return {
            "initial": [e["initial"] for e in eps],
            "raw_tokens": _pad_raw_batch([e["raw_tokens"] for e in eps]),
            "adj": [e["adj"] for e in eps],
            "final": [e["final"] for e in eps],
            "n_steps": length,
        }
    return {
        "initial": [e["initial"] for e in eps],
        "program": [[list(op) for op in e["program"]] for e in eps],
        "adj": [e["adj"] for e in eps],
        "final": [e["final"] for e in eps],
    }


def _make_r3_batch(seed: int, step: int, bsz: int) -> dict[str, Any]:
    eps = [
        make_v10_r3_mod11_episode(f"v10r3-{seed}-{step}-{i}", ambiguous=(i % 4 == 3), split="train")
        for i in range(bsz)
    ]
    max_k = max(len(e["model_demos"]) for e in eps)
    demos_pad = [e["model_demos"] + [e["model_demos"][-1]] * (max_k - len(e["model_demos"])) for e in eps]
    return {
        "initial": [[e["model_query_x"]] for e in eps],
        "demos": demos_pad,
        "final": [[e["model_query_y"]] for e in eps],
        "abstain_target": [1.0 if e["abstain_expected"] else 0.0 for e in eps],
    }


def _make_r3_in_r2_batch(seed: int, step: int, bsz: int, length: int = 4) -> dict[str, Any]:
    eps = [
        make_v10_r3_in_r2_composed_episode(f"v10r3r2-{seed}-{step}-{i}", length=length, slots=4, split="train")
        for i in range(bsz)
    ]
    return {
        "initial": [e["initial"] for e in eps],
        "demos": [e["model_demos"] for e in eps],
        "program": [[list(op) for op in e["program"]] for e in eps],
        "adj": [e["adj"] for e in eps],
        "final": [e["final"] for e in eps],
    }


def _make_r4_abc_batch(seed: int, step: int, bsz: int, total_u: int, rep_pol: str) -> tuple[dict[str, Any], int]:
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
            rep_len = 1 if rep_pol == "primitive" else (4 if rep_pol == "whole" else (1 if (step + i) % 2 == 0 else 4))
            rb = make_v10_multitask_continual_batch(old_t, seed=seed + 77 + i, step=step, batch_size=1, length=rep_len)
            p = rb["program"][0]
            rep_init.append(rb["initial"][0])
            rep_prog.append(p + [[0, 0, 0]] * (primary_len - len(p)))
            rep_final.append(rb["final"][0])
            rep_mask.append([1.0] * len(p) + [0.0] * (primary_len - len(p)))
        batch["initial"] = batch["initial"][:keep] + rep_init
        batch["program"] = batch["program"][:keep] + rep_prog
        batch["final"] = batch["final"][:keep] + rep_final
        batch["step_mask"] = [[1.0] * primary_len for _ in range(keep)] + rep_mask
    return batch, phase


def _make_code_trace_batch(seed: int, step: int, bsz: int, total_u: int, tiny: bool, rng: random.Random) -> dict[str, Any]:
    if tiny:
        length = 3
        with_branch = True
    else:
        frac = step / float(max(1, total_u))
        if frac < 0.20:
            length = 1
            with_branch = (step % 2 == 1)
        elif frac < 0.50:
            length = rng.choice((2, 3))
            with_branch = True
        else:
            length = rng.choice((2, 4, 6))
            with_branch = True
    eps = [
        make_v10_code_trace_episode(
            f"v10code-{seed}-{step}-{i}",
            length=length,
            slots=4,
            modulus=7,
            with_branch=with_branch,
            with_distractor=(i % 2 == 1),
            split="train",
        )
        for i in range(bsz)
    ]
    return {
        "initial": [e["initial"] for e in eps],
        "raw_tokens": _pad_raw_batch([e["raw_tokens"] if "raw_tokens" in e else e["raw_bytes"] for e in eps]),
        "final": [e["final"] for e in eps],
        "n_steps": length,
    }


def _make_step_batch(job: Mapping[str, Any], step: int) -> tuple[dict[str, Any], int]:
    seed = int(job["seed"])
    bsz = int(job["batch"])
    family = str(job["family"])
    rid = str(job["recipe_id"])
    tiny = bool(job.get("tiny", False))
    total_u = max(1, int(job["updates"]))
    rep_pol = str(job.get("replay_policy", "none"))
    rng = random.Random(f"v10-batch-{rid}-{seed}-{step}")

    if family == "R2":
        return _make_r2_batch(seed, step, bsz, total_u, tiny, rng, raw_prob=0.5), 0
    if family == "R3":
        if step % 4 == 3:
            return _make_r3_in_r2_batch(seed, step, max(8, bsz // 2) if not tiny else bsz, length=3 if tiny else 4), 0
        return _make_r3_batch(seed, step, bsz), 0
    if family == "R4_ABC":
        return _make_r4_abc_batch(seed, step, bsz, total_u, rep_pol)
    if family == "CODE":
        return _make_code_trace_batch(seed, step, bsz, total_u, tiny, rng), 0
    if family == "UNIFIED":
        slot = step % 6
        if slot in (0, 1):
            return _make_r2_batch(seed, step, bsz, total_u, tiny, rng, raw_prob=0.5), 0
        if slot == 2:
            return _make_r3_batch(seed, step, bsz), 0
        if slot == 3:
            return _make_r3_in_r2_batch(seed, step, bsz, length=3 if tiny else 4), 0
        if slot == 4:
            return _make_r4_abc_batch(seed, step, bsz, total_u, rep_pol)
        return _make_code_trace_batch(seed, step, bsz, total_u, tiny, rng), 0
    raise ValueError(f"Unknown V10 family: {family!r}")


def _model_param_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_v10_job(
    job: Mapping[str, Any],
    work_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    source_commit: str = "dev",
    stop_after_updates: int | None = None,
    deadline_epoch: float | None = None,
    resume_from: str | Path | None = None,
    run_gauntlet_eval: bool = True,
    override_width: int | None = None,
) -> dict[str, Any]:
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    job_id = str(job["id"])
    job_dir = Path(work_dir) / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = job_dir / "exact_resume.pt"
    eval_dir = job_dir / "gauntlet_eval"

    total_updates = int(job["updates"])
    eff_batch = int(job["batch"])
    seed = int(job["seed"])
    family = str(job["family"])
    rid = str(job["recipe_id"])
    parent_id = f"v10-{rid}-{job['scale']}-{seed}"

    model = build_v10_model(
        rid,
        scale=str(job["scale"]),
        seed=seed,
        num_values=int(job.get("num_values", 16)),
        override_width=override_width,
    ).to(dev)
    param_count = sum(p.numel() for p in model.parameters())
    main_lr = float(job["lr"]) * min(1.0, (512.0 / max(1, model.width)) ** 0.5)
    bank_lr = float(job.get("bank_lr", model.recipe.bank_lr))
    optimizer = build_v10_optimizer(model, main_lr=main_lr, bank_lr=bank_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    start_step = 0
    history: list[dict[str, Any]] = []
    retention_probes: dict[str, Any] = {}
    boundary_state: dict[str, torch.Tensor] | None = None

    if resume_from is not None:
        snap = restore_exact_training_snapshot(
            resume_from,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            expected_parent_id=parent_id,
            expected_planned_updates=total_updates,
            expected_effective_batch_size=eff_batch,
        )
        start_step = int(snap["cursor"]["update_index"])
        hist_file = job_dir / "history.json"
        if hist_file.is_file():
            history = json.loads(hist_file.read_text(encoding="utf-8"))
        probes_file = job_dir / "retention_probes.json"
        if probes_file.is_file():
            retention_probes = json.loads(probes_file.read_text(encoding="utf-8"))

    b1 = max(1, total_updates // 3)
    b2 = max(b1 + 1, (2 * total_updates) // 3)
    probe_map = {}
    if family == "R4_ABC":
        for off in (0, 4, 8, 16):
            if b1 + off < total_updates:
                probe_map[b1 + off] = f"B+{off}"
            if b2 + off < total_updates:
                probe_map[b2 + off] = f"C+{off}"

    interrupted = False
    t0 = time.monotonic()

    print(
        f"[V10] START {job_id} scale={job['scale']} w={model.width} params={param_count:,} "
        f"dev={dev} amp={use_amp} upd={start_step}->{total_updates} main_lr={main_lr:.2e} bank_lr={bank_lr:.2e}",
        flush=True,
    )

    for step in range(start_step, total_updates):
        step_t0 = time.monotonic()
        torch.manual_seed(seed * 1000003 + step)
        mult = _lr_schedule_mult(step, total_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult

        batch, phase = _make_step_batch(job, step)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
        with amp_ctx:
            loss, metrics = compute_v10_loss(model, batch, device=dev)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        # Pillar 1: Surgical multi-batch SVD capture & incremental consolidation across A -> B -> C
        if family in ("R4_ABC", "UNIFIED") and hasattr(model, "protector") and model.protector.mode != "none":
            in_r4_step = (family == "R4_ABC") or (step % 6 == 4)
            is_pre_b1 = max(0, b1 - 16) <= step < b1 - 1
            is_pre_b2 = max(b1, b2 - 16) <= step < b2 - 1
            if in_r4_step and (is_pre_b1 or is_pre_b2):
                model.protector.accumulate_grad(model)
            elif step in (b1 - 1, b2 - 1):
                snap_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
                model.protector.consolidate(model, snap_grads)
                if step == b1 - 1 or boundary_state is None:
                    boundary_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif in_r4_step and step >= b1:
                model.protector.project_gradients(model)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        sec = time.monotonic() - step_t0
        history.append({"update": step + 1, "seconds": round(sec, 5), **metrics})

        if step in probe_map:
            retention_probes[probe_map[step]] = eval_r4_abc_retention(
                model, seed=seed, tiny=bool(job.get("tiny", False)), device=dev
            )

        if (step + 1) == 1 or (step + 1) % 256 == 0 or (step + 1) == total_updates:
            print(
                f"[V10] {job_id} upd={step + 1}/{total_updates} loss={metrics['total']:.4f} "
                f"ce={metrics['ce']:.4f} anc={metrics['anchor']:.4f} {sec:.3f}s/upd",
                flush=True,
            )

        hit_stop = stop_after_updates is not None and (step + 1) >= stop_after_updates
        hit_deadline = deadline_epoch is not None and time.time() >= deadline_epoch
        if (hit_stop or hit_deadline) and (step + 1) < total_updates:
            (job_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (job_dir / "retention_probes.json").write_text(json.dumps(retention_probes, indent=2), encoding="utf-8")
            save_exact_training_snapshot(
                ckpt_path,
                parent_id=parent_id,
                parent_sha256=None,
                planned_updates=total_updates,
                effective_batch_size=eff_batch,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                cursor={"update_index": step + 1},
                data_ownership={"job_id": job_id, "seed": seed},
            )
            interrupted = True
            break

    elapsed_s = round(time.monotonic() - t0, 4)
    (job_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if retention_probes:
        (job_dir / "retention_probes.json").write_text(json.dumps(retention_probes, indent=2), encoding="utf-8")

    if interrupted:
        return {
            "job_id": job_id,
            "status": "INTERRUPTED_RESUMABLE",
            "updates_done": len(history),
            "planned_updates": total_updates,
            "param_count": param_count,
            "width": model.width,
            "checkpoint_path": str(ckpt_path),
            "elapsed_seconds": elapsed_s,
            "native_eval": None,
            "retention_probes": retention_probes,
            "gauntlet_eval": None,
        }

    ckpt_path.unlink(missing_ok=True)
    param_sha = _model_param_sha(model)

    is_s50_confirm = str(job.get("wave", "")) == "v10_s50_sealed_confirm" and not bool(job.get("tiny", False))
    native_eval = evaluate_v10_panels(
        model,
        job,
        boundary_state=boundary_state,
        device=dev,
        include_sealed=is_s50_confirm,
    )
    stress_bundle = evaluate_v10_gauntlet_stress(
        model,
        job,
        device=dev,
        include_sealed=is_s50_confirm,
    )

    gauntlet_out = None
    if run_gauntlet_eval:
        gauntlet_out = evaluate_v10_with_gauntlet(
            model,
            subject_id=job_id,
            seed=seed,
            device=dev,
            out_dir=eval_dir,
            include_sealed=is_s50_confirm,
            training_metadata={
                "model_name": "Briareus-V4",
                "recipe_id": rid,
                "optimizer": job["optimizer"],
                "updates": total_updates,
                "param_count": param_count,
                "param_sha": param_sha,
            },
        )

    cold_ok = bool(gauntlet_out and gauntlet_out["cold_rescore"]["digest_verified"]) if run_gauntlet_eval else True
    receipt = {
        "job_id": job_id,
        "status": "COMPLETE" if cold_ok else "TRAINING_COMPLETE_EVAL_INCOMPLETE",
        "updates_done": len(history),
        "planned_updates": total_updates,
        "param_count": param_count,
        "width": model.width,
        "final_loss": history[-1]["total"] if history else None,
        "param_sha256": param_sha,
        "checkpoint_path": None,
        "elapsed_seconds": elapsed_s,
        "native_eval": native_eval,
        "gauntlet_v10_stress": stress_bundle["stress"],
        "component_audit": stress_bundle["component_audit"],
        "retention_probes": retention_probes,
        "gauntlet_eval_dir": str(eval_dir) if gauntlet_out is not None else None,
        "cold_rescore_verified": cold_ok if run_gauntlet_eval else False,
        "outcome": gauntlet_out["outcome"] if gauntlet_out is not None else None,
        "_gauntlet_stage1": gauntlet_out["stage1"] if gauntlet_out is not None else None,
    }
    disk_receipt = {k: v for k, v in receipt.items() if k != "_gauntlet_stage1"}
    (job_dir / "JOB_RECEIPT.json").write_text(json.dumps(disk_receipt, indent=2), encoding="utf-8")
    print(f"[V10] DONE {job_id} status={receipt['status']} elapsed={elapsed_s:.2f}s", flush=True)
    return receipt


__all__ = ["build_v10_optimizer", "run_v10_job"]
