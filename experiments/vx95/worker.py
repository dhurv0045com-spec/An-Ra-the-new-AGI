"""VX9.5 worker using Palantiri V9.5 atomic warm parents & exact mid-update recovery.

Supports:
  - Deterministic training of any Briareus recipe (`R0`-`R5`, `Briareus-DG`, `BYTE`, `DONOR`).
  - Continual-learning A->B / B->A schedule with subspace consolidation & B+0/+2/+4/+8/+16/+32 probes.
  - Exact checkpoint/resume via `save_exact_training_snapshot` / `restore_exact_training_snapshot`.
  - Code-verified optimizer receipts (`AdamW` or `HexCoreMuonV3`).
  - Safe deadline interruption leaving exact resumable state on disk.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping

import torch

from anra_v5.palantiri import (
    WarmParentIdentity,
    publish_or_load_warm_parent,
    restore_exact_training_snapshot,
    save_exact_training_snapshot,
)
from experiments.vx95.briareus import BriareusModel, build_briareus, compute_briareus_loss
from experiments.vx95.judge import evaluate_briareus_with_gauntlet
from experiments.vx95.world_vx95 import make_r2_binding_episode, make_r4_continual_batch
from experiments.x9.objectives import build_runtime_optimizer_receipt, build_x9_optimizer


def _make_step_batch(job: Mapping[str, Any], step: int) -> dict[str, Any]:
    seed = int(job["seed"])
    bsz = int(job["batch"])
    family = str(job["family"])
    if family in ("R4", "DG"):
        boundary = max(1, int(job["updates"]) // 2)
        order = "ba" if "_ba_" in str(job["recipe_id"]) else "ab"
        phase = 1 if step >= boundary else 0
        task = ("A" if phase == 0 else "B") if order == "ab" else ("B" if phase == 0 else "A")
        return make_r4_continual_batch(task, seed=seed, step=step, batch_size=bsz)
    eps = [
        make_r2_binding_episode(f"{seed}-{step}-{i}", length=3, slots=4, modulus=7)
        for i in range(bsz)
    ]
    batch: dict[str, Any] = {
        "initial": [e["initial"] for e in eps],
        "program": [[list(op[:3]) for op in e["program"]] for e in eps],
        "adj": [e["adj"] for e in eps],
        "final": [e["final"] for e in eps],
    }
    if family in ("R3", "R5", "DG"):
        batch["demos"] = [[[1, 3], [2, 5], [4, 2]] for _ in eps]
        batch["abstain_target"] = [float(i % 2) for i in range(bsz)]
    return batch


def _model_param_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_job(
    job: Mapping[str, Any],
    work_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    source_commit: str = "dev",
    stop_after_updates: int | None = None,
    deadline_epoch: float | None = None,
    resume_from: str | Path | None = None,
    warm_parent_path: str | Path | None = None,
    run_gauntlet_eval: bool = True,
) -> dict[str, Any]:
    """Execute or resume a single VX9.5 job with exact Palantiri custody."""
    dev = torch.device(device)
    job_id = str(job["id"])
    job_dir = Path(work_dir) / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = job_dir / "exact_resume.pt"
    eval_dir = job_dir / "gauntlet_eval"

    total_updates = int(job["updates"])
    eff_batch = int(job["batch"])
    seed = int(job["seed"])
    parent_id = f"vx95-{job['recipe_id']}-{job['scale']}-{seed}"

    model: BriareusModel = build_briareus(
        str(job["recipe_id"]),
        scale=str(job["scale"]),
        seed=seed,
    ).to(dev)
    optimizer = build_x9_optimizer(
        model,
        optimizer_name=str(job["optimizer"]),
        lr=float(job["lr"]),
    )
    opt_receipt = build_runtime_optimizer_receipt(optimizer)

    start_step = 0
    history: list[dict[str, Any]] = []

    if warm_parent_path is not None:
        ident = WarmParentIdentity(
            parent_id=parent_id,
            source_commit=source_commit,
            architecture_id=str(job["recipe_id"]),
            scale=str(job["scale"]),
            seed=seed,
        )
        publish_or_load_warm_parent(
            warm_parent_path,
            identity=ident,
            model=model,
            optimizer=optimizer,
            cursor={"update_index": 0},
            allow_publish=True,
        )

    if resume_from is not None:
        snap = restore_exact_training_snapshot(
            resume_from,
            model=model,
            optimizer=optimizer,
            expected_parent_id=parent_id,
            expected_planned_updates=total_updates,
            expected_effective_batch_size=eff_batch,
        )
        start_step = int(snap["cursor"]["update_index"])
        hist_file = job_dir / "history.json"
        if hist_file.is_file():
            history = json.loads(hist_file.read_text(encoding="utf-8"))

    # Train loop with exact mid-run snapshot & continual-learning consolidation
    boundary = max(1, total_updates // 2)
    interrupted = False
    t0 = time.monotonic()

    for step in range(start_step, total_updates):
        # Deterministic per-step seeding keeps interrupted==uninterrupted bitwise on CPU
        torch.manual_seed(seed * 1000003 + step)
        batch = _make_step_batch(job, step)
        model.train()
        loss, metrics = compute_briareus_loss(model, batch, device=dev)
        optimizer.zero_grad()
        loss.backward()

        # Consolidate subspace at A->B / B->A phase boundary for R4 & DG
        if str(job["family"]) in ("R4", "DG") and step == boundary - 1:
            snap_grads = {
                n: p.grad.detach().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
            model.protector.consolidate(model, snap_grads)
        elif str(job["family"]) in ("R4", "DG") and step >= boundary:
            plasticity = float(1.0 - metrics["disagreement_mean"])
            model.protector.project_gradients(model, plasticity=plasticity)

        optimizer.step()
        history.append({"update": step + 1, **metrics})

        hit_stop = stop_after_updates is not None and (step + 1) >= stop_after_updates
        hit_deadline = deadline_epoch is not None and time.time() >= deadline_epoch
        if (hit_stop or hit_deadline) and (step + 1) < total_updates:
            (job_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            save_exact_training_snapshot(
                ckpt_path,
                parent_id=parent_id,
                parent_sha256=None,
                planned_updates=total_updates,
                effective_batch_size=eff_batch,
                model=model,
                optimizer=optimizer,
                cursor={"update_index": step + 1},
                data_ownership={"job_id": job_id, "seed": seed},
            )
            interrupted = True
            break

    elapsed_s = round(time.monotonic() - t0, 4)
    (job_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if interrupted:
        return {
            "job_id": job_id,
            "status": "INTERRUPTED_RESUMABLE",
            "updates_done": len(history),
            "planned_updates": total_updates,
            "checkpoint_path": str(ckpt_path),
            "optimizer_receipt": opt_receipt,
            "elapsed_seconds": elapsed_s,
            "gauntlet_eval": None,
        }

    # Final exact snapshot + weights digest
    save_exact_training_snapshot(
        ckpt_path,
        parent_id=parent_id,
        parent_sha256=None,
        planned_updates=total_updates,
        effective_batch_size=eff_batch,
        model=model,
        optimizer=optimizer,
        cursor={"update_index": total_updates},
        data_ownership={"job_id": job_id, "seed": seed},
    )
    param_sha = _model_param_sha(model)

    gauntlet_out = None
    if run_gauntlet_eval:
        gauntlet_out = evaluate_briareus_with_gauntlet(
            model,
            subject_id=job_id,
            seed=seed,
            device=dev,
            out_dir=eval_dir,
            training_metadata={
                "recipe_id": job["recipe_id"],
                "optimizer": job["optimizer"],
                "updates": total_updates,
                "param_sha": param_sha,
            },
        )

    receipt = {
        "job_id": job_id,
        "status": "COMPLETE" if (gauntlet_out is not None and gauntlet_out["cold_rescore"]["digest_verified"]) else "TRAINING_COMPLETE_EVAL_INCOMPLETE",
        "updates_done": len(history),
        "planned_updates": total_updates,
        "final_loss": history[-1]["total"] if history else None,
        "param_sha256": param_sha,
        "checkpoint_path": str(ckpt_path),
        "optimizer_receipt": opt_receipt,
        "elapsed_seconds": elapsed_s,
        "gauntlet_eval_dir": str(eval_dir) if gauntlet_out is not None else None,
        "cold_rescore_verified": bool(gauntlet_out and gauntlet_out["cold_rescore"]["digest_verified"]),
        "outcome": gauntlet_out["outcome"] if gauntlet_out is not None else None,
    }
    (job_dir / "JOB_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


__all__ = ["run_job"]
