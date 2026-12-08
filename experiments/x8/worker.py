"""X8 single-job training & continual-learning worker with GAUNTLET milestone + causal audit hooks."""

from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Mapping

import torch
import torch.nn as nn

from anra_v5.palantiri import dump_json_safe, sanitize_for_json
from experiments.x7.objectives import _encode
from experiments.x8.data import (
    build_continual_task_batch,
    build_x8_split_catalog,
    make_voi_case,
    x8_training_batch,
)
from experiments.x8.feedback import EVIDENCE_SCHEMA
from experiments.x8.gauntlet import (
    diagnose_milestone,
    evaluate_complete_model,
    qualify_pretrain,
)
from experiments.x8.models import X8HexCoreCognitiveModel, build_x8_model
from experiments.x8.objectives import build_x8_optimizer, compute_x8_loss
from experiments.x8.plan import X8JobSpec


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_json_safe(payload) + "\n", encoding="utf-8")


def _spec_sha(job: X8JobSpec, source_commit: str) -> str:
    payload = {"job": job.to_dict(), "source_commit": source_commit}
    return hashlib.sha256(str(sorted(payload.items())).encode("utf-8")).hexdigest()


def _ewc_penalty(
    model: nn.Module,
    anchor_params: dict[str, torch.Tensor],
    fisher_diag: dict[str, torch.Tensor],
    lam: float = 25.0,
) -> torch.Tensor:
    loss = next(model.parameters()).new_zeros(())
    for name, p in model.named_parameters():
        if name in anchor_params and name in fisher_diag and p.requires_grad:
            loss = loss + (fisher_diag[name] * (p - anchor_params[name]).pow(2)).sum()
    return 0.5 * lam * loss


def _estimate_fisher(
    model: nn.Module,
    cases: list[dict[str, Any]],
    objective: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    loss, _ = compute_x8_loss(model, cases, objective=objective)
    loss.backward()
    anchors: dict[str, torch.Tensor] = {}
    fisher: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            anchors[name] = p.detach().clone()
            fisher[name] = p.grad.detach().pow(2).clamp_max(10.0).clone()
    model.zero_grad(set_to_none=True)
    return anchors, fisher


def run_x8_job(
    job: X8JobSpec,
    *,
    output_dir: str | Path,
    source_commit: str,
    device: str = "cpu",
    scale_override: str | None = None,
    updates_override: int | None = None,
    batch_size: int = 8,
    lr: float = 1e-4,
    strip_leaf_optimizer: bool = True,
    gauntlet_decision_sha256: str | None = None,
) -> dict[str, Any]:
    """Execute one X8 job end-to-end: GAUNTLET pre-train -> train + milestones -> post-train causal audit."""
    t0 = time.perf_counter()
    job_dir = Path(output_dir) / job.job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    scale = scale_override or job.scale
    total_updates = int(updates_override if updates_override is not None else job.updates)
    dev = torch.device(device)
    use_amp = dev.type == "cuda"

    # 1. Pre-training GAUNTLET qualification gate
    pre_qual = qualify_pretrain(
        job.architecture,
        job.objective,
        job.recipe,
        scale="tiny" if scale == "tiny" else scale,
        device=str(dev),
        seed=job.seed,
    )
    _write_json(job_dir / "GAUNTLET_PRETRAIN.json", pre_qual)
    if not pre_qual["passed"]:
        receipt = sanitize_for_json(
            {
                "job_id": job.job_id,
                "status": "REJECTED_PRETRAIN_GAUNTLET",
                "defects": pre_qual["defects"],
                "source_commit": source_commit,
                "spec": job.to_dict(),
            }
        )
        _write_json(job_dir / "receipt.json", receipt)
        return receipt

    # 2. Construct model, optimizer, scaler, and disjoint evaluation panels
    torch.manual_seed(job.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(job.seed)
        torch.cuda.reset_peak_memory_stats(dev)

    model = build_x8_model(job.architecture, scale=scale, seed=job.seed).to(dev)
    optimizer = build_x8_optimizer(model, objective=job.objective, lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    traj_sup = job.objective in ("n08-trajsup-ce", "hexcore-combined")
    splits = build_x8_split_catalog(
        per_split=16 if scale == "tiny" else 32,
        seed=80801,
        trajectory_supervision=False,  # shared scoring panel across objectives
    )
    import random as _random

    voi_rng = _random.Random(90901)
    voi_cases = [make_voi_case(voi_rng, index=i) for i in range(12 if scale == "tiny" else 24)]
    prior_cases = (
        build_continual_task_batch(0, seed=70701, step=0, batch_size=12)
        if job.continual_mode
        else None
    )

    milestones: list[dict[str, Any]] = []
    milestone_steps = sorted({max(1, total_updates // 2), total_updates})
    task_boundaries = (
        [total_updates // 3, (2 * total_updates) // 3]
        if job.continual_mode and total_updates >= 3
        else []
    )
    ewc_anchors: dict[str, torch.Tensor] = {}
    ewc_fisher: dict[str, torch.Tensor] = {}
    dsr_commits: list[dict[str, Any]] = []
    baseline_prior_acc: float | None = None
    last_loss_metrics: dict[str, Any] = {}

    # 3. Training loop (supports standard & sequential 3-task continual learning with N09 DSR / EWC / FT)
    model.train()
    for step in range(1, total_updates + 1):
        task_id = 0
        if task_boundaries:
            if step > task_boundaries[1]:
                task_id = 2
            elif step > task_boundaries[0]:
                task_id = 1

        cases = x8_training_batch(
            job.seed,
            step - 1,
            recipe=job.recipe,
            batch_size=batch_size,
            trajectory_supervision=traj_sup,
            task_id=task_id,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            loss, last_loss_metrics = compute_x8_loss(model, cases, objective=job.objective)
            if job.continual_mode == "ewc" and ewc_anchors:
                loss = loss + _ewc_penalty(model, ewc_anchors, ewc_fisher, lam=25.0)

        scaler.scale(loss).backward()
        if (
            job.continual_mode == "dsr_n09"
            and isinstance(model, X8HexCoreCognitiveModel)
            and model.use_dsr
            and model.dsr_layer is not None
        ):
            scaler.unscale_(optimizer)
            model.dsr_layer.project_and_enforce_()
        else:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (
            job.continual_mode == "dsr_n09"
            and isinstance(model, X8HexCoreCognitiveModel)
            and model.use_dsr
            and model.dsr_layer is not None
        ):
            model.dsr_layer.enforce_post_step_invariance_()

        # Commit task subspace / EWC Fisher at continual task boundaries
        if step in task_boundaries:
            task_probe_cases = build_continual_task_batch(task_id, seed=job.seed, step=step, batch_size=batch_size)
            if job.continual_mode == "ewc":
                ewc_anchors, ewc_fisher = _estimate_fisher(model, task_probe_cases, job.objective)
            elif (
                job.continual_mode == "dsr_n09"
                and isinstance(model, X8HexCoreCognitiveModel)
                and model.use_dsr
                and model.dsr_layer is not None
            ):
                with torch.no_grad():
                    ids, _, pos, mask, ends = _encode(
                        task_probe_cases, max_length=getattr(model, "max_ctx", 640), device=dev
                    )
                    fwd = model(ids, pos, mask, prompt_end_positions=ends)
                    if fwd.get("dsr_features") is not None:
                        cinfo = model.dsr_layer.commit_task(fwd["dsr_features"])
                        dsr_commits.append({"step": step, "task_id": task_id, **cinfo})
                # Rebuild optimizer cleanly if N09 expanded new parameters
                if dsr_commits and dsr_commits[-1].get("expanded"):
                    optimizer = build_x8_optimizer(model, objective=job.objective, lr=lr)

            if task_id == 0 and prior_cases is not None:
                m0 = diagnose_milestone(
                    model, step=step, loss_metrics=last_loss_metrics, dev_cases=splits["dev"], prior_cases=prior_cases
                )
                baseline_prior_acc = m0["prior_probe"]["exact_acc"] if m0.get("prior_probe") else None

        if step in milestone_steps:
            m = diagnose_milestone(
                model,
                step=step,
                loss_metrics=last_loss_metrics,
                dev_cases=splits["dev"],
                prior_cases=prior_cases,
                baseline_prior_acc=baseline_prior_acc,
            )
            milestones.append(m)

    # 4. Post-training GAUNTLET complete-model behavioral & causal ablation evaluation
    gauntlet_post = evaluate_complete_model(
        model,
        dev_cases=splits["dev"],
        transfer_cases=splits["transfer"],
        voi_cases=voi_cases,
        prior_cases=prior_cases,
    )
    _write_json(job_dir / "GAUNTLET_POSTTRAIN.json", gauntlet_post)
    _write_json(job_dir / "GAUNTLET_MILESTONES.json", {"milestones": milestones, "dsr_commits": dsr_commits})

    # 5. Atomic checkpoint persistence (strip optimizer for leaf jobs to save Kaggle disk)
    ckpt_payload: dict[str, Any] = {
        "job_id": job.job_id,
        "source_commit": source_commit,
        "spec": job.to_dict(),
        "gauntlet_decision_sha256": gauntlet_decision_sha256,
        "scale": scale,
        "updates": total_updates,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if not strip_leaf_optimizer:
        ckpt_payload["optimizer_state_dict"] = optimizer.state_dict()
    ckpt_path = job_dir / "leaf_model.pt"
    tmp_ckpt = job_dir / "leaf_model.pt.tmp"
    torch.save(ckpt_payload, tmp_ckpt)
    tmp_ckpt.replace(ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    param_count = int(sum(p.numel() for p in model.parameters()))
    elapsed = time.perf_counter() - t0

    receipt = sanitize_for_json(
        {
            "job_id": job.job_id,
            "status": "COMPLETED",
            "source_commit": source_commit,
            "spec_sha256": _spec_sha(job, source_commit),
            "gauntlet_decision_sha256": gauntlet_decision_sha256,
            "gauntlet_evidence_schema": EVIDENCE_SCHEMA,
            "spec": job.to_dict(),
            "executed_scale": scale,
            "executed_updates": total_updates,
            "device": str(dev),
            "parameters": param_count,
            "peak_vram_bytes": peak_vram,
            "elapsed_seconds": elapsed,
            "checkpoint_path": str(ckpt_path.name),
            "checkpoint_sha256": ckpt_sha,
            "final_loss_metrics": last_loss_metrics,
            "dev_exact_acc": gauntlet_post["dev"]["exact_acc"],
            "dev_mean_gold_logp": gauntlet_post["dev"]["mean_gold_logp"],
            "transfer_exact_acc": gauntlet_post["transfer_extrapolation"]["exact_acc"],
            "transfer_mean_gold_logp": gauntlet_post["transfer_extrapolation"]["mean_gold_logp"],
            "voi_exact_acc": gauntlet_post["voi_metacognition"]["exact_acc"],
            "prior_retention_acc": gauntlet_post["prior_retention"]["exact_acc"]
            if gauntlet_post.get("prior_retention")
            else None,
            "prior_baseline_acc": baseline_prior_acc,
            "causal_ablations": gauntlet_post["causal_ablations"],
            "dsr_commits": dsr_commits,
            "flags": gauntlet_post["flags"],
        }
    )
    _write_json(job_dir / "receipt.json", receipt)
    return receipt
