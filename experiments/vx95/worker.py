"""VX9.5 worker using Palantiri V9.5 atomic warm parents & exact mid-update recovery.

Supports:
  - Real per-family training streams:
      * R0/R1/R2: variable-length binding episodes (4..12 in full mode)
      * R3: real varied-gap mod-11 non-affine quadratic demos (incl. 12.5% ambiguous abstention)
      * R4/DG: A->B and B->A continual learning with real primitive / whole / mixed replay,
               boundary state saving, and B+{0,2,4,8,16,32} retention probes
      * R5: joint vs staged training (freezes dg+relational in phase 1, unfreezes in phase 2)
      * BYTE: real balanced residue & 6x digit-weight factorial (`byte_plain_low` .. `combo_base`)
      * DONOR: real matched-pool curated vs permuted vs fresh streams
  - Real S9 (9M) / S20 (20M) / S50 (50M) solved widths with CUDA FP16 AMP + GradScaler.
  - Exact checkpoint/resume via `save_exact_training_snapshot` / `restore_exact_training_snapshot`.
  - Native zero-leakage Briareus evaluation suite + Gauntlet V9.5 cold rescore in JOB_RECEIPT.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from contextlib import nullcontext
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
from experiments.vx95.eval_vx95 import eval_r4_retention, evaluate_native_panels
from experiments.vx95.judge import evaluate_briareus_with_gauntlet
from experiments.vx95.world_vx95 import (
    make_r2_binding_episode,
    make_r3_novel_mod11_episode,
    make_r4_continual_batch,
)
from experiments.x9.objectives import build_runtime_optimizer_receipt, build_x9_optimizer


def _make_donor_pool(seed: int, epoch: int, bsz: int) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for k in range(32):
        eps = [
            make_r2_binding_episode(f"donor-{seed}-{epoch}-{k}-{i}", length=4, slots=4, modulus=7, split="train")
            for i in range(bsz)
        ]
        pool.append({
            "initial": [e["initial"] for e in eps],
            "program": [[list(op[:3]) for op in e["program"]] for e in eps],
            "adj": [e["adj"] for e in eps],
            "final": [e["final"] for e in eps],
        })
    return pool


def _make_step_batch(job: Mapping[str, Any], step: int) -> dict[str, Any]:
    seed = int(job["seed"])
    bsz = int(job["batch"])
    family = str(job["family"])
    rid = str(job["recipe_id"])
    tiny = bool(job.get("tiny", False))
    rng = random.Random(f"vx95-batch-{rid}-{seed}-{step}")

    if family in ("R4", "DG"):
        boundary = max(1, int(job["updates"]) // 2)
        order = "ba" if "_ba_" in rid else "ab"
        phase = 1 if step >= boundary else 0
        task = ("A" if phase == 0 else "B") if order == "ab" else ("B" if phase == 0 else "A")
        batch = make_r4_continual_batch(task, seed=seed, step=step, batch_size=bsz)
        # Real replay injection in Phase B for primitive / whole / mixed replay policies
        rep_pol = str(job.get("replay_policy", "none"))
        if phase == 1 and rep_pol != "none":
            old_task = "A" if order == "ab" else "B"
            rep_len = 1 if rep_pol == "primitive" else (4 if rep_pol == "whole" else (1 if step % 2 == 0 else 4))
            rep_b = make_r4_continual_batch(old_task, seed=seed + 77, step=step, batch_size=max(1, bsz // 2), length=rep_len)
            # Pad length-1 replay programs to match primary batch step count cleanly for shared forward
            primary_len = len(batch["program"][0])
            padded_prog = [p + [p[-1]] * (primary_len - len(p)) for p in rep_b["program"]]
            take = max(1, bsz // 2)
            batch["initial"] = batch["initial"][: bsz - take] + rep_b["initial"][:take]
            batch["program"] = batch["program"][: bsz - take] + padded_prog[:take]
            batch["final"] = batch["final"][: bsz - take] + rep_b["final"][:take]
        return batch

    if family == "R3":
        # Real varied-gap non-affine mod-11 episodes (incl. 12.5% ambiguous for abstention)
        amb_flag = (step % 8 == 7)
        eps = [
            make_r3_novel_mod11_episode(f"r3-{seed}-{step}-{i}", ambiguous=amb_flag, split="train")
            for i in range(bsz)
        ]
        max_k = max(len(e["model_demos"]) for e in eps)
        demos_pad = [
            e["model_demos"] + [e["model_demos"][-1]] * (max_k - len(e["model_demos"]))
            for e in eps
        ]
        return {
            "initial": [[e["model_query_x"]] for e in eps],
            "demos": demos_pad,
            "final": [[e["model_query_y"]] for e in eps],
            "abstain_target": [1.0 if e["abstain_expected"] else 0.0 for e in eps],
        }

    if family == "BYTE":
        # Real balanced residue & 6x digit weighting factorial
        length = 3 if tiny else rng.choice((2, 4, 6, 8))
        eps = [
            make_r2_binding_episode(f"byte-{seed}-{step}-{i}", length=length, slots=4, modulus=7, split="train")
            for i in range(bsz)
        ]
        sample_weights = None
        if "digits" in rid or "combo" in rid:
            # 6x weighting on hard high-value target residues (mirrors V9.3/V9.4 digit weighting)
            sample_weights = [
                [6.0 if val >= 4 else 1.0 for val in e["final"]]
                for e in eps
            ]
        batch = {
            "initial": [e["initial"] for e in eps],
            "raw_tokens": [e["raw_tokens"] for e in eps],
            "final": [e["final"] for e in eps],
        }
        max_t = max(len(t) for t in batch["raw_tokens"])
        batch["raw_tokens"] = [t + [0] * (max_t - len(t)) for t in batch["raw_tokens"]]
        if sample_weights is not None:
            batch["sample_weights"] = sample_weights
        return batch

    if family == "DONOR":
        epoch = step // 32
        if "fresh" in rid:
            eps = [
                make_r2_binding_episode(f"donor-fresh-{seed}-{step}-{i}", length=4, slots=4, modulus=7, split="train")
                for i in range(bsz)
            ]
            return {
                "initial": [e["initial"] for e in eps],
                "program": [[list(op[:3]) for op in e["program"]] for e in eps],
                "adj": [e["adj"] for e in eps],
                "final": [e["final"] for e in eps],
            }
        pool = _make_donor_pool(seed, epoch, bsz)
        if "permuted" in rid:
            order_idx = list(range(len(pool)))
            random.Random(f"donor-perm-{seed}-{epoch}").shuffle(order_idx)
            return pool[order_idx[step % len(pool)]]
        return pool[step % len(pool)]

    # R0, R1, R2, R5: real variable-length binding episodes
    length = 3 if tiny else rng.choice((4, 6, 8, 10, 12))
    eps = [
        make_r2_binding_episode(f"{rid}-{seed}-{step}-{i}", length=length, slots=4, modulus=7, split="train")
        for i in range(bsz)
    ]
    batch = {
        "initial": [e["initial"] for e in eps],
        "program": [[list(op[:3]) for op in e["program"]] for e in eps],
        "adj": [e["adj"] for e in eps],
        "final": [e["final"] for e in eps],
    }
    if family == "R5":
        r3_eps = [
            make_r3_novel_mod11_episode(f"r5d-{seed}-{step}-{i}", ambiguous=(step % 8 == 7), split="train")
            for i in range(bsz)
        ]
        max_k = max(len(e["model_demos"]) for e in r3_eps)
        batch["demos"] = [
            [(x % 7, y % 7) for x, y in (e["model_demos"] + [e["model_demos"][-1]] * (max_k - len(e["model_demos"])))]
            for e in r3_eps
        ]
        batch["abstain_target"] = [1.0 if e["abstain_expected"] else 0.0 for e in r3_eps]
    return batch


def _model_param_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _set_staged_requires_grad(model: BriareusModel, phase: int) -> None:
    """For `r5_integrated_staged`, freeze dg+relational in phase 0 and unfreeze in phase 1."""
    train_aux = phase >= 1
    for attr in ("dg", "relational"):
        mod = getattr(model, attr, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad_(train_aux)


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
    parent_id = f"vx95-{rid}-{job['scale']}-{seed}"
    modulus = 11 if family == "R3" else 7

    model: BriareusModel = build_briareus(
        rid,
        scale=str(job["scale"]),
        seed=seed,
        modulus=modulus,
    ).to(dev)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = build_x9_optimizer(
        model,
        optimizer_name=str(job["optimizer"]),
        lr=float(job["lr"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None
    opt_receipt = build_runtime_optimizer_receipt(optimizer)

    start_step = 0
    history: list[dict[str, Any]] = []
    retention_probes: dict[str, Any] = {}
    boundary_state: dict[str, torch.Tensor] | None = None

    if warm_parent_path is not None:
        ident = WarmParentIdentity(
            parent_id=parent_id,
            source_commit=source_commit,
            architecture_id=rid,
            scale=str(job["scale"]),
            seed=seed,
        )
        publish_or_load_warm_parent(
            warm_parent_path,
            identity=ident,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            cursor={"update_index": 0},
            allow_publish=True,
        )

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

    boundary = max(1, total_updates // 2)
    probe_steps = {boundary + off for off in (0, 2, 4, 8, 16, 32) if boundary + off < total_updates}
    interrupted = False
    t0 = time.monotonic()

    print(
        f"[VX95] START {job_id} scale={job['scale']} params={param_count:,} "
        f"device={dev} amp={use_amp} updates={start_step}->{total_updates} batch={eff_batch}",
        flush=True,
    )

    for step in range(start_step, total_updates):
        step_t0 = time.monotonic()
        torch.manual_seed(seed * 1000003 + step)
        if rid == "r5_integrated_staged":
            _set_staged_requires_grad(model, 1 if step >= boundary else 0)

        batch = _make_step_batch(job, step)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
        with amp_ctx:
            loss, metrics = compute_briareus_loss(model, batch, device=dev)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        # Consolidate subspace at A->B / B->A boundary for R4 & DG
        if family in ("R4", "DG") and step == boundary - 1:
            snap_grads = {
                n: p.grad.detach().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
            model.protector.consolidate(model, snap_grads)
            boundary_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif family in ("R4", "DG") and step >= boundary:
            plasticity = float(1.0 - metrics["disagreement_mean"])
            model.protector.project_gradients(model, plasticity=plasticity)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        sec = time.monotonic() - step_t0
        history.append({"update": step + 1, "seconds": round(sec, 5), **metrics})

        if family in ("R4", "DG") and step in probe_steps:
            retention_probes[f"B+{step - boundary}"] = eval_r4_retention(
                model, seed=seed, tiny=bool(job.get("tiny", False)), device=dev
            )

        if (step + 1) == 1 or (step + 1) % 256 == 0 or (step + 1) == total_updates:
            print(
                f"[VX95] {job_id} upd={step + 1}/{total_updates} "
                f"loss={metrics['total']:.4f} {sec:.3f}s/upd",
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
            "checkpoint_path": str(ckpt_path),
            "optimizer_receipt": opt_receipt,
            "elapsed_seconds": elapsed_s,
            "native_eval": None,
            "retention_probes": retention_probes,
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
        scaler=scaler,
        cursor={"update_index": total_updates},
        data_ownership={"job_id": job_id, "seed": seed},
    )
    param_sha = _model_param_sha(model)

    native_eval = evaluate_native_panels(
        model,
        job,
        boundary_state=boundary_state,
        device=dev,
    )

    gauntlet_out = None
    if run_gauntlet_eval:
        gauntlet_out = evaluate_briareus_with_gauntlet(
            model,
            subject_id=job_id,
            seed=seed,
            device=dev,
            out_dir=eval_dir,
            training_metadata={
                "recipe_id": rid,
                "optimizer": job["optimizer"],
                "updates": total_updates,
                "param_count": param_count,
                "param_sha": param_sha,
            },
        )

    cold_ok = bool(gauntlet_out and gauntlet_out["cold_rescore"]["digest_verified"])
    receipt = {
        "job_id": job_id,
        "status": "COMPLETE" if cold_ok else "TRAINING_COMPLETE_EVAL_INCOMPLETE",
        "updates_done": len(history),
        "planned_updates": total_updates,
        "param_count": param_count,
        "final_loss": history[-1]["total"] if history else None,
        "param_sha256": param_sha,
        "checkpoint_path": str(ckpt_path),
        "optimizer_receipt": opt_receipt,
        "elapsed_seconds": elapsed_s,
        "native_eval": native_eval,
        "retention_probes": retention_probes,
        "gauntlet_eval_dir": str(eval_dir) if gauntlet_out is not None else None,
        "cold_rescore_verified": cold_ok,
        "outcome": gauntlet_out["outcome"] if gauntlet_out is not None else None,
    }
    (job_dir / "JOB_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[VX95] DONE {job_id} status={receipt['status']} elapsed={elapsed_s:.2f}s", flush=True)
    return receipt


__all__ = ["run_job"]
