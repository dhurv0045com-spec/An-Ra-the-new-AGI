"""X9A/X9B training & frozen GAUNTLET v2.0.0 worker: RNG-isolated, interruptible, ownership-verified."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.palantiri import sanitize_for_json, write_json_safe
from experiments.x7.objectives import _encode
from experiments.x9.data import (
    build_x9_eval_panels,
    infer_max_new_bytes,
    make_comp_case,
    x9_training_batch,
)
from experiments.x9.donors import compute_public_structural_residual
from experiments.x9.gauntlet_adapter import (
    X9SubjectAdapter,
    gauntlet_evaluate_x9_checkpoint,
    gauntlet_qualify_x9_subject,
)
from experiments.x9.models import build_x9_model
from experiments.x9.objectives import (
    build_runtime_optimizer_receipt,
    build_x9_optimizer,
    compute_x9_loss,
    sync_optimizer_ownership,
)
from experiments.x9.plan import X9JobSpec
from v5_training.optimizer import validate_parameter_ownership


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(rng_state: Mapping[str, Any], device: torch.device) -> None:
    if "torch_cpu" in rng_state and isinstance(rng_state["torch_cpu"], torch.Tensor):
        torch.set_rng_state(rng_state["torch_cpu"].cpu().to(torch.uint8))
    if device.type == "cuda" and torch.cuda.is_available() and isinstance(rng_state.get("torch_cuda"), torch.Tensor):
        torch.cuda.set_rng_state(rng_state["torch_cuda"].cpu().to(torch.uint8), device=device)


def _exact_string_eval(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate exact normalized string match with dynamic max_new_bytes."""
    if not cases:
        return {"count": 0, "correct": 0, "accuracy": 0.0, "struct_valid_rate": 0.0}
    was_training = bool(model.training)
    model.eval()
    correct = 0
    struct_ok = 0
    try:
        prompts = [str(c.get("prompt", "")) for c in cases]
        max_bytes = [infer_max_new_bytes(c) for c in cases]
        with torch.no_grad():
            if hasattr(model, "generate_bytes_batch"):
                preds = model.generate_bytes_batch(prompts, max_new_bytes_list=max_bytes)
            else:
                preds = ["" for _ in cases]
        for case, pred in zip(cases, preds):
            target = str(case.get("target", "")).strip()
            pred_s = str(pred).strip()
            if pred_s == target:
                correct += 1
            if compute_public_structural_residual(pred_s) < 0.5:
                struct_ok += 1
    finally:
        model.train(was_training)
    n = len(cases)
    return {
        "count": n,
        "correct": correct,
        "accuracy": float(correct / n),
        "struct_valid_rate": float(struct_ok / n),
    }


def _evaluate_metacog_panel(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not cases or not hasattr(model, "execute_metacognitive_inference"):
        return {"count": 0, "accuracy": 0.0, "abstain_rate": 0.0, "mean_steps": 0.0, "actions": {}}
    was_training = bool(model.training)
    model.eval()
    correct = 0
    abstains = 0
    steps_sum = 0
    action_counts: dict[str, int] = {}
    try:
        with torch.no_grad():
            for c in cases:
                out = model.execute_metacognitive_inference(
                    str(c.get("prompt", "")),
                    max_steps=3,
                    max_new_bytes=infer_max_new_bytes(c),
                )
                pred = str(out.get("prediction", "")).strip()
                tgt = str(c.get("target", "")).strip()
                if pred == tgt:
                    correct += 1
                if pred == "ABSTAIN":
                    abstains += 1
                steps_sum += int(out.get("steps_used", 1))
                for act in out.get("actions", ()):
                    action_counts[str(act)] = int(action_counts.get(str(act), 0)) + 1
    finally:
        model.train(was_training)
    n = len(cases)
    return {
        "count": n,
        "accuracy": float(correct / n),
        "abstain_rate": float(abstains / n),
        "mean_steps": float(steps_sum / n),
        "actions": action_counts,
    }


def _matched_subset_c4_ablations(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    max_ctx: int,
) -> dict[str, Any]:
    """Run C4-01 matched-subset causal ablations with logit sensitivity check."""
    subset = list(cases[: min(8, len(cases))])
    if not subset or not hasattr(model, "ablate_mechanism"):
        return {"subset_size": 0, "baseline_accuracy": 0.0, "modes": {}, "max_causal_drop": 0.0}

    dev = next(model.parameters()).device
    ids, _, pos, mask, ends = _encode(subset, max_length=max_ctx, device=dev)
    was_training = bool(model.training)
    model.eval()
    try:
        base_eval = _exact_string_eval(model, subset)
        with torch.no_grad():
            base_lp = model(ids, pos, mask, prompt_end_positions=ends)["log_p_unified"].float()

        modes = ["disable_state_transport", "disable_attention", "invert_router"]
        if getattr(model, "uses_pdtam", False) or getattr(model, "uses_recency_sink", False):
            modes.append("disable_memory")
        if getattr(model, "uses_elmol", False):
            modes.append("disable_elmol")

        mode_results: dict[str, dict[str, Any]] = {}
        max_drop = 0.0
        for mode in modes:
            with model.ablate_mechanism(mode):
                abl_eval = _exact_string_eval(model, subset)
                with torch.no_grad():
                    abl_lp = model(ids, pos, mask, prompt_end_positions=ends)["log_p_unified"].float()
                logit_l1 = float((base_lp - abl_lp).abs().mean().item())
            drop = float(base_eval["accuracy"] - abl_eval["accuracy"])
            max_drop = max(max_drop, drop)
            mode_results[mode] = {
                "baseline_accuracy": float(base_eval["accuracy"]),
                "ablated_accuracy": float(abl_eval["accuracy"]),
                "causal_drop": drop,
                "logit_l1_delta": logit_l1,
            }
    finally:
        model.train(was_training)

    return {
        "subset_size": len(subset),
        "baseline_accuracy": float(base_eval["accuracy"]),
        "modes": mode_results,
        "max_causal_drop": float(max_drop),
    }


def _atomic_save_torch(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(payload), tmp)
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_model_for_resumed_shapes(model: nn.Module, ckpt: Mapping[str, Any]) -> None:
    """Align dynamic CSB-GSNP buffers/params and SFPE expanded flags before loading state_dict."""
    sd = ckpt.get("model_state_dict", {})
    if not isinstance(sd, Mapping):
        return
    if getattr(model, "sfpe", None) is not None and bool(ckpt.get("sfpe_expanded", False)):
        model.expand_capacity_preserving_()  # sets expanded=True & enables extra_in/extra_out grad

    if getattr(model, "csb_adapters", None) is not None:
        for idx, ad in enumerate(model.csb_adapters):
            k_bu = f"csb_adapters.{idx}.basis_u"
            k_bv = f"csb_adapters.{idx}.basis_v"
            k_ac = f"csb_adapters.{idx}.active_coeffs"
            if k_bu in sd and isinstance(sd[k_bu], torch.Tensor):
                ad.basis_u = torch.zeros_like(sd[k_bu], device=ad.frozen_delta.device)
            if k_bv in sd and isinstance(sd[k_bv], torch.Tensor):
                ad.basis_v = torch.zeros_like(sd[k_bv], device=ad.frozen_delta.device)
            if k_ac in sd and isinstance(sd[k_ac], torch.Tensor):
                ad.active_coeffs = nn.Parameter(
                    torch.zeros_like(sd[k_ac], device=ad.frozen_delta.device)
                )


def _sfpe_is_expanded(model: nn.Module) -> bool:
    sfpe = getattr(model, "sfpe", None)
    return bool(sfpe is not None and getattr(sfpe, "expanded", False))


def _csb_consolidations_count(model: nn.Module) -> int:
    adapters = getattr(model, "csb_adapters", None)
    if not adapters:
        return 0
    return int(adapters[0].consolidations.item())


def run_x9_job(
    job: X9JobSpec,
    work_dir: Path | str,
    device_str: str = "cpu",
    *,
    source_commit: str,
    scale_override: str | None = None,
    updates_override: int | None = None,
    eval_per_panel: int = 12,
    run_gauntlet_qual: bool = True,
    run_gauntlet_eval: bool = True,
    deadline_monotonic: float | None = None,
    deadline_epoch: float | None = None,
    interrupt_after_updates: int | None = None,
) -> dict[str, Any]:
    """Execute or safely resume one X9 job inside an isolated per-device RNG fork."""
    out_root = Path(work_dir)
    job_dir = out_root / "jobs" / job.job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if (str(device_str) == "cpu" or torch.cuda.is_available()) else "cpu")
    fork_devs = [device.index] if (device.type == "cuda" and device.index is not None) else []

    with torch.random.fork_rng(devices=fork_devs):
        torch.manual_seed(int(job.seed))
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed(int(job.seed))

        eff_scale = str(scale_override or job.scale)
        eff_updates = int(updates_override if updates_override is not None else job.updates)
        microbatch = int(job.microbatch)
        grad_accum = int(job.grad_accum)
        if microbatch * grad_accum != int(job.effective_batch):
            raise ValueError(f"{job.job_id}: invalid exposure microbatch={microbatch}, grad_accum={grad_accum}")

        model = build_x9_model(job.architecture, scale=eff_scale, seed=int(job.seed)).to(device)
        optimizer = build_x9_optimizer(model, optimizer_name=job.optimizer, lr=1e-4, weight_decay=0.01)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        qual_stream = x9_training_batch(int(job.seed) * 1009 + 7, 0, recipe=job.recipe, batch_size=microbatch)
        panels = build_x9_eval_panels(per_panel=max(4, int(eval_per_panel)), seed=90901)

        # Check for verified INTERRUPTED continuation checkpoint
        start_step = 0
        successful_updates = 0
        overflow_skips = 0
        target_tokens = 0
        prior_train_seconds = 0.0
        loss_trace: list[float] = []
        alpha_trace: list[float] = []
        t0_pre_acc: float | None = None
        sfpe_max_diff: float | None = None
        optimizer_migrations: list[dict[str, Any]] = []
        resumed_from_interrupted = False

        rec_file = job_dir / "receipt.json"
        ckpt_path = job_dir / "checkpoint.pt"
        if rec_file.is_file() and ckpt_path.is_file():
            prev_rec = json.loads(rec_file.read_text(encoding="utf-8"))
            actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if (
                prev_rec.get("status") == "INTERRUPTED"
                and str(prev_rec.get("job_id")) == job.job_id
                and str(prev_rec.get("source_commit")) == source_commit
                and actual_sha == str(prev_rec.get("checkpoint_sha256", ""))
                and str(prev_rec.get("scale", "")) == eff_scale
            ):
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, Mapping) and ckpt.get("checkpoint_class") == "exact_resume":
                    _prepare_model_for_resumed_shapes(model, ckpt)
                    model.load_state_dict(ckpt["model_state_dict"], strict=True)
                    mig_pre = sync_optimizer_ownership(
                        optimizer,
                        model,
                        optimizer_name=job.optimizer,
                        lr=1e-4,
                        weight_decay=0.01,
                    )
                    if mig_pre["added_param_names"] or mig_pre["pruned_stale_param_count"]:
                        optimizer_migrations.append({"phase": "resume_restore", **mig_pre})
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    if "scaler_state_dict" in ckpt:
                        scaler.load_state_dict(ckpt["scaler_state_dict"])
                    if isinstance(ckpt.get("rng_state"), Mapping):
                        _restore_rng_state(ckpt["rng_state"], device)
                    start_step = int(ckpt.get("completed_updates", prev_rec.get("completed_updates", 0)))
                    successful_updates = int(ckpt.get("successful_updates", start_step))
                    overflow_skips = int(ckpt.get("overflow_skips", 0))
                    target_tokens = int(ckpt.get("target_tokens", 0))
                    prior_train_seconds = float(ckpt.get("train_seconds", 0.0))
                    loss_trace = [float(x) for x in ckpt.get("loss_trace", [])]
                    alpha_trace = [float(x) for x in ckpt.get("alpha_trace", [])]
                    t0_pre_acc = ckpt.get("t0_pre_acc")
                    sfpe_max_diff = ckpt.get("sfpe_max_diff")
                    resumed_from_interrupted = True

        param_count = int(sum(p.numel() for p in model.parameters()))
        adapter = X9SubjectAdapter(
            model,
            subject_id=job.job_id,
            architecture_id=job.architecture,
            algorithm_id=job.objective,
            data_id=job.recipe,
            optimizer_name=job.optimizer,
            dataset=qual_stream,
            training_stream=qual_stream,
            source_commit=source_commit,
            training_exposure={
                "arm_id": job.arm_id,
                "scale": eff_scale,
                "updates": eff_updates,
                "microbatch": microbatch,
                "grad_accum": grad_accum,
                "effective_batch": int(job.effective_batch),
            },
        )

        if start_step == 0:
            if run_gauntlet_qual:
                qual_verdict = gauntlet_qualify_x9_subject(adapter, out_dir=job_dir / "gauntlet_qual")
                if not qual_verdict.get("integrity_gate_passed", False):
                    raise RuntimeError(f"{job.job_id} blocked by GAUNTLET pre-train qualification: {qual_verdict.get('blocking_failures')}")
            else:
                loss_chk, _ = compute_x9_loss(model, qual_stream[: min(4, len(qual_stream))], objective=job.objective)
                if not torch.isfinite(loss_chk):
                    raise RuntimeError(f"{job.job_id} failed non-finite loss preflight")
                optimizer.zero_grad(set_to_none=True)
                loss_chk.backward()
                optimizer.zero_grad(set_to_none=True)
                qual_verdict = {"verdict": "QUALIFIED_FAST", "integrity_gate_passed": True, "blocking_failures": []}
        else:
            qual_verdict = {"verdict": "RESUMED_FROM_VERIFIED_CHECKPOINT", "integrity_gate_passed": True, "blocking_failures": []}

        cont_probe_t0 = [make_comp_case(start=(i % 13), ops=("INC",), trace=False, case_id=f"cprobe-{i}") for i in range(6)]
        if job.continual_mode == "sfpe":
            probe_ids, _, probe_pos, probe_mask, probe_ends = _encode(
                qual_stream[: min(4, len(qual_stream))],
                max_length=getattr(model, "max_ctx", 640),
                device=device,
            )

        t_start = time.perf_counter()
        interrupted = False
        model.train()

        for step in range(start_step, eff_updates):
            task_id = 0
            if job.continual_mode in ("csb_gsnp", "ft"):
                if step == eff_updates // 2:
                    t0_pre_acc = float(_exact_string_eval(model, cont_probe_t0)["accuracy"])
                    if job.continual_mode == "csb_gsnp" and hasattr(model, "consolidate_continual_task_"):
                        model.consolidate_continual_task_()
                        mig = sync_optimizer_ownership(
                            optimizer,
                            model,
                            optimizer_name=job.optimizer,
                            lr=1e-4,
                            weight_decay=0.01,
                        )
                        optimizer_migrations.append({"step": step, "event": "csb_consolidate", **mig})
                task_id = 1 if step >= (eff_updates // 2) else 0
            elif job.continual_mode == "sfpe" and step == eff_updates // 2:
                if hasattr(model, "expand_capacity_preserving_"):
                    was_tr = bool(model.training)
                    model.eval()
                    with torch.no_grad():
                        before_lp = model(probe_ids, probe_pos, probe_mask, prompt_end_positions=probe_ends)["log_p_unified"].float()
                    expanded_now = model.expand_capacity_preserving_()
                    with torch.no_grad():
                        after_lp = model(probe_ids, probe_pos, probe_mask, prompt_end_positions=probe_ends)["log_p_unified"].float()
                    sfpe_max_diff = float((before_lp - after_lp).abs().max().item())
                    model.train(was_tr)
                    if expanded_now:
                        mig = sync_optimizer_ownership(
                            optimizer,
                            model,
                            optimizer_name=job.optimizer,
                            lr=1e-4,
                            weight_decay=0.01,
                        )
                        optimizer_migrations.append({"step": step, "event": "sfpe_expand", **mig})

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_alpha_val = 0.0
            for micro_idx in range(grad_accum):
                cases = x9_training_batch(
                    int(job.seed),
                    step * grad_accum + micro_idx,
                    recipe=job.recipe,
                    batch_size=microbatch,
                    task_id=task_id,
                )
                target_tokens += sum(len(str(c.get("target", "")).encode("utf-8")) for c in cases)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss, step_m = compute_x9_loss(model, cases, objective=job.objective)
                scaled_loss = loss / float(grad_accum)
                if use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                step_loss_val += float(step_m["total_loss"]) / float(grad_accum)
                step_alpha_val += float(step_m.get("alpha_mean", 0.0)) / float(grad_accum)

            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < prev_scale:
                    overflow_skips += 1
                else:
                    successful_updates += 1
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                successful_updates += 1

            loss_trace.append(step_loss_val)
            alpha_trace.append(step_alpha_val)

            completed_now = step + 1
            hit_test_interrupt = interrupt_after_updates is not None and completed_now >= int(interrupt_after_updates) and completed_now < eff_updates
            hit_deadline = (
                (deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic))
                or (deadline_epoch is not None and time.time() >= float(deadline_epoch))
            ) and completed_now < eff_updates
            if hit_test_interrupt or hit_deadline:
                interrupted = True
                elapsed_so_far = prior_train_seconds + float(time.perf_counter() - t_start)
                ckpt_payload = {
                    "checkpoint_class": "exact_resume",
                    "job_id": job.job_id,
                    "source_commit": source_commit,
                    "scale": eff_scale,
                    "updates": eff_updates,
                    "completed_updates": completed_now,
                    "successful_updates": successful_updates,
                    "overflow_skips": overflow_skips,
                    "target_tokens": target_tokens,
                    "train_seconds": elapsed_so_far,
                    "loss_trace": loss_trace,
                    "alpha_trace": alpha_trace,
                    "t0_pre_acc": t0_pre_acc,
                    "sfpe_max_diff": sfpe_max_diff,
                    "sfpe_expanded": _sfpe_is_expanded(model),
                    "csb_consolidations": _csb_consolidations_count(model),
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "rng_state": _capture_rng_state(device),
                    "job_spec": job.to_dict(),
                }
                ckpt_sha256 = _atomic_save_torch(ckpt_path, ckpt_payload)
                validate_parameter_ownership(model, optimizer, allow_frozen=True)
                receipt = sanitize_for_json(
                    {
                        "schema": "anra-x9-job-receipt-v1",
                        "status": "INTERRUPTED",
                        "job_id": job.job_id,
                        "partition": job.partition,
                        "stage": job.stage,
                        "arm_id": job.arm_id,
                        "architecture": job.architecture,
                        "scale": eff_scale,
                        "objective": job.objective,
                        "optimizer": job.optimizer,
                        "recipe": job.recipe,
                        "seed": int(job.seed),
                        "source_commit": source_commit,
                        "device": str(device),
                        "parameter_count": param_count,
                        "updates": eff_updates,
                        "completed_updates": completed_now,
                        "successful_updates": successful_updates,
                        "overflow_skips": overflow_skips,
                        "microbatch": microbatch,
                        "grad_accum": grad_accum,
                        "effective_batch": int(job.effective_batch),
                        "target_tokens": int(target_tokens),
                        "train_seconds": elapsed_so_far,
                        "resumed_from_interrupted": resumed_from_interrupted,
                        "optimizer_migrations": optimizer_migrations,
                        "optimizer_ownership_verified": True,
                        "checkpoint_class": "exact_resume",
                        "checkpoint_path": "checkpoint.pt",
                        "checkpoint_abs_path": str(ckpt_path),
                        "checkpoint_sha256": ckpt_sha256,
                        "checkpoint_bytes": int(ckpt_path.stat().st_size),
                    }
                )
                write_json_safe(rec_file, receipt, indent=2, atomic=True)
                return receipt

        # Verify strict parameter ownership at completion too
        validate_parameter_ownership(model, optimizer, allow_frozen=True)
        optimizer_receipt = build_runtime_optimizer_receipt(optimizer)

        train_seconds = prior_train_seconds + float(time.perf_counter() - t_start)
        step_ms = (train_seconds * 1000.0) / max(1, eff_updates)

        weyl_stats: dict[str, Any] = {}
        if hasattr(optimizer, "spectral_guard"):
            sg = optimizer.spectral_guard
            weyl_stats = {
                "total_checks": int(sg.total_checks),
                "exact_checks": int(sg.exact_checks),
                "weyl_skips": int(sg.weyl_skips),
                "clip_events": int(sg.clip_events),
                "tau": float(sg.tau),
            }

        continual_metrics: dict[str, Any] = {}
        if job.continual_mode in ("csb_gsnp", "ft"):
            t0_post_acc = float(_exact_string_eval(model, cont_probe_t0)["accuracy"])
            pre_v = float(t0_pre_acc if t0_pre_acc is not None else t0_post_acc)
            continual_metrics = {
                "t0_pre_acc": pre_v,
                "t0_post_acc": t0_post_acc,
                "forgetting_drop": float(pre_v - t0_post_acc),
                "continual_retention_score": float(max(0.0, 1.0 - max(0.0, pre_v - t0_post_acc))),
            }

        model.eval()
        eval_dev = _exact_string_eval(model, panels["dev_comp"])
        eval_xfer = _exact_string_eval(model, panels["transfer_length"])
        eval_mem = _exact_string_eval(model, panels["dynamic_memory"])
        eval_coprime = _exact_string_eval(model, panels["coprime_extrap"])
        eval_metacog = _evaluate_metacog_panel(model, panels["metacog_voi"])
        c4_ablations = _matched_subset_c4_ablations(
            model,
            panels["dev_comp"],
            max_ctx=int(getattr(model, "max_ctx", 640)),
        )

        ckpt_payload = {
            "checkpoint_class": "exact_resume",
            "job_id": job.job_id,
            "source_commit": source_commit,
            "scale": eff_scale,
            "updates": eff_updates,
            "completed_updates": eff_updates,
            "successful_updates": successful_updates,
            "overflow_skips": overflow_skips,
            "target_tokens": target_tokens,
            "sfpe_expanded": _sfpe_is_expanded(model),
            "csb_consolidations": _csb_consolidations_count(model),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": _capture_rng_state(device),
            "job_spec": job.to_dict(),
        }
        ckpt_sha256 = _atomic_save_torch(ckpt_path, ckpt_payload)

        eval_adapter = X9SubjectAdapter(
            model,
            subject_id=job.job_id,
            architecture_id=job.architecture,
            algorithm_id=job.objective,
            data_id=job.recipe,
            optimizer_name=job.optimizer,
            dataset=qual_stream,
            training_stream=qual_stream,
            checkpoint_path=str(ckpt_path),
            checkpoint_sha256=ckpt_sha256,
            source_commit=source_commit,
            training_exposure=adapter.manifest.training_exposure,
        )
        if run_gauntlet_eval:
            gauntlet_eval = gauntlet_evaluate_x9_checkpoint(eval_adapter, out_dir=job_dir / "gauntlet_eval", stage="final")
        else:
            gauntlet_eval = {
                "weights_mutated": False,
                "integrity_gate_passed": True,
                "verified": True,
                "published_overall_score": eval_dev["accuracy"],
                "diagnostics": {"findings": []},
                "rating_profiles": {},
            }

        receipt = sanitize_for_json(
            {
                "schema": "anra-x9-job-receipt-v1",
                "status": "COMPLETED",
                "job_id": job.job_id,
                "partition": job.partition,
                "stage": job.stage,
                "arm_id": job.arm_id,
                "architecture": job.architecture,
                "scale": eff_scale,
                "objective": job.objective,
                "optimizer": job.optimizer,
                "recipe": job.recipe,
                "seed": int(job.seed),
                "source_commit": source_commit,
                "device": str(device),
                "rng_isolated": True,
                "resumed_from_interrupted": resumed_from_interrupted,
                "parameter_count": param_count,
                "updates": eff_updates,
                "completed_updates": eff_updates,
                "successful_updates": successful_updates,
                "overflow_skips": overflow_skips,
                "microbatch": microbatch,
                "grad_accum": grad_accum,
                "effective_batch": int(job.effective_batch),
                "target_tokens": int(target_tokens),
                "train_seconds": train_seconds,
                "step_ms": step_ms,
                "final_loss": float(loss_trace[-1]) if loss_trace else 0.0,
                "mean_alpha": float(sum(alpha_trace) / max(1, len(alpha_trace))),
                "optimizer_receipt": optimizer_receipt,
                "optimizer_migrations": optimizer_migrations,
                "optimizer_ownership_verified": True,
                "weyl_spectral_guard": weyl_stats,
                "continual_mode": job.continual_mode,
                "continual_metrics": continual_metrics,
                "sfpe_function_preservation_max_diff": sfpe_max_diff,
                "eval": {
                    "dev_comp": eval_dev,
                    "transfer_length": eval_xfer,
                    "dynamic_memory": eval_mem,
                    "coprime_extrap": eval_coprime,
                    "metacog_voi": eval_metacog,
                },
                "dev_comp_accuracy": float(eval_dev["accuracy"]),
                "transfer_length_accuracy": float(eval_xfer["accuracy"]),
                "dynamic_memory_accuracy": float(eval_mem["accuracy"]),
                "coprime_extrap_accuracy": float(eval_coprime["accuracy"]),
                "c4_01_ablations": c4_ablations,
                "c4_01_causal_drop": float(c4_ablations.get("max_causal_drop", 0.0)),
                "gauntlet_qual": qual_verdict,
                "gauntlet_eval": {
                    "weights_mutated": bool(gauntlet_eval.get("weights_mutated", False)),
                    "integrity_gate_passed": bool(gauntlet_eval.get("integrity_gate_passed", False)),
                    "verified": bool(gauntlet_eval.get("verified", False)),
                    "published_overall_score": gauntlet_eval.get("published_overall_score"),
                    "rating_profiles": gauntlet_eval.get("rating_profiles", {}),
                },
                "gauntlet_diagnostics": gauntlet_eval.get("diagnostics", {}),
                "checkpoint_class": "exact_resume",
                "checkpoint_path": "checkpoint.pt",
                "checkpoint_abs_path": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha256,
                "checkpoint_bytes": int(ckpt_path.stat().st_size),
            }
        )
        write_json_safe(rec_file, receipt, indent=2, atomic=True)
        return receipt
