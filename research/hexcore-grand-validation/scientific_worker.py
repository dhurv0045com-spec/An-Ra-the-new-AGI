"""Registered single-job scientific worker.

The acquisition pilot in :mod:`campaign` is deliberately not a scientific job.
This worker records a registered trajectory and a complete development panel;
confirmation/transfer scoring is exposed separately for the scheduler.
"""
from __future__ import annotations

import json
import copy
import math
import time
from pathlib import Path

import torch

from learner import (atomic_json, digest, evaluate, family_list, initialize, lr_at,
                     restore, save_checkpoint, training_rows, train_step)


def _load_acquired_parent(job, folder, device, identity):
    """Prefer a resumable local checkpoint, then import a compatible pilot."""
    if (folder / "latest.json").exists():
        return restore(folder, "latest", device)[0], None
    pilot = folder / "pilot.pt"
    pointer = folder / "pilot.json"
    if not pilot.is_file() or not pointer.is_file():
        return None, None
    meta = json.loads(pointer.read_text(encoding="utf-8"))
    expected = (job["group"] == "G" and job["scale"] == "S3" and
                job["initialization_seed"] == 7 and job["arm"] in ("rope", "qios"))
    if not expected or meta.get("job") not in (job["id"], f"G-{job['arm']}-S3-7-1007"):
        return None, None
    source_sha = digest(pilot)
    if meta.get("sha256") != source_sha:
        raise ValueError("acquired pilot digest mismatch")
    if meta.get("identity") not in (None, identity):
        raise ValueError("acquired pilot identity mismatch")
    ck = torch.load(pilot, map_location=device, weights_only=True)
    if (int(ck.get("step", -1)) != int(job["updates"]) or
            not all(k in ck for k in ("model", "optimizer", "scaler", "torch_rng"))):
        return None, None
    return ck, source_sha


def _configure_arm(model, job):
    if job["group"] == "F":
        from factor_init import initialize_from_observations
        return initialize_from_observations(model, job)
    return None


def _endpoint_complete(job, metrics):
    """Return false unless every promised group endpoint has machine evidence."""
    endpoints = metrics.get("endpoints", {}) if metrics else {}
    if not endpoints:
        return False
    required_families = family_list(job)
    if job["group"] in {"G", "S", "F", "O"}:
        required_tasks = (("composition", "retrieval", "new_a", "new_b")
                          if job["group"] == "G" else ("composition", "retrieval"))
        required_depths = (2, 16, 32)
        full_panel = all(f"{f}/{t}/{d}" in endpoints
                         for f in required_families for t in required_tasks for d in required_depths)
        if job["group"] == "G":
            retention = metrics.get("retention", {})
            required_retention = {"old_before", "old_after", "norm_matched_sham", "noise_norm"}
            if job.get("arm") == "full":
                required_retention |= {"dsr_mode", "dsr_rank", "retained_bytes"}
            return (full_panel and metrics.get("adaptation_protocol") ==
                    {"sigma": 0.05, "decay": 0.05, "replay": False} and
                    required_retention.issubset(retention))
        return full_panel
    if job["group"] == "R":
        required = {"old_before", "old_after", "new_a", "new_b", "rank", "retained_bytes"}
        return (all(f"{f}/{t}/{d}" in endpoints
                    for f in required_families
                    for t in ("composition", "retrieval", "new_a", "new_b")
                    for d in (2, 16, 32)) and
                required.issubset(metrics.get("retention", {})))
    return False


def _parent_checkpoint(job, folder, device):
    parent_id = job.get("parent")
    if not parent_id:
        raise ValueError("retention job has no registered parent")
    parent_folder = Path(folder).parent / parent_id
    if not (parent_folder / "acquired.json").is_file():
        raise FileNotFoundError(f"registered acquired parent checkpoint unavailable: {parent_id}")
    ck, ptr = restore(parent_folder, "acquired", device)
    return ck, ptr["sha256"]


def _feature_batch(model, rows, device):
    tokens = torch.zeros((len(rows), max(len(r["input_ids"]) for r in rows)),
                         dtype=torch.long, device=device)
    for i, row in enumerate(rows):
        seq = row["input_ids"]
        tokens[i, :len(seq)] = torch.tensor(seq, device=device)
    return model.token_embed(tokens).mean(1).detach()


def _retention_setup(model, optimizer, arm, anchor_rows, device):
    layer = getattr(model, "retention", None)
    if layer is None:
        raise ValueError("registered retention model has no DSR readout")
    feats = _feature_batch(model, anchor_rows, device)
    if arm in {"fixed-null", "fixed-null-zero-wd", "dsr", "dsr-gated", "expand"} and not layer.q1.numel():
        layer.consolidate_subspace(feats)
    handles = []
    if arm in {"fixed-null", "fixed-null-zero-wd", "dsr", "dsr-gated", "expand"}:
        for p, basis_name in ((layer.w1, "q1"), (layer.w2, "q2")):
            basis = getattr(layer, basis_name).detach()
            if basis.numel():
                def project(g, q=basis):
                    q = q.to(g)
                    return g - (g @ q.T) @ q
                handles.append(p.register_hook(project))
    replay = None
    if arm == "replay":
        from mechanisms import ReplayBuffer
        replay = ReplayBuffer(256)
        for row in anchor_rows:
            replay.add(row)
    if arm == "fixed-null-zero-wd":
        for group in optimizer.param_groups:
            group["weight_decay"] = 0.0
    if arm == "dsr-gated":
        protected = {id(layer.w1), id(layer.w2)}
        for group in list(optimizer.param_groups):
            selected = [p for p in group["params"] if id(p) in protected]
            if selected and float(group.get("weight_decay", 0.0)) != 0.0:
                group["params"] = [p for p in group["params"] if id(p) not in protected]
                new_group = dict(group)
                new_group["params"] = selected
                new_group["weight_decay"] = 0.0
                optimizer.add_param_group(new_group)
    return layer, handles, replay, feats


def _empirical_ewc(model, rows, device):
    """Diagonal empirical Fisher from public old-task examples."""
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    for row in rows[:16]:
        model.zero_grad(set_to_none=True)
        x = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
        y = torch.tensor([row["target"]], dtype=torch.long, device=device)
        lm, answer = model(x)
        loss = torch.nn.functional.cross_entropy(answer.float(), y)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                fisher[name].add_(p.grad.detach().square() / 16)
    model.zero_grad(set_to_none=True)
    from mechanisms import EWC
    return EWC(model, fisher, strength=1.0)


def _old_score(metrics):
    if not metrics:
        return None
    vals = [entry["accuracy"] for key, entry in metrics.get("endpoints", {}).items()
            if any(f"/{task}/{depth}" in key for task in ("composition", "retrieval")
                   for depth in (16, 32))]
    return sum(vals) / len(vals) if vals else None


def _add_embedding_noise(model, seed, sigma=0.05):
    generator = torch.Generator(device=model.token_embed.weight.device)
    generator.manual_seed(int(seed))
    def noise(_module, args, output):
        token_ids = args[0]
        eps = torch.randn(output.shape, dtype=output.dtype, device=output.device,
                          generator=generator) * sigma
        return output + eps * token_ids.ne(0).unsqueeze(-1)
    return model.token_embed.register_forward_hook(noise)


def _norm_matched_sham(model, acquired_state, delta_norm, seed):
    sham = copy.deepcopy(model)
    filtered = {k: v for k, v in acquired_state.items()
                if k not in {"retention.q1", "retention.q2"}}
    sham.load_state_dict(filtered, strict=False)
    gen = torch.Generator(device=next(sham.parameters()).device)
    gen.manual_seed(int(seed))
    params = list(sham.parameters())
    noise = [torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=gen) for p in params]
    norm = torch.sqrt(sum(x.float().square().sum() for x in noise)).clamp_min(1e-12)
    scale = float(delta_norm) / float(norm)
    with torch.no_grad():
        for p, eps in zip(params, noise):
            p.add_(eps, alpha=scale)
    return sham


def _run(job, lane, folder, cutoff, identity, split="dev"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{lane}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    probe_evidence = None
    peak_lr = 3e-4
    if job["group"] == "O":
        probe_path = folder / "optimizer_probe.json"
        if probe_path.is_file():
            cached = json.loads(probe_path.read_text(encoding="utf-8"))
            if cached.get("job") != job["id"] or cached.get("identity") != identity:
                raise ValueError("optimizer probe cache identity mismatch")
            peak_lr, probe_evidence = float(cached["selected_lr"]), cached["evidence"]
        else:
            from optimizer_probe import choose_lr
            peak_lr, probe_evidence = choose_lr(job, device, float(cutoff))
            peak_lr = float(peak_lr)
            atomic_json(probe_path, {"job": job["id"], "identity": identity,
                                     "selected_lr": peak_lr, "evidence": probe_evidence})
    model, optimizer, scaler = initialize(job, device)
    step, journal, imported_sha = 0, [], None
    ck = None
    if (folder / "latest.json").exists():
        ck, _ = restore(folder, "latest", device)
        if ck.get("identity") != identity:
            raise ValueError("resume identity mismatch")
    elif job["group"] == "R":
        ck, imported_sha = _parent_checkpoint(job, folder, device)
    elif job["group"] in ("G", "S", "F", "O"):
        ck, imported_sha = _load_acquired_parent(job, folder, device, identity)
    if ck is not None:
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
            scaler.load_state_dict(ck.get("scaler", {}))
        step, journal = int(ck.get("step", 0)), list(ck.get("journal", []))
        imported_sha = imported_sha or (ck.get("extra") or {}).get("parent_checkpoint_sha256")
        if ck.get("torch_rng") is not None:
            torch.set_rng_state(ck["torch_rng"].cpu())
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
    init_evidence = None
    if ck is None and job["group"] == "F":
        init_evidence = _configure_arm(model, job)
    is_retention = job["group"] == "R"
    old_rows, layer, handles, replay = [], None, [], None
    g_full_layer, g_full_handles = None, []
    ewc = None
    pre_metrics = None
    if is_retention:
        if step == 0:
            step = 1024  # parent checkpoint represents the registered acquisition phase
        old_rows = training_rows(job, 0, adapt=False, count=128)
        pre_metrics = evaluate(model, job, device, "dev",
                               folder / "old_before_predictions.jsonl",
                               tasks=("composition", "retrieval"))
        save_checkpoint(folder, model, optimizer, scaler, 1024, identity,
                        device, "acquired", [], prefix="acquired",
                        extra={"parent_checkpoint_sha256": imported_sha})
        if (_old_score(pre_metrics) or 0.0) < 0.85:
            atomic_json(folder / "acquired_metrics.json", {"status": "GATED_PARENT_COMPETENCE",
                        "parent_checkpoint_sha256": imported_sha,
                        "old_competence": _old_score(pre_metrics)})
            receipt = {"job": job["id"], "step": 1024,
                       "status": "GATED_PARENT_COMPETENCE",
                       "stage": "GATED_PARENT_COMPETENCE",
                       "complete_registered_job": False,
                       "missing_endpoints": ["adaptation", "old-after", "new_a", "new_b"],
                       "parent_checkpoint_sha256": imported_sha}
            atomic_json(folder / "receipt.json", receipt)
            return receipt
        layer, handles, replay, feats = _retention_setup(
            model, optimizer, job["arm"], old_rows, device)
        if job["arm"] == "ewc":
            ewc = _empirical_ewc(model, old_rows, device)
        if job["arm"] == "expand":
            from retention import expand
            expand(layer, optimizer, extra_units=4, min_nullity=2)
    target_steps = int(job["updates"] + job.get("adaptation_updates", 0))
    if is_retention:
        target_steps = 1024 + int(job["updates"])
    gated_parent = False
    try:
        while step < target_steps:
            if job["group"] == "G" and step >= int(job["updates"]):
                acquired_path = folder / "acquired.json"
                if not acquired_path.is_file():
                    if time.time() >= cutoff:
                        break
                    acquired_metrics = evaluate(
                        model, job, device, "dev", folder / "acquired_predictions.jsonl",
                        tasks=("composition", "retrieval"))
                    acquired_sha = save_checkpoint(
                        folder, model, optimizer, scaler, step, identity, device,
                        "acquired", journal, prefix="acquired")
                    acquired_score = _old_score(acquired_metrics)
                    atomic_json(folder / "acquired_metrics.json", {"status": "ACQUIRED",
                                "checkpoint_sha256": acquired_sha,
                                "old_competence": acquired_score,
                                "metrics": acquired_metrics})
                if job["arm"] == "full" and g_full_layer is None:
                    g_full_layer, g_full_handles, _, _ = _retention_setup(
                        model, optimizer, "dsr-gated",
                        training_rows(job, 0, adapt=False, count=128), device)
                    save_checkpoint(folder, model, optimizer, scaler, step, identity,
                                    device, "registered", journal,
                                    extra={"parent_checkpoint_sha256": imported_sha})
            if time.time() >= cutoff:
                break
            base_updates = 1024 if is_retention else int(job["updates"])
            adapting = step >= base_updates
            phase_step = step - base_updates if adapting else step
            horizon = int(job["updates"]) if is_retention else (
                int(job.get("adaptation_updates", 0)) if adapting else int(job["updates"]))
            for group in optimizer.param_groups:
                group["lr"] = lr_at(phase_step, horizon, peak_lr)
                if job["group"] == "G" and adapting:
                    group["weight_decay"] = 0.05
            start = time.monotonic()
            rows = training_rows(job, phase_step, adapt=adapting)
            if is_retention and replay is not None and adapting:
                rows[:4] = replay.sample(4)
            noise_hook = (_add_embedding_noise(
                model, (int(job["order_seed"]) << 32) + phase_step)
                if job["group"] == "G" and adapting else None)
            try:
                loss, success, norm = train_step(model, optimizer, scaler,
                                                  rows, device, 4, state=ewc)
            finally:
                if noise_hook is not None:
                    noise_hook.remove()
            if is_retention and success:
                layer.project_gradients_()
                if job["arm"] == "dsr-gated":
                    layer.apply_activity_gated_wd_(group["lr"], 0.01)
                if replay is not None and adapting:
                    for row in rows[4:]:
                        replay.add(row)
            if job["group"] == "G" and job["arm"] == "full" and adapting and success:
                g_full_layer.project_gradients_()
                g_full_layer.apply_activity_gated_wd_(group["lr"], 0.05)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            journal.append({"step": step, "loss": loss, "applied": success,
                            "norm": norm, "seconds": time.monotonic() - start})
            step += int(success)
            if job.get("followup_curve") and success and step % 128 == 0:
                from promotion_followup import _composition_renderer_l32
                curve_metrics = evaluate(model, job, device, "dev", folder / "curve_predictions.jsonl",
                                         tasks=("composition",), depths=(32,))
                curve_file = folder / "curve.json"
                curve = json.loads(curve_file.read_text()) if curve_file.exists() else []
                curve = [point for point in curve if point["examples_seen"] < step * 16]
                curve.append({"examples_seen": step * 16,
                              "composition_l32_both": _composition_renderer_l32(curve_metrics)})
                atomic_json(curve_file, curve)
            if step and step % 128 == 0 and success:
                save_checkpoint(folder, model, optimizer, scaler, step, identity,
                                device, "registered", journal,
                                extra={"parent_checkpoint_sha256": imported_sha})
    finally:
        save_checkpoint(folder, model, optimizer, scaler, step, identity,
                        device, "registered", journal,
                        extra={"parent_checkpoint_sha256": imported_sha})
        atomic_json(folder / "trajectory.json", journal)
    metrics = None
    if is_retention:
        for handle in handles:
            handle.remove()
    for handle in g_full_handles:
        handle.remove()
    if step == target_steps and time.time() < cutoff:
        eval_tasks = ("composition", "retrieval", "new_a", "new_b") if job["group"] in ("G", "R") else None
        prediction_name = "public_predictions.jsonl" if split == "dev" else f"{split}_predictions.jsonl"
        metrics = evaluate(model, job, device, split,
                           folder / prediction_name, tasks=eval_tasks)
        if job.get("followup_curve"):
            metrics["learning_curve"] = json.loads((folder / "curve.json").read_text())
        atomic_json(folder / f"{split}_metrics.json", metrics)
        if is_retention:
            metrics["retention"] = {
                "old_before": _old_score(pre_metrics),
                "old_after": _old_score(metrics),
                "new_a": _mean_endpoint(metrics, "new_a"),
                "new_b": _mean_endpoint(metrics, "new_b"),
                "rank": {"q1": int(layer.q1.size(0)), "q2": int(layer.q2.size(0))},
                "retained_bytes": int(layer.q1.numel() * layer.q1.element_size() +
                                      layer.q2.numel() * layer.q2.element_size()),
            }
            atomic_json(folder / f"{split}_metrics.json", metrics)
        if job["group"] == "G":
            acquired_meta = json.loads((folder / "acquired_metrics.json").read_text(encoding="utf-8"))
            acquired_ck, _ = restore(folder, "acquired", device)
            acquired_state = acquired_ck["model"]
            current_params = dict(model.named_parameters())
            acquired_params = {k: v for k, v in acquired_state.items()
                               if k in current_params}
            delta_sq = sum(float((current_params[k].float() - acquired_params[k].to(device).float())
                                 .detach().square().sum()) for k in current_params)
            delta = math.sqrt(delta_sq)
            sham = _norm_matched_sham(model, acquired_state, delta,
                                      int(job["order_seed"]) + 9187)
            sham_metrics = evaluate(sham, job, device, split,
                                    folder / "norm_matched_sham_predictions.jsonl",
                                    worlds=5, cases=2,
                                    tasks=("composition", "retrieval"))
            metrics["retention"] = {
                "old_before": acquired_meta.get("old_competence"),
                "old_after": _old_score(metrics),
                "norm_matched_sham": _old_score(sham_metrics),
                "noise_norm": delta,
            }
            if job["arm"] == "full":
                metrics["retention"].update({
                    "dsr_mode": "activity_gated_nullspace",
                    "dsr_rank": {"q1": int(model.retention.q1.size(0)),
                                 "q2": int(model.retention.q2.size(0))},
                    "retained_bytes": int(model.retention.q1.numel() * model.retention.q1.element_size() +
                                          model.retention.q2.numel() * model.retention.q2.element_size()),
                })
            metrics["adaptation_protocol"] = {"sigma": 0.05, "decay": 0.05,
                                              "replay": False}
            atomic_json(folder / f"{split}_metrics.json", metrics)
    complete = step == target_steps and _endpoint_complete(job, metrics)
    receipt = {"job": job["id"], "step": step,
               "status": "GATED_PARENT_COMPETENCE" if gated_parent else ("COMPLETE" if complete else "BUDGET_DEFERRED"),
               "stage": "GATED_PARENT_COMPETENCE" if gated_parent else ("COMPLETE" if complete else "BUDGET_DEFERRED"),
               "complete_registered_job": complete,
               "development_metrics": metrics,
               "primary_score": _primary_score(job, metrics),
               "retrieval_score": _mean_endpoint(metrics, "retrieval"),
               "perplexity": metrics.get("perplexity") if metrics else None,
               "optimizer_probe": probe_evidence,
               "sample_accounting": {"successful_updates": step,
                                     "registered_batch_size": 16,
                                     "examples_seen": step * 16},
               "gradient_health": {"attempted_updates": len(journal),
                                    "successful_updates": sum(bool(j["applied"]) for j in journal),
                                    "skipped_updates": sum(not bool(j["applied"]) for j in journal),
                                    "preclip_norms": [j["norm"] for j in journal]},
               "initialization": init_evidence,
               "imported_pilot_sha256": imported_sha,
               "parent_checkpoint_sha256": imported_sha if is_retention else None,
               "acquisition_custody": {"source": "pilot.pt" if imported_sha else "local training",
                                       "sha256": imported_sha},
               "cutoff": cutoff}
    atomic_json(folder / "receipt.json", receipt)
    return receipt


def _mean_endpoint(metrics, task):
    if not metrics:
        return None
    values = [v["accuracy"] for k, v in metrics["endpoints"].items()
              if f"/{task}/" in k]
    return sum(values) / len(values) if values else None


def _primary_score(job, metrics):
    if not metrics:
        return None
    task = "composition" if job["group"] in ("G", "F") else "retrieval"
    vals = [v["both"] if job["group"] in ("G", "F") and "/32" in k else v["accuracy"]
            for k, v in metrics["endpoints"].items() if f"/{task}/" in k and "/32" in k]
    return sum(vals) / len(vals) if vals else None


def run(job, lane, folder, cutoff, identity):
    """Train/resume a registered job, saving a cutoff checkpoint and receipt."""
    return _run(job, lane, Path(folder), float(cutoff), identity)


def evaluate_locked(job, lane, folder, cutoff, identity, split):
    """Evaluate a frozen checkpoint on a scheduler-locked confirm/transfer split."""
    if split not in {"confirm", "transfer"}:
        raise ValueError("locked evaluation split must be confirm or transfer")
    if time.time() >= float(cutoff):
        raise TimeoutError("locked evaluation cutoff has expired")
    folder = Path(folder)
    device = torch.device(f"cuda:{lane}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model, _, _ = initialize(job, device)
    ck, _ = restore(folder, "latest", device)
    if ck.get("identity") != identity:
        raise ValueError("evaluation identity mismatch")
    model.load_state_dict(ck["model"])
    eval_tasks = (("composition", "retrieval", "new_a", "new_b")
                  if job["group"] in ("G", "R") else None)
    metrics = evaluate(model, job, device, split,
                       folder / f"{split}_predictions.jsonl", tasks=eval_tasks)
    atomic_json(folder / f"{split}_metrics.json", metrics)
    return metrics
