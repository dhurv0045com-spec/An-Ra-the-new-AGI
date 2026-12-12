"""V9 exact two-generation recovery with successful-update validation trajectories."""

import random
import time
from dataclasses import asdict

import torch

from experiments.v9.train import load, resume, save, verified_slot
from experiments.x7.objectives import _encode
from experiments.x9.models import build_x9_model
from experiments.x9.objectives import _masked_ce, build_x9_optimizer
from gauntlet.contracts import canonical_sha256

from .data import training
from .model import Utility, objective
from .plan import CURVE, PROTOCOL

__all__ = ["create", "fit", "identity", "load", "verified_slot"]


def identity(job, source, tiny=False):
    return {
        "job": asdict(job),
        "source": source,
        "protocol": PROTOCOL,
        "updates": 2 if tiny else job.updates,
        "scale": "tiny" if tiny else job.scale,
    }


def create(job, scale, device):
    torch.manual_seed(job.seed)
    random.seed(job.seed)
    base = build_x9_model("X9-Metacog", scale=scale, seed=job.seed)
    model = Utility(base, job.mode)
    torch.manual_seed(job.seed)  # Align any stochastic core operations across head layouts.
    return model.to(device)


def batch_loss(job, model, voi, comp, device):
    action = objective(model, voi)
    ids, eligible, pos, attn, _ = _encode(comp, max_length=model.max_ctx, device=device)
    logp = model.core(ids, pos, attn).float().log_softmax(-1)
    language = _masked_ce(logp, ids, eligible)
    return (action + language) / 2, (float(action.detach()), float(language.detach()))


def step(job, model, optimizer, scaler, device, index):
    started = time.perf_counter()
    batches = [training(job, index * 2 + i) for i in range(2)]
    stream = canonical_sha256(
        [[c["prompt"], c["target"]] for batch in batches for group in batch for c in group]
    )
    retries = 0
    buffers = [
        (b, b.detach().clone()) for b in model.buffers() if b.is_floating_point() and b.numel() <= 16
    ]
    while True:
        optimizer.zero_grad(set_to_none=True)
        losses, components = [], []
        for voi, comp in batches:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss, metrics = batch_loss(job, model, voi, comp, device)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite objective")
            components.append(metrics)
            losses.append(float(loss.detach()))
            scaler.scale(loss / 2).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            break
        for b, initial in buffers:
            b.copy_(initial)
        retries += 1
        if retries >= 12:
            raise ArithmeticError("Persistent AMP overflow")
    if not torch.isfinite(norm) or float(norm) == 0:
        raise ArithmeticError("Invalid gradient")
    branch = model.actions
    path_norm = (
        sum(float(p.grad.float().square().sum()) for p in branch.parameters() if p.grad is not None)
        ** 0.5
    )
    return {
        "update": index + 1,
        "loss": sum(losses) / 2,
        "stream": stream,
        "decision": sum(a for a, b in components) / 2,
        "language": sum(b for a, b in components) / 2,
        "grad_norm": float(norm),
        "head_grad_after_clip": path_norm,
        "overflows": retries,
        "seconds": time.perf_counter() - started,
    }


def fit(
    job, folder, source, device, *, tiny=False, stop_after=None, deadline=float("inf"), profile=False
):
    spec = identity(job, source, tiny)
    if profile:
        spec.update(updates=8, canary=True)
    model = create(job, spec["scale"], device)
    optimizer = build_x9_optimizer(model, optimizer_name="adamw", lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    slot, history, skips = resume(folder, spec, model, optimizer, scaler, device)
    model.train()
    total = 8 if profile else spec["updates"]
    for index in range(len(history), total):
        before = model.core.embedding.weight.detach().clone() if not index else None
        record = step(job, model, optimizer, scaler, device, index)
        if before is not None and torch.equal(before, model.core.embedding.weight):
            raise ArithmeticError("First update failed to change the shared core")
        history.append(record)
        skips += record["overflows"]
        pause = len(history) == stop_after or time.time() >= deadline
        if not profile and len(history) in ((1, 2) if tiny else CURVE):
            from .evaluation import trajectory

            record["validation"] = trajectory(model.eval(), tiny)
            model.train()
        if pause or len(history) % 128 == 0 or len(history) == total:
            slot = save(folder, slot, spec, model, optimizer, scaler, device, history, skips)
        if pause:
            return None
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("Invalid final weights")
    return model.eval(), history
