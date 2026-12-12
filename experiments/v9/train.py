"""Matched updates and crash-consistent, typed two-generation checkpoints."""
from dataclasses import asdict
import json
import random
import time

import torch
from experiments.x9.donors import _class_ce

from anra_v5.planthir.archives import (
    assert_exact_resume_capable, write_typed_checkpoint_manifest, _stream_file_sha256,
)
from experiments.x7.objectives import _encode
from experiments.x9.models import build_x9_model
from experiments.x9.objectives import build_x9_optimizer, compute_x9_loss, _masked_ce
from experiments.x9.worker import _atomic_save_torch, _capture_rng_state, _restore_rng_state
from gauntlet.contracts import canonical_sha256
from v5_training.optimizer import validate_parameter_ownership

from .data import training
from .plan import LEGACY, PROTOCOL, UPDATES
from .readout import ACTIONS, PriceReadout, paired_loss


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def identity(job, source, tiny=False):
    return dict(job=asdict(job), source=source, protocol=PROTOCOL,
                updates=2 if tiny else UPDATES, scale="tiny" if tiny else job.scale)


def create(job, scale, device):
    torch.manual_seed(job.seed)
    random.seed(job.seed)
    base = build_x9_model("X9-Metacog", scale=scale, seed=job.seed)
    model = base if job.mode in LEGACY else PriceReadout.from_x9(base, job.mode)
    return model.to(device)


def batch_loss(job, model, voi, comp, device):
    if job.mode in LEGACY:
        batch = [row for pair in zip(voi, comp, strict=True) for row in pair]
        objective = "n07v5-residual-ce" if job.mode == "remove" else "metacog-executed-rl-ce"
        return compute_x9_loss(model, batch, objective=objective, stop_gradient=job.mode == "detach")
    scores = model([c["prompt"] for c in voi])
    targets = torch.tensor([ACTIONS.index(c["target"]) for c in voi], device=device)
    ce = _class_ce(scores, targets)
    action = ce
    if job.paired:
        crossing = targets[::2] != targets[1::2]
        mask = crossing.repeat_interleave(2)
        if mask.any():
            rank = paired_loss(scores[mask], targets[mask]) - _class_ce(scores[mask], targets[mask])
            action = ce + mask.float().mean()*rank
    ids, eligible, pos, attn, _ = _encode(comp, max_length=model.max_ctx, device=device)
    logp = model.core(ids, pos, attn).float().log_softmax(-1)
    language = _masked_ce(logp, ids, eligible)
    return (action + language)/2, dict(ce=float(ce.detach()), composition=float(language.detach()))


def verified_slot(folder, spec):
    candidates = []
    for name in ("slot0", "slot1"):
        slot = folder/name
        marker = slot/"CHECKPOINT_TYPE_MANIFEST.json"
        if not marker.exists():
            continue
        try:
            doc = load(marker)
            if doc["metadata"]["spec"] != spec:
                raise RuntimeError("Checkpoint source, job or scale changed")
            assert_exact_resume_capable(slot)
            if _stream_file_sha256(slot/"state.pt") == doc["model_sha256"]:
                candidates.append((doc["global_update"], slot))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not candidates and any(folder.glob("slot*/CHECKPOINT_TYPE_MANIFEST.json")):
        raise ValueError("No valid exact checkpoint generation")
    return max(candidates, default=(0, None))[1]


def resume(folder, spec, model, optimizer, scaler, device):
    slot = verified_slot(folder, spec)
    if slot is None:
        return None, [], 0
    state = torch.load(slot/"state.pt", map_location="cpu", weights_only=True)
    history = state["history"]
    if (state["spec"] != spec or state["cursor"] != 2*len(history)
            or len(history) != load(slot/"CHECKPOINT_TYPE_MANIFEST.json")["global_update"]
            or state["runtime"] != runtime(device)):
        raise ValueError("Incompatible training lineage, runtime or cursor")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    validate_parameter_ownership(model, optimizer, allow_frozen=True)
    scaler.load_state_dict(state["scaler"])
    _restore_rng_state(state["rng"], device)
    random.setstate(state["python_rng"])
    return slot, history, state["overflows"]


def runtime(device):
    return [str(torch.__version__), torch.version.cuda, device.type,
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"]


def save(folder, previous, spec, model, optimizer, scaler, device, history, overflows):
    slot = folder/("slot1" if previous == folder/"slot0" else "slot0")
    payload = dict(spec=spec, model=model.state_dict(), optimizer=optimizer.state_dict(),
                   scaler=scaler.state_dict(), rng=_capture_rng_state(device), python_rng=random.getstate(),
                   cursor=2*len(history), history=history, overflows=overflows, runtime=runtime(device))
    digest = _atomic_save_torch(slot/"state.pt", payload)
    write_typed_checkpoint_manifest(slot, checkpoint_type="exact_resume", model_sha256=digest,
                                    global_update=len(history), optimizer_included=True,
                                    scaler_included=True, rng_included=True, cursor_included=True,
                                    metadata={"spec": spec})
    return slot


def step(job, model, optimizer, scaler, device, index):
    started = time.perf_counter()
    batches = [training(job.seed, index*2+i, job.schedule) for i in range(2)]
    stream = canonical_sha256([[c["prompt"], c["target"]] for batch in batches for group in batch for c in group])
    retries = 0
    buffers = [(b, b.detach().clone()) for b in model.buffers() if b.is_floating_point() and b.numel() <= 16]
    while True:
        optimizer.zero_grad(set_to_none=True)
        losses, halt = [], 0
        for voi, comp in batches:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss, metrics = batch_loss(job, model, voi, comp, device)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite objective")
            halt += metrics.get("halt_targets", 0)
            losses.append(float(loss.detach()))
            scaler.scale(loss/2).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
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
    branch = model.metacog if job.mode in LEGACY else model.actions
    path_norm = sum(float(p.grad.float().square().sum()) for p in branch.parameters() if p.grad is not None)**.5
    return dict(update=index+1, loss=sum(losses)/2, stream=stream, halt_targets=halt,
                grad_norm=float(norm), head_grad_after_clip=path_norm, overflows=retries,
                seconds=time.perf_counter()-started)


def fit(job, folder, source, device, *, tiny=False, stop_after=None, deadline=float("inf"), profile=False):
    spec = identity(job, source, tiny)
    model = create(job, spec["scale"], device)
    optimizer = build_x9_optimizer(model, optimizer_name="adamw", lr=1e-4, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    slot, history, skips = resume(folder, spec, model, optimizer, scaler, device)
    model.train()
    total = 4 if profile else spec["updates"]
    for index in range(len(history), total):
        before = model.core.embedding.weight.detach().clone() if not index else None
        record = step(job, model, optimizer, scaler, device, index)
        if before is not None and torch.equal(before, model.core.embedding.weight):
            raise ArithmeticError("First update failed to change the shared core")
        history.append(record)
        skips += record["overflows"]
        pause = len(history) == stop_after or time.time() >= deadline
        if pause or len(history) % 32 == 0 or len(history) == total:
            slot = save(folder, slot, spec, model, optimizer, scaler, device, history, skips)
        if pause:
            return None
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("Invalid final weights")
    return model.eval(), history
