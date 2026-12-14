"""One GPU per process. Stateless data indexed by successful update and microbatch."""

import os
import random
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

from anra_v5.palantiri import write_json_safe
from experiments.v9.train import resume, save
from experiments.x9.donors import HexCoreMuonV3
from experiments.x9.worker import _atomic_save_torch
from gauntlet.contracts import canonical_sha256

from .plan import BATCH, BY_ID, PROTOCOL, TASKS


def identity(job, source):
    return {"job": asdict(job), "source": source, "protocol": PROTOCOL}


def create(job, device):
    random.seed(job.seed)
    torch.manual_seed(job.seed)
    model = TASKS[job.track].build(job.arm, job.scale, job.seed).to(device)
    torch.manual_seed(job.seed)
    cls = HexCoreMuonV3 if job.optimizer == "muon_v3" else torch.optim.AdamW
    optimizer = cls(model.parameters(), lr=job.lr, weight_decay=0.01)
    return model, optimizer


def advance(job, model, optimizer, index):
    module = TASKS[job.track]
    boundary = job.updates // 2
    if job.arm == "bound_reset" and index == boundary:
        # Same B stream as pre-trained subjects, fresh weights and optimizer.
        fresh, _ = create(job, next(model.parameters()).device)
        model.load_state_dict(fresh.state_dict())
        optimizer.state.clear()
    optimizer.zero_grad(set_to_none=True)
    size = BATCH[job.track]
    value = 0.0
    for micro in (2 * index, 2 * index + 1):
        args = (model, job.arm, job.seed, micro, size)
        loss = (
            module.loss(*args, boundary=2 * boundary)
            if job.track == "operators"
            else module.loss(*args)
        )
        if loss.ndim or not torch.isfinite(loss):
            raise ArithmeticError("Invalid training loss")
        (loss / 2).backward()
        value += float(loss.detach()) / 2
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    if not norm:
        raise ArithmeticError("No gradient")
    if not index:
        probe = max(
            (p for p in model.parameters() if p.grad is not None),
            key=lambda p: float(p.grad.abs().max()),
        )
        before = probe.detach().clone()
    optimizer.step()
    if not index and torch.equal(before, probe):
        raise ArithmeticError("No first parameter update")
    return {"update": index + 1, "loss": value, "norm": float(norm)}


def fit(job, root, source, device, deadline=float("inf"), stop=None, probe=False):
    folder = root / "jobs" / job.id
    spec = identity(job, source)
    start = time.monotonic()
    model, optimizer = create(job, device)
    scaler = torch.amp.GradScaler("cuda", enabled=False)  # FP32 throughout
    slot, history, _ = resume(folder, spec, model, optimizer, scaler, device)
    if len(history) > job.updates:
        raise ValueError("Cursor beyond endpoint")
    probes = {
        job.updates // 2,
        job.updates // 2 + 1,
        5 * job.updates // 8,
        3 * job.updates // 4,
    }
    for index in range(len(history), job.updates):
        tick = time.monotonic()
        model.train()
        row = advance(job, model, optimizer, index)
        row["seconds"] = time.monotonic() - tick
        history.append(row)
        n = index + 1
        if job.track == "operators" and n in probes:
            row["probe"] = TASKS[job.track].evaluate(model.eval(), job.arm, job.seed)
        pause = n == stop or time.time() >= deadline
        if pause or n % 128 == 0 or n == job.updates:
            slot = save(
                folder, slot, spec, model, optimizer, scaler, device, history, 0
            )
        if pause:
            return None
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("Non-finite final weights")
    model.eval()
    if probe:
        return model
    with torch.no_grad():
        result = TASKS[job.track].evaluate(model, job.arm, job.seed)
    path = root / "weights" / (job.id + ".pt")
    digest = _atomic_save_torch(path, {"model": model.state_dict(), "spec": spec})
    record = {
        "spec": spec,
        "weights": digest,
        "history": history,
        "result": result,
        "result_digest": canonical_sha256(result),
        "parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": job.optimizer,
        "train_seconds": sum(x["seconds"] for x in history),
        "final_attempt_seconds": time.monotonic() - start,
        "gpu_peak_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
        "exposure": {
            "seed": job.seed,
            "microbatches": 2 * job.updates,
            "batch": BATCH[job.track],
        },
        "device": str(device),
        "lane": os.environ.get("PLANTHIR_ASSIGNED_DEVICE", "cpu"),
        "data_examples": job.updates * 2 * BATCH[job.track],
        "composition_examples": job.updates * 8 if job.track == "decision" else 0,
    }
    write_json_safe(root / "receipts" / (job.id + ".json"), record, atomic=True)
    for slot_name in ("slot0", "slot1"):
        for name in ("CHECKPOINT_TYPE_MANIFEST.json", "state.pt"):
            (folder / slot_name / name).unlink(missing_ok=True)
    return record


def canary(job, device):
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    j = replace(job, updates=2)
    with TemporaryDirectory() as d:
        root = Path(d)
        expected = fit(j, root / "direct", "canary", device, probe=True)
        fit(j, root / "resume", "canary", device, stop=1)
        restored = fit(j, root / "resume", "canary", device, probe=True)
        if any(
            not torch.equal(t, restored.state_dict()[k])
            for k, t in expected.state_dict().items()
        ):
            raise ArithmeticError("Canary next-update parity failed")
        return sum(p.numel() for p in restored.parameters())


def main():
    root, source, deadline, *ids = sys.argv[1:]
    root = Path(root)
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checked = set()
    for name in ids:
        j = BY_ID[name]
        if time.time() > float(deadline) - 120:
            break
        try:
            group = (j.track, j.arm, j.scale)
            if group not in checked:
                started = time.monotonic()
                count = canary(j, device)
                checked.add(group)
                write_json_safe(
                    root / "canaries" / (name + ".json"),
                    {
                        "parameters": count,
                        "seconds": time.monotonic() - started,
                        "parity": True,
                    },
                )
            torch.cuda.reset_peak_memory_stats(device)
            print("Starting", name, flush=True)
            if fit(j, root, source, device, float(deadline)) is None:
                break
            print("Saved", name, flush=True)
        except Exception:
            write_json_safe(
                root / "failures" / (name + ".json"),
                {"error": traceback.format_exc(), "job": name},
            )
            raise


if __name__ == "__main__":
    main()
