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
from experiments.v92 import decision
from experiments.v93 import mix
from experiments.x9.objectives import build_x9_optimizer
from experiments.x9.worker import _atomic_save_torch
from gauntlet.contracts import canonical_sha256

from . import data_budget, forensics, memory, operators, parents, scaling
from .plan import BATCH, BY_ID, PROTOCOL

TASKS = {
    "mix": scaling,
    "op": operators,
    "frozen": forensics,
    "budget": data_budget,
    "memory": memory,
}


def identity(job, source):
    return {
        "job": asdict(job),
        "source": source,
        "protocol": PROTOCOL,
        "parent_sha256": job.parents,
    }


def create(job, device):
    random.seed(job.seed)
    torch.manual_seed(job.seed)
    if job.track == "frozen":
        model = mix.build(job.arm, job.scale, job.seed)
    elif job.track == "memory":
        model = memory.Reader(job.arm)
    else:
        model = TASKS[job.track].build(job.variant, job.scale, job.seed)
    if job.parents:
        target = model.base if job.track == "op" else model
        target.load_state_dict(parents.load(next(iter(job.parents))), strict=True)
    model.to(device)
    torch.manual_seed(job.seed)
    return model, build_x9_optimizer(model, optimizer_name=job.optimizer, lr=job.lr)


def audit_retention(model):
    with torch.no_grad():
        return decision.reference(model.base, "byte_value")


def advance(job, model, optimizer, index):
    module = TASKS[job.track]
    boundary = job.updates // 2
    if index == boundary and job.track == "op":
        if job.arm in ("moments", "reset", "scratch", "protected", "head_fixed"):
            optimizer.state.clear()
        if job.arm in ("reset", "scratch"):
            original, _ = create(job, next(model.parameters()).device)
            model.load_state_dict(original.state_dict())
    optimizer.zero_grad(set_to_none=True)
    size = BATCH[job.track]
    value = 0.0
    inputs = targets = 0
    for micro in (2 * index, 2 * index + 1):
        args = (model, job.variant, job.seed, micro, size)
        if job.track == "op":
            loss = module.loss(*args, boundary=2 * boundary)
        elif job.track == "memory":
            loss = module.loss(model, job.seed, micro, size)
        else:
            loss = module.loss(*args)
            if job.track == "mix":
                a, b, _ = model.exposure
                inputs += a
                targets += b
            else:
                inputs += size * 512
                targets += size * 512
        if loss.ndim or not torch.isfinite(loss):
            raise ArithmeticError("Invalid training loss")
        (loss / 2).backward()
        value += float(loss.detach()) / 2
    if index >= boundary and job.track == "op":
        if job.arm == "protected":
            for name, p in model.named_parameters():
                if name != "maps.2":
                    p.grad = None
        if job.arm == "head_fixed":
            for p in model.to_map.parameters():
                p.grad = None
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    if not norm:
        raise ArithmeticError("No gradient")
    measure = index == 0 or index % 128 == 0
    if measure:
        probe = max(
            (p for p in model.parameters() if p.grad is not None),
            key=lambda p: p.numel(),
        )
        before = probe.detach().clone()
    optimizer.step()
    row = {
        "update": index + 1,
        "loss": value,
        "norm": float(norm),
        "input_tokens": inputs,
        "target_tokens": targets,
    }
    if measure:
        row["relative_update"] = float(
            (probe.detach() - before).norm() / before.norm().clamp_min(1e-8)
        )
        if not index and not row["relative_update"]:
            raise ArithmeticError("No parameter update")
    return row


def observe(job, model):
    model.eval()
    if job.track == "mix":
        result = scaling.evaluate(model, job.variant, job.seed)
        result["diagnostics"] = forensics.diagnostics(model)
        return result
    result = TASKS[job.track].evaluate(model, job.arm, job.seed, job.scale == "tiny")
    if job.track == "op":
        result["decision"] = audit_retention(model)
    return result


def fit(job, root, source, device, deadline=float("inf"), stop=None, probe=False):
    folder = root / "jobs" / job.id
    spec = identity(job, source)
    start = time.monotonic()
    model, optimizer = create(job, device)
    scaler = torch.amp.GradScaler("cuda", enabled=False)  # FP32 throughout
    slot, history, _ = resume(folder, spec, model, optimizer, scaler, device)
    if len(history) > job.updates:
        raise ValueError("Cursor beyond endpoint")
    if not probe and job.track == "op" and not history:
        initial = audit_retention(model.eval())
    for index in range(len(history), job.updates):
        tick = time.monotonic()
        model.train()
        row = advance(job, model, optimizer, index)
        row["seconds"] = time.monotonic() - tick
        history.append(row)
        n = index + 1
        if not probe and job.track == "op" and n == 1:
            row["initial_decision"] = initial
        if not probe and n in job.probes:
            row["probe"] = observe(job, model)
        pause = n == stop or time.time() >= deadline
        if (
            pause
            or n % (2048 if job.track == "budget" else 256) == 0
            or n == job.updates
        ):
            slot = save(
                folder, slot, spec, model, optimizer, scaler, device, history, 0
            )
        if n == 16 or n % 2048 == 0:
            rate = sum(x["seconds"] for x in history[-16:]) / min(n, 16)
            print(
                job.id,
                n,
                round(rate, 4),
                "s/update",
                round((job.updates - n) * rate / 3600, 2),
                "projected remaining train hours",
                flush=True,
            )
        if pause:
            return None
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("Nonfinite weights")
    if probe:
        return model, optimizer.state_dict(), [(x["loss"], x["norm"]) for x in history]
    result = observe(job, model)
    path = root / "weights" / (job.id + ".pt")
    digest = (
        _atomic_save_torch(path, {"model": model.state_dict(), "spec": spec})
        if job.updates
        else None
    )
    record = {
        "replay_microbatches": (job.updates + 3) // 4
        if job.arm
        in ("primitive", "whole", "mixed", "terminal_primitive", "terminal_whole")
        else 0,
        "spec": spec,
        "weights": digest,
        "history": history,
        "result": result,
        "result_digest": canonical_sha256(result),
        "parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": type(optimizer).__name__ if job.updates else None,
        "train_seconds": sum(x["seconds"] for x in history),
        "final_attempt_seconds": time.monotonic() - start,
        "gpu_peak_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
        "exposure": {
            "input_tokens": sum(x["input_tokens"] for x in history),
            "target_tokens": sum(x["target_tokens"] for x in history),
            "microbatches": 2 * job.updates,
            "batch": BATCH[job.track],
        },
        "lane": os.getenv("CUDA_VISIBLE_DEVICES", "cpu"),
    }
    from .analysis import metrics

    metrics(job, record)
    write_json_safe(root / "receipts" / (job.id + ".json"), record, atomic=True)
    for slot_name in ("slot0", "slot1"):
        for name in ("CHECKPOINT_TYPE_MANIFEST.json", "state.pt"):
            (folder / slot_name / name).unlink(missing_ok=True)
    return record


def canary(job, device):
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    if job.track == "frozen":
        model, _ = create(job, device)
        forensics.replay(forensics.evaluate(model, job.arm, job.seed, tiny=True))
        return sum(t.numel() for t in model.parameters())
    j = replace(job, updates=2)
    with TemporaryDirectory() as d:
        root = Path(d)
        expected = fit(j, root / "direct", "canary", device, probe=True)
        fit(j, root / "resume", "canary", device, stop=1)
        restored = fit(j, root / "resume", "canary", device, probe=True)
        torch.testing.assert_close(expected[1:], restored[1:], rtol=0, atol=0)
        expected, restored = expected[0], restored[0]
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
    failed = []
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
                        "check": "next_update" if j.updates else "frozen_replay",
                        "passed": True,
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
            failed.append(name)
            if not torch.cuda.is_available():
                raise
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError("Failed jobs " + str(failed))


if __name__ == "__main__":
    main()
