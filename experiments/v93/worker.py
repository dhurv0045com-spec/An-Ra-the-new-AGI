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
from experiments.x9.worker import _atomic_save_torch
from gauntlet.contracts import canonical_sha256

from . import calibration, mix, parents, transfer
from .plan import BATCH, BY_ID, PROTOCOL

TASKS = {"mix": mix, "transfer": transfer, "calibration": calibration}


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
    if job.track == "mix":
        model = mix.build(job.arm, job.scale, job.seed)
    else:
        base = decision.build(
            job.arm if job.track == "calibration" else "value", job.scale, job.seed
        )
        if job.parents:
            base.load_state_dict(parents.load(next(iter(job.parents))), strict=True)
        model = transfer.wrap(base, job.seed) if job.track == "transfer" else base
        if job.arm in ("donor", "donor_sham"):
            if job.scale == "tiny":
                teacher = torch.randn(3, 16, 16)
            else:
                teacher = parents.load(list(job.parents)[1])["tables"].reshape(
                    3, 16, 16
                )
            model.teacher = teacher.to(device)
    model = model.to(device)
    torch.manual_seed(job.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=job.lr, weight_decay=0.01)
    return model, optimizer


def audit_retention(model):
    from experiments.v92.decision import reference

    return reference(model.base, "value")


def advance(job, model, optimizer, index):
    module = TASKS[job.track]
    boundary = job.updates // 2
    if index == boundary and job.arm == "weights_only":
        optimizer.state.clear()
    if job.arm == "reset" and index == boundary:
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
            if job.track == "transfer"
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
    if not probe and job.track == "transfer" and not history:
        initial = audit_retention(model.eval())
    for index in range(len(history), job.updates):
        tick = time.monotonic()
        model.train()
        row = advance(job, model, optimizer, index)
        row["seconds"] = time.monotonic() - tick
        history.append(row)
        n = index + 1
        if not probe and job.track == "transfer" and n == 1:
            row["initial_decision"] = initial
        if not probe and job.track == "transfer" and n in probes:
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
        return model, optimizer.state_dict(), [(x["loss"], x["norm"]) for x in history]
    with torch.no_grad():
        if job.track == "calibration":
            result = calibration.evaluate(
                model, job.arm, job.seed, tiny=job.scale == "tiny"
            )
        else:
            result = TASKS[job.track].evaluate(model, job.arm, job.seed)
    path = root / "weights" / (job.id + ".pt")
    digest = (
        None
        if job.track == "calibration"
        else _atomic_save_torch(path, {"model": model.state_dict(), "spec": spec})
    )
    record = {
        "spec": spec,
        "weights": digest,
        "history": history,
        "result": result,
        "result_digest": canonical_sha256(result),
        "parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": "AdamW" if job.updates else None,
        "final_decision": audit_retention(model) if job.track == "transfer" else None,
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
        "data_examples": job.updates * 2 * BATCH[job.track]
        + (job.updates * 8 if job.track == "mix" else 0),
        "aux_prefix_examples": job.updates * BATCH[job.track]
        if job.arm in ("prefix", "mispaired", "histogram", "donor", "donor_sham")
        else 0,
        "composition_examples": job.updates * 8 if job.track == "mix" else 0,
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

    if job.track == "calibration":
        model, _ = create(job, device)
        calibration.replay(calibration.evaluate(model, job.arm, job.seed, tiny=True))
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
