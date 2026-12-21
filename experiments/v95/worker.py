"""One accelerator lane. Fixed-rate FP32, two microbatches per successful update."""

import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

from anra_v5.palantiri import write_json_safe
from anra_v5.planthir.archives import _stream_file_sha256
from experiments.v9.train import resume, save
from experiments.v94 import operators
from experiments.x9.worker import _atomic_save_torch
from gauntlet.contracts import canonical_sha256

from . import byte as scaling
from . import donors, evaluation, judge, program, retention
from .plan import registry


def create(j, device):
    arm, seed, tiny = j["arm"], j["seed"], j["tiny"]
    torch.manual_seed(seed)
    random.seed(seed)
    if j["track"] in ("donor", "retention"):
        return (donors if j["track"] == "donor" else retention).build(
            arm, seed, device, tiny
        )
    if j["track"] == "program":
        m = program.build(j).to(device)
        lr = 0.0003
    else:
        m = scaling.build(arm.split("_")[0], j["scale"], seed).to(device)
        lr = 0.00003 if arm.endswith("_low") else 0.0001
    return m, torch.optim.AdamW(m.parameters(), lr=lr)


def objective(m, j, step):
    if j["track"] == "program":
        return program.loss(m, j, step)
    if j["track"] == "byte":
        return scaling.loss(m, j["arm"].split("_")[0], j["seed"], step, j["batch"])
    mod = retention if j["track"] == "retention" else donors
    return mod.loss(m, j["arm"], j["seed"], step, j["tiny"])


@torch.no_grad()
def observe(m, j):
    m.eval()
    arm, seed = j["arm"], j["seed"]
    if j["track"] == "program":
        return evaluation.evaluate(m, j)
    if j["track"] == "byte":
        return scaling.evaluate(m, arm.split("_")[0], seed)
    if j["track"] == "retention":
        return {
            "operators": retention.evaluate(m, arm, seed, j["tiny"]),
            "decision": retention.probe(m, arm, seed, j["tiny"]),
        }
    return donors.evaluate(m, arm, seed, j["tiny"])


def validate(j, result):
    if j["track"] == "program":
        return evaluation.replay(j, result)
    elif j["track"] == "byte":
        return scaling.replay(result)
    elif j["track"] == "retention":
        retention.replay_decision(result["decision"], j["tiny"])
        return operators.replay(result["operators"])
    else:
        return donors.replay(j["arm"], j["seed"], j["tiny"], result)


def cold(path, digest, expected, device):
    if _stream_file_sha256(path) != digest:
        raise ValueError("cold weight mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    j = state["spec"]["job"]
    m, _ = create(j, device)
    m.load_state_dict(state["model"])
    result = observe(m, j)
    validate(j, result)
    if canonical_sha256(result) != expected:
        raise ValueError("cold prediction mismatch")


def fit(root, source, j, device, deadline=float("inf"), stop=None):
    k = j["id"]
    spec = {"source": source, "job": j}
    folder = root / "jobs" / k
    folder.mkdir(parents=True, exist_ok=True)
    m, opt = create(j, device)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    stage0 = judge.preflight(m.eval(), j, device)
    write_json_safe(folder / "stage0.json", stage0)
    if not stage0["preflight_passed"]:
        raise RuntimeError(str(stage0["verdicts"][-1]))
    slot, history, _ = resume(folder, spec, m, opt, scaler, device)
    if slot is None and any(folder.glob("slot*/state.pt")):
        raise ValueError("orphan checkpoint")
    if len(history) > j["updates"]:
        raise ValueError("invalid cursor")
    boundary = j["updates"] // 2
    is_ret = j["track"] == "retention"
    if is_ret and not history:
        write_json_safe(folder / "before.json", observe(m, j))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if not history:
        # Native contract canary. Independent of unsupported Gauntlet text capabilities.
        m.train()
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(j["seed"])
        random.seed(j["seed"])
        test = objective(m, j, 0)
        test.backward()
        if not torch.isfinite(test) or not any(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.abs().max() > 0
            for p in m.parameters()
        ):
            raise ArithmeticError("native preflight")
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(j["seed"])
        random.seed(j["seed"])
    for i in range(len(history), j["updates"]):
        tick = time.monotonic()
        m.train()
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for micro in (2 * i, 2 * i + 1):
            value = objective(m, j, micro)
            if not torch.isfinite(value):
                raise ArithmeticError("loss")
            (value / 2).backward()
            loss += float(value.detach()) / 2
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1, error_if_nonfinite=True
        )
        if norm <= 0:
            raise ArithmeticError("zero gradient")
        n = i + 1
        row = {"update": n, "loss": loss, "norm": float(norm)}
        if i == 0:
            active = [
                (name, p)
                for name, p in m.named_parameters()
                if p.grad is not None and p.grad.abs().max() > 0
            ]
            watched = [(name, p, p.detach().clone()) for name, p in active]
        opt.step()
        if i == 0:
            row["changed"] = [
                name for name, p, before in watched if not torch.equal(before, p)
            ]
            row["active_parameters"] = sum(p.numel() for _, p in active)
            if not row["changed"]:
                raise RuntimeError("no updates")
            del watched, active
        row["seconds"] = time.monotonic() - tick
        history.append(row)
        if is_ret and n in {boundary + v for v in (0, 2, 4, 8, 16, 32)}:
            write_json_safe(folder / f"probe-{n}.json", observe(m, j))
            if n == boundary:
                row["boundary_sha"] = _atomic_save_torch(
                    folder / "boundary.pt", m.state_dict()
                )
        pause = n == stop or time.time() >= deadline
        if pause or n % 128 == 0 or n in (1, boundary, j["updates"]):
            slot = save(folder, slot, spec, m, opt, scaler, device, history, 0)
        if n == 1 or n % 256 == 0:
            print(k, n, loss, "seconds/update", row["seconds"], flush=True)
        if pause:
            return None
    if not all(torch.isfinite(p).all() for p in m.parameters()):
        raise ArithmeticError("nonfinite weights")
    t = time.monotonic()
    result = observe(m, j)
    metrics = validate(j, result)
    swap = None
    if is_ret:
        bp = folder / "boundary.pt"
        if _stream_file_sha256(bp) != history[boundary - 1]["boundary_sha"]:
            raise ValueError("boundary hash")
        swap = retention.restore_probe(
            m,
            torch.load(bp, map_location="cpu", weights_only=True),
            j["seed"],
            j["tiny"],
        )
    stage1 = judge.measure(m.eval(), j, device)
    stage1["training_metadata"].update(
        attempted_updates=len(history),
        successful_updates=len(history),
        effective_batch_size=j["batch"] * 2,
        n_seeds=1,
    )
    if stage1["counts"]["ADAPTER_ERROR"]:
        write_json_safe(folder / "adapter_error.json", stage1)
        raise RuntimeError("Gauntlet adapter error")
    path = root / "weights" / (k + ".pt")
    digest = _atomic_save_torch(path, {"model": m.state_dict(), "spec": spec})
    params = sum(p.numel() for p in m.parameters())
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    del m, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.v95.worker",
            "cold",
            str(path),
            digest,
            canonical_sha256(result),
            str(device),
        ],
        check=True,
    )
    record = {
        "metrics": metrics,
        "spec": spec,
        "weights": digest,
        "cold_verified": True,
        "stage0": stage0,
        "stage1": stage1,
        "result": result,
        "swaps": swap,
        "parameters": params,
        "first_update": history[0],
        "train_seconds": sum(x["seconds"] for x in history),
        "eval_and_cold_seconds": time.monotonic() - t,
        "peak_bytes": peak,
    }
    write_json_safe(folder / "history.json", history)
    write_json_safe(root / "receipts" / (k + ".json"), record, atomic=True)
    for s in ("slot0", "slot1"):
        for f in ("state.pt", "CHECKPOINT_TYPE_MANIFEST.json"):
            (folder / s / f).unlink(missing_ok=True)
    return record


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1] == "cold":
        return cold(
            Path(sys.argv[2]), sys.argv[3], sys.argv[4], torch.device(sys.argv[5])
        )
    root, source, volume, deadline, *keys = sys.argv[1:]
    root = Path(root)
    device = torch.device(os.getenv("V95_DEVICE", "cuda:0"))
    jobs = registry(volume, os.getenv("V95_TINY") == "1")
    failures = []
    for key in keys:
        if time.time() > float(deadline) - 180:
            break
        try:
            if fit(root, source, jobs[key], device, float(deadline)) is None:
                break
        except Exception:  # noqa: BLE001 - isolate independent jobs and persist traceback
            failures.append(key)
            write_json_safe(
                root / "failures" / (key + ".json"),
                {"error": traceback.format_exc(), "source": source},
            )
            traceback.print_exc()
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
