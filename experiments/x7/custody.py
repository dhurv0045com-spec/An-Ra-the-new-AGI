"""Verified generational checkpoints. Previous Kaggle outputs may be mounted read-only."""

from __future__ import annotations

import hashlib
import json
import os
import random
import uuid
from pathlib import Path

import torch


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp-" + uuid.uuid4().hex)
    with tmp.open("w", encoding="utf8") as out:
        json.dump(value, out, sort_keys=True, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def save_checkpoint(folder, model, optimizer, scaler, state):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / ("pending-" + uuid.uuid4().hex)
    device = next(model.parameters()).device
    payload = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scaler=scaler.state_dict(),
        state=state,
        python_rng=random.getstate(),
        cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    torch.save(payload, tmp)
    sha = file_sha(tmp)
    name = sha + ".pt"
    os.replace(tmp, folder / name)
    pointer = folder / "checkpoint.json"
    previous = json.loads(pointer.read_text()) if pointer.exists() else {}
    write_json(
        pointer,
        dict(
            file=name,
            sha256=sha,
            size=(folder / name).stat().st_size,
            spec=state["spec"],
            step=state["step"],
        ),
    )
    old = previous.get("sha256", "")
    if len(old) == 64 and old != sha and all(c in "0123456789abcdef" for c in old):
        (folder / (old + ".pt")).unlink(missing_ok=True)
    return sha


def locate(roots, job_id, spec):
    candidates = []
    for root in roots:
        folder = Path(root) / job_id
        pointer = folder / "checkpoint.json"
        if pointer.exists():
            data = json.loads(pointer.read_text())
            if (
                data["spec"] != spec
                or data["file"] != data["sha256"] + ".pt"
                or len(data["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in data["sha256"])
            ):
                raise ValueError(f"Incompatible checkpoint pointer: {pointer}")
            candidates.append((int(data["step"]), folder, data))
    if not candidates:
        return None
    step = max(c[0] for c in candidates)
    latest = [c for c in candidates if c[0] == step]
    if len({c[2]["sha256"] for c in latest}) != 1:
        raise ValueError(f"Divergent checkpoint branches: {job_id} at {step}")
    _, folder, data = latest[0]
    path = folder / data["file"]
    if path.stat().st_size != data["size"] or file_sha(path) != data["sha256"]:
        raise ValueError(f"Corrupt checkpoint: {path}")
    return path


def restore(path, model, optimizer, scaler, expected_spec):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["state"]
    if state["spec"] != expected_spec:
        raise ValueError("checkpoint payload/spec mismatch")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    random.setstate(payload["python_rng"])
    torch.set_rng_state(payload["cpu_rng"])
    device = next(model.parameters()).device
    if device.type == "cuda" and payload["cuda_rng"] is not None:
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return state
