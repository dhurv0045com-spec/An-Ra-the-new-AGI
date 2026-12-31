"""Atomic SHA-256 verified checkpoint save/load for JANUS NOVA ONE."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch


def compute_weights_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(payload: dict[str, Any], path: str | Path) -> dict[str, Any]:
    """Atomically write checkpoint `.pt` and sidecar `.sha256.json` manifest."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    w_sha = compute_weights_sha256(payload["router_state_dict"])
    payload["sha256_weights"] = w_sha
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dest)

    # Compute full file SHA-256
    file_h = hashlib.sha256()
    with dest.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            file_h.update(chunk)
    file_sha = file_h.hexdigest()
    manifest = {
        "schema": "janus-nova-one-ckpt-manifest-v1",
        "file": dest.name,
        "bytes": dest.stat().st_size,
        "file_sha256": file_sha,
        "sha256_weights": w_sha,
        "version": payload.get("version", "unknown"),
        "training_meta": payload.get("training_meta", {}),
    }
    dest.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_checkpoint(path: str | Path, *, map_location: str = "cpu") -> dict[str, Any]:
    """Load and cryptographically verify weight tensor SHA-256."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint not found: {src}")
    payload = torch.load(src, map_location=map_location, weights_only=False)
    if payload.get("schema") != "janus-nova-one-ckpt-v1":
        raise ValueError(f"Unexpected checkpoint schema: {payload.get('schema')}")
    expected = payload.get("sha256_weights")
    actual = compute_weights_sha256(payload["router_state_dict"])
    if expected and expected != actual:
        raise ValueError(f"Checkpoint weight SHA-256 mismatch! expected={expected} actual={actual}")
    return payload
