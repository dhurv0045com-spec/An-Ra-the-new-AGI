"""Disk-backed continual skills with an LRU of at most eight resident predictors."""

import hashlib
import io
import json
import os
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch

from .xavier14_online import Online, Predictor


class SkillStore:
    """Single-writer task archive. Checkpoint files are immutable after admission."""

    def __init__(self, root, device="cpu", limit=8):
        if not 1 <= limit <= 8:
            raise ValueError("expected one to eight resident tasks")
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.device = torch.device(device)
        self.limit = limit
        self.cache = OrderedDict()
        self.index = self.root / "tasks.json"
        self.records = json.loads(self.index.read_text()) if self.index.exists() else {}
        self.loads = 0
        self.evictions = 0

    def _write(self, path, content):
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)

    def _publish(self, key, model):
        if key in self.records:
            raise KeyError(key)
        buf = io.BytesIO()
        torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()}, buf)
        blob = buf.getvalue()
        digest = hashlib.sha256(blob).hexdigest()
        path = self.root / (digest + ".pt")
        if not path.exists():
            self._write(path, blob)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("corrupt task")
        updated = {**self.records, key: digest}
        self._write(self.index, json.dumps(updated, sort_keys=True).encode())
        self.records = updated

    def import_bank(self, bank):
        for key, m in bank.bank.items():
            self._publish(key, m)

    def _reserve(self):
        if len(self.cache) >= self.limit:
            self.cache.popitem(last=False)
            self.evictions += 1

    def discover(self, key, pool, observe, **kwargs):
        if key in self.records:
            return {"status": "protected", "queries": 0}
        self._reserve()
        trial = Online().to(self.device)
        result = trial.discover(key, pool, observe, **kwargs)
        if result["status"] == "accepted":
            self._publish(key, trial.bank[key])
        return result

    @torch.no_grad()
    def predict(self, key, x):
        if key not in self.records:
            return None
        if key not in self.cache:
            digest = self.records[key]
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("bad task id")
            blob = (self.root / (digest + ".pt")).read_bytes()
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError("corrupt task")
            weights = torch.load(
                io.BytesIO(blob), map_location="cpu", weights_only=True
            )
            self._reserve()
            with torch.random.fork_rng(devices=[]):
                model = Predictor(
                    weights["center"].numel(), weights["net.4.bias"].numel()
                )
            model.load_state_dict(weights)
            self.cache[key] = model.eval().requires_grad_(False).to(self.device)
            self.loads += 1
        self.cache.move_to_end(key)
        out = self.cache[key](x.to(self.device, dtype=torch.float32))
        return out.argmax(-1) if out.shape[-1] > 1 else out.squeeze(-1)
