"""Janus Unified B with a contextual neural correction over the eight output slots."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.janus_unified.lessons import batch as sample
from experiments.janus_unified.mind import Conditioned
from experiments.janus_unified.screen import evaluate

from .mind import Layer


class United(Conditioned):
    def __init__(self, width=512, depth=6):
        super().__init__()
        if width == 0:
            self.context = None
            return
        self.project = nn.Linear(32, width)
        self.context = nn.Sequential(*(Layer(width) for _ in range(depth)))
        self.mix = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 1104),
            nn.GELU(),
            nn.Linear(1104, width),
        )
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8))

    def belief(self, h):
        weights = super().belief(h)
        if self.context is None:
            return weights
        evidence = h[:, :, 8:16, None] * h[:, :, None, :8]
        old = evidence[:, :4].mean(1)
        fresh = evidence[:, 10:].sum(1)
        feedback = (evidence * h[:, :, 18, None, None]).sum(1)
        z = self.project(torch.cat([weights, old, fresh, feedback], -1))
        z = self.context(z)
        return (weights.clamp_min(1e-12).log() + self.readout(z + self.mix(z))).softmax(
            -1
        )


def tasks():
    return [
        {
            "arm": "united",
            "seed": s,
            "width": w,
            "depth": 6 if w else 0,
            "steps": 4096,
            "batch": 64,
            "course": "unified",
            "name": f"united-{w}-{s}",
        }
        for s in (307, 311, 313)
        for w in (512, 0)
    ]


def data(cfg, i, device, n):
    h, q, y = sample(cfg["seed"], i, n)
    if cfg["course"] == "corrupt":
        from .extension import flip

        h = flip(h, 710000000 + cfg["seed"] * 10000 + i, 0.15)
    return tuple(t.to(device) for t in (h, q, y))


def objective(model, h, q, y):
    p, c, _, fast = model(h, q)
    target = ((fast.detach() > 0.5) == y.bool()).float().mean(-1)
    return (
        F.binary_cross_entropy(p, y)
        + 0.25 * F.binary_cross_entropy(fast, y)
        + F.mse_loss(c, target)
    )


def assess(model, cfg):
    results = evaluate(model, 1000 + cfg["seed"], 128, "conditioned")
    return {
        k: {
            m: {
                key: v for key, v in row.items() if key not in ("choices", "by_history")
            }
            for m, row in block.items()
        }
        for k, block in results.items()
    }
