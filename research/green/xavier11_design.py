"""Additional paired comparison on new instruments. CPU analytical selection only."""

import json
import sys
from pathlib import Path

import torch

from .xavier9 import Xavier9Core
from .xavier11 import Laboratory, controls
from .xavier11_trial import Instrument


def run():
    torch.set_num_threads(1)
    torch.manual_seed(13100)
    core = Xavier9Core(scale="tiny")
    rows = []
    for seed in range(13101, 13137):
        x = controls(1024, 12, torch.Generator().manual_seed(2 * seed))
        modes = (
            ("random", "active", "interaction")
            if seed < 13113
            else ("random", "matched_active", "matched_interaction")
        )
        for mode in modes:
            lab = Laboratory(core, seed + 300)
            env = Instrument(seed)
            lab.collect(env.observe, 12, mode)
            a, b, _, _ = lab.history[0]
            z = lab.features(a[:, :12].double(), 2)
            u = lab.features(x[:, :12].double(), 2)
            weight = torch.linalg.solve(
                z.T @ z + 0.5 * torch.eye(z.shape[1]), z.T @ b.double()
            )
            rows.append(
                {
                    "seed": seed,
                    "arm": mode,
                    "observations": env.n,
                    "mse": float((u @ weight - env.reference(x)).square().mean()),
                    "power": float(a.square().sum(1).mean()),
                }
            )
    return rows


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run(), indent=2) + "\n")
