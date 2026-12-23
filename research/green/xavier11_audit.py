"""Reconstruct experiment traces and compare ridge regression on the same inputs."""

import json
import sys
from pathlib import Path

import torch

from research.green.xavier11 import Laboratory, Xavier11, controls
from research.green.xavier11_trial import Instrument


def run(path):
    torch.set_num_threads(4)
    agent = Xavier11.load(path, "cpu")
    g = torch.Generator().manual_seed(12002)
    # Replay the evaluation RNG advances from the interface and preservation checks.
    for _ in range(2):
        controls(128, 12, g)
    torch.randn(len(agent.concepts.links) * 128, 16, generator=g)
    rows = []
    for seed in (12121, 12122, 12123):
        tests = [controls(512, w, g) for w in (4, 8, 12)]
        for mode in ("random", "active"):
            env = Instrument(seed)
            lab = Laboratory(agent.core, seed + 700)
            hits = []
            for width, test in zip((4, 8, 12), tests, strict=True):
                lab.collect(env.observe, width, mode)
                x, y = [torch.cat([r[i] for r in lab.history]) for i in (0, 1)]
                weights = torch.linalg.solve(x.T @ x + 0.5 * torch.eye(16), x.T @ y)
                hits.append(
                    float((test @ weights - env.reference(test)).square().mean())
                )
                for _ in range(24):
                    torch.randint(len(x), (64,), generator=lab.rng)
            rows.append({"seed": seed, "arm": mode, "ridge_mse": hits})
    for original, replay in zip(agent.lab.history, lab.history, strict=True):
        for a, b in zip(original, replay, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    return rows


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(run(sys.argv[1]), indent=2) + "\n")
