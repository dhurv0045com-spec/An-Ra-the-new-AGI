"""Discovery sensitivity to decreasing separation. No neural or benchmark training."""

import json
import sys
from pathlib import Path

import torch

from .xavier10 import Concepts


def sweep():
    rows = []
    for seed in range(11101, 11111):
        for radius in (12, 7, 5, 3):
            g = torch.Generator().manual_seed(seed)
            centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q[:6] * radius

            def draw(n, centers=centers, g=g):
                labels = torch.arange(6).repeat_interleave(n)
                labels = labels[torch.randperm(len(labels), generator=g)]
                return centers[labels] + torch.randn(
                    len(labels), 16, generator=g
                ), labels

            bank = Concepts("cpu")
            x, _ = draw(256)
            bank.discover(x)
            x, y = draw(512)
            routed = bank.route(x)
            counts = torch.zeros(len(bank.links), 6, dtype=torch.long)
            for i in range(len(bank.links)):
                counts[i] = torch.bincount(y[routed == i], minlength=6)
            # Majority mapping for measurement only. Also report missed or split contexts.
            rows.append(
                {
                    "seed": seed,
                    "radius": radius,
                    "groups": len(bank.links),
                    "distinct": int(counts.argmax(1).unique().numel()),
                    "hits": int(counts.max(1).values.sum()),
                    "answered": int(counts.sum()),
                    "n": len(y),
                }
            )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    Path(sys.argv[1]).write_text(json.dumps(sweep(), indent=2) + "\n")
