"""DIA-61. Cross functional depth growth with a change in input representation."""

import argparse
from pathlib import Path

import torch

from tools.train_nova import SEEDS, digest, fit, load

ARMS = {"base": (0, False), "deep": (4, False), "moments": (0, True), "both": (4, True)}


def grow(root):
    for s in SEEDS:
        parent = load(root / f"micro-{s}/step-600.pt")
        original = digest(parent)
        for k, (layers, interaction) in ARMS.items():
            fit(
                root / "expanded",
                k,
                s,
                parent=parent,
                layers=layers,
                interactions=interaction,
            )
            if digest(parent) != original:
                raise RuntimeError("parent changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    grow(args.root)
