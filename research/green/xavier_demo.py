"""Run a saved Xavier checkpoint from the repository or the standalone ZIP."""

import sys
from pathlib import Path

import torch

from .xavier import Xavier
from .xavier_pilot import sample


def main(path):
    torch.set_num_threads(4)
    m = Xavier.load(path)
    x, y = sample(12, torch.Generator().manual_seed(456))
    print(
        "Trainable parameters",
        sum(p.numel() for p in m.parameters() if p.requires_grad),
    )
    print("Adaptive memory in bytes", m.memory.nbytes())
    print("Input rule proposal", m.decide(x[:1]).answer.tolist())
    print("Novelty and verified acquisition", m.learn(x[0], y[0].tolist().__getitem__))
    print("Recall", m.decide(x[:1]).answer.tolist())
    shifted = x.reshape(-1, 4, 4).roll(1, 2).flatten(1)
    order = m.calibrate_channels(shifted[:8], y[:8])
    print("Channel order from eight anchors", order)
    restored = m.align(shifted[8:], order)
    out, trace = m.generalize(restored, lambda i, s: int(y[8 + i, s]), budget=4)
    print(
        "Purchased labels",
        int((out.evidence >= 0).sum()),
        "transfer checks",
        len(trace),
    )
    print(
        "Composition from all starts",
        m.execute(out.answer, torch.tensor([[0, 1, 2, 3]])).tolist(),
    )
    print("Demo changes are in memory only.")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "Xavier-22M-pilot.pt"))
