"""Local Xavier 2 demonstration with optional CUDA inference."""

import sys

import torch

from .xavier2 import Xavier2
from .xavier_pilot import sample


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = Xavier2.load(sys.argv[1] if len(sys.argv) > 1 else "Xavier2-22M.pt").accelerate(
        device
    )
    print(
        "Xavier 2",
        device,
        "verified records",
        len(m.memory.views),
        "bytes",
        m.memory.nbytes(),
    )
    views, truth = sample(16, torch.Generator().manual_seed(7901))
    print("Proposal", m.step(views[0]))
    print("Acquisition", m.step(views[0], ask=truth[0].tolist().__getitem__, budget=4))
    print("Reuse", m.step(views[0]))
    for _ in range(24):
        m.memory.feedback(0, [0, 0, 0, 0, 1])
    print("Panel", m.step(views[0], panel=lambda row, src, state: int(truth[0, state])))
    for x, y in zip(views[1:], truth[1:], strict=True):
        m.learn(x, y.tolist().__getitem__)
    rules = m.memory.predict(views)
    path = m.plan(rules, 0, 3)
    print("Shortest operator path from state 0 to state 3", path)
    if path is not None:
        print("Execution", m.execute(rules, torch.tensor([path])))
    print("Session changes were not saved.")


if __name__ == "__main__":
    main()
