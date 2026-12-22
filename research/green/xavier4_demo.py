"""Demonstrate a new interface and adaptation to a private cargo layout."""

import sys

import torch

from .xavier3 import explore
from .xavier4 import Xavier4
from .xavier4_env import modified


def main(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = Xavier4.load(path, device)
    remap = modified(6101, "interface")
    print(
        device,
        "binding",
        agent.bind("demo_controls", "source", explore(remap, 3, 64, 6101)),
    )
    simulator = modified(6202, "cargo")
    report = agent.adapt(
        "demo",
        "source",
        explore(simulator, 6202 % 256, 96, 6202),
        ask=simulator,
        budget=8,
    )
    print("First incorrect step and verified replay", report)
    plan = agent.plan("demo", 0, [135, 255])
    if plan is None:
        raise RuntimeError("no path")
    state = 0
    for actions, target in zip(plan, [135, 255], strict=True):
        for action in actions:
            state = simulator(state, action)
        print("Reached", state, "using", actions)
        assert state == target


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Xavier4-22M.pt")
