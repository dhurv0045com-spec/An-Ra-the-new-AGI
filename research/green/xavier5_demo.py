"""CUDA/CPU live demo. One trajectory, one sensor reading per action, no peeking."""

import json
import sys
from pathlib import Path
from random import Random

import torch

from .xavier5 import Tracker, Xavier5
from .xavier5_sensor import sensor


def live(agent, seed=7301):
    # A separate deployment session. The saved stream remains available.
    if agent.tracker.previous is not None:
        raise ValueError("supply a fresh deployment tracker")
    rng = Random(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    state = rng.randrange(256)

    def reading(x):
        return sensor(torch.tensor([x]), gen)[0]

    agent.observe(reading(state))
    results = []
    for phase, n in zip((0, 1, 2, 0), (513, 479, 483, 464), strict=True):
        hits = answered = 0
        events = []
        for i in range(n):
            action = agent.explore_action()
            t = agent.tracker
            expected = None if t.table is None else int(t.table[t.previous, action])
            # This is the only environment transition. A failed action leaves state unchanged.
            gate = (action + phase) % 4
            if rng.random() >= 0.03 and (
                action < 4 or ((state >> gate) & 1) == (phase % 2)
            ):
                state ^= 1 << action
            answered += expected is not None
            hits += expected == state
            event = agent.observe(reading(state), action)
            if event in ("repair", "acquire", "recall", "full"):
                events.append([i + 1, event, agent.tracker.active])
        results.append(
            {
                "phase": phase,
                "steps": n,
                "predicted": answered,
                "correct": hits,
                "events": events,
            }
        )
        print(results[-1], flush=True)
    return results


if __name__ == "__main__":
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Xavier5.load(sys.argv[1] if len(sys.argv) > 1 else "Xavier5-22M.pt", device)
    print(
        device,
        "archived worlds",
        list(model.worlds),
        "saved stream steps",
        model.tracker.steps,
    )
    # One independent run, no midstream reset. No changes to the checkpoint.
    model.tracker = Tracker()
    results = live(model)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(results, indent=2) + "\n")
