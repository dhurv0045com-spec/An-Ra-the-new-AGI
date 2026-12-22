"""Exercise released Xavier 3 through the sensor, planner and simulator."""

import json
import sys
from pathlib import Path

import torch

from .xavier3 import Xavier3, compose


def sensor(states, seed, noise):
    digits = (states[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
    # Same instrument as the pilot, new readings, no action outcomes as input.
    patterns = torch.tensor(
        [
            [0.0, 1.0, -0.5, 0.2],
            [0.1, -0.2, 1.0, 0.3],
            [-0.5, 0.3, 0.1, 1.0],
            [1.0, 0.1, 0.3, -0.4],
        ]
    )
    return patterns[digits].flatten(1) + noise * torch.randn(
        len(states), 16, generator=torch.Generator().manual_seed(seed)
    )


def evaluate(model):
    from .xavier3_env import environment

    rng = torch.Generator().manual_seed(6401)
    tasks = torch.randint(256, (128, 3), generator=rng)
    inputs = tasks.flatten()
    for sigma in (0.0, 0.30, 0.50):
        readings = sensor(inputs, 6402, sigma)
        draws = [readings, sensor(inputs, 6403, sigma), sensor(inputs, 6404, sigma)]
        adaptive, calls = model.sense(
            readings, lambda ids, n, d=draws: d[n][ids], budget=len(inputs)
        )
        matched = readings.clone()
        ids = torch.randperm(
            len(inputs), generator=torch.Generator().manual_seed(6405)
        )[:calls]
        matched[ids] = (matched[ids] + draws[1][ids]) / 2
        for policy, decoded, extra in (
            ("one", model.perceive(readings), 0),
            ("adaptive", adaptive, calls),
            ("random", model.perceive(matched), calls),
            ("three", model.perceive(sum(draws) / 3), len(inputs) * 2),
        ):
            observed = decoded.reshape(-1, 3)
            for name, domain in (
                ("source", "panel"),
                ("aligned", "warehouse"),
                ("remapped", "foreign"),
                ("grid", "grid"),
            ):
                table = model.worlds[name].table().tolist()
                step = environment(domain)
                successes = 0
                for truth, detected in zip(
                    tasks.tolist(), observed.tolist(), strict=True
                ):
                    if min(detected) < 0:
                        continue
                    plan = compose(table, detected[0], detected[1:])
                    if plan is None:
                        continue
                    state = truth[0]
                    ok = True
                    for ops, goal in zip(plan, truth[1:], strict=True):
                        for a in ops:
                            state = step(state, a)
                        ok &= goal == state
                    successes += ok
                yield {
                    "world": name,
                    "policy": policy,
                    "extra": extra,
                    "noise": sigma,
                    "states_correct": int((tasks == observed).sum()),
                    "states": inputs.numel(),
                    "missions": len(tasks),
                    "completed": successes,
                }


if __name__ == "__main__":
    torch.set_num_threads(4)
    m = Xavier3.load(sys.argv[1], "cuda" if torch.cuda.is_available() else "cpu")
    if len(sys.argv) > 2:
        rows = list(evaluate(m))
        print(
            [
                (r["world"], r["noise"], r["states_correct"], r["completed"])
                for r in rows
            ]
        )
        Path(sys.argv[2]).write_text(json.dumps(rows, indent=2) + "\n")
    else:
        print("Device", next(m.learner.core.parameters()).device)
        states = m.perceive(sensor(torch.tensor([0, 135, 255]), 901, 0.0)).tolist()
        print("Decoded start, waypoint and goal", states)
        for name in m.worlds:
            print(name, m.plan(name, states[0], states[1:]))
