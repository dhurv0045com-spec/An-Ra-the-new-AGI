"""One uninterrupted trace per seed. Only evaluator code knows phase boundaries."""

import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import torch

from .xavier5 import Tracker, Xavier5, estimate, render
from .xavier5_sensor import sensor


def make(seed, stable=False):
    rng = Random(seed)
    # Four independent controls and four sensors whose preconditions change.
    orders = [rng.sample(range(4), 4) for _ in range(3)]
    laws = []
    for i, order in enumerate(orders):
        table = np.zeros((256, 8), dtype=np.uint8)
        for s in range(256):
            for a in range(8):
                enabled = a < 4 or ((s >> order[a - 4]) & 1) == ((i + a) % 2)
                table[s, a] = s ^ (1 << a) if enabled else s
        laws.append(table)
    sizes = [rng.randint(440, 540) for _ in range(4)]
    state = rng.randrange(256)
    states = [state]
    actions = []
    phases = []
    for i, n in zip((0, 1, 2, 0), sizes, strict=True):
        table = laws[0 if stable else i]
        phases.append((len(actions), n, table))
        for _ in range(n):
            a = rng.randrange(8)
            actions.append(a)
            if rng.random() >= 0.03:
                state = int(table[state, a])
            states.append(state)
    return states, actions, phases


def compare(decoded, actions, phases, mode, states):
    m = Tracker(robust=mode != "plain")
    m.previous = decoded[0]
    window = []
    counts = Counter()
    samples = []
    checkpoints = []
    first = None
    for j, a in enumerate(actions):
        prediction = None if m.table is None else int(m.table[decoded[j], a])
        if mode == "window":
            window.append((decoded[j], a, decoded[j + 1]))
            if (j + 1) % 16 == 0 and len(window) >= 128:
                codes = estimate(window[-160:])
                if codes is not None:
                    m.table = render(codes)
        elif mode != "locked" or m.table is None:
            event = m.update(a, decoded[j + 1])
            if event in ("repair", "recall", "acquire", "full"):
                counts[event] += 1
                checkpoints.append([j + 1, event, m.active])
        samples.append((prediction, m.table))
    for start, n, truth in phases:
        correct = answered = actual = 0
        end = start + n
        for t in range(start, end):
            p = samples[t][0]
            if p is not None:
                answered += 1
                actual += int(p == states[t + 1])
                correct += int(p == int(truth[decoded[t], actions[t]]))
        table = samples[end - 1][1]
        if first is None and table is not None:
            first = table.copy()
        yield {
            "start": start,
            "length": n,
            "correct": correct,
            "answered": answered,
            "actual": actual,
            "final_edges": 0 if table is None else int((truth == table).sum()),
            "recovery": next(
                (
                    t - start + 1
                    for t in range(start, end)
                    if samples[t][1] is not None
                    and (samples[t][1] == truth).mean() >= 0.98
                ),
                None,
            ),
            "events": [entry for entry in checkpoints if start < entry[0] <= end],
        }
    if mode == "adaptive" and first is not None:
        assert any(np.array_equal(render(c), first) for c in m.models)


@torch.no_grad()
def run(base, tuned, dest, metrics, start=7201):
    torch.set_num_threads(4)
    agent = Xavier5.load(base, "cuda")
    original = {k: v.table() for k, v in agent.worlds.items()}
    prior = agent.learner.memory.predict(agent.learner.memory.views)
    from copy import deepcopy

    frozen = deepcopy(agent.stream)
    agent.stream.load_state_dict(
        torch.load(tuned, map_location="cpu", weights_only=True)
    )
    rows = []
    for seed in range(start, start + 8):
        for kind in ("change", "stable", "stress"):
            states, actions, phases = make(seed, kind == "stable")
            stress = kind == "stress"
            x = sensor(
                torch.tensor(states),
                torch.Generator().manual_seed(seed + 800),
                0.80 if stress else 0.55,
                0.30 if stress else 0.22,
            )
            for model, net in (("tuned", agent.stream), ("frozen", frozen)):
                if model == "frozen" and kind == "stable":
                    continue
                codes = torch.cat(
                    [net.decode(batch.cuda())[0].cpu() for batch in x.split(256)]
                ).tolist()
                for mode in (
                    ("adaptive", "plain", "window", "locked")
                    if model == "tuned"
                    else ("adaptive",)
                ):
                    stats = list(compare(codes, actions, phases, mode, states))
                    rows.append(
                        {
                            "seed": seed,
                            "kind": kind,
                            "model": model,
                            "mode": mode,
                            "observations": len(states),
                            "decoded": sum(
                                a == b for a, b in zip(codes, states, strict=True)
                            ),
                            "phases": stats,
                        }
                    )
                if seed == start + 7 and kind == "change" and model == "tuned":
                    agent.tracker.previous = codes[0]
                    for a, t in zip(actions, codes[1:], strict=True):
                        agent.tracker.update(a, t)
        print(seed, flush=True)
    assert all(torch.equal(agent.worlds[k].table(), v) for k, v in original.items())
    assert torch.equal(prior, agent.learner.memory.predict(agent.learner.memory.views))
    agent.save(dest)
    fresh = Xavier5.load(dest)
    assert np.array_equal(fresh.tracker.table, agent.tracker.table)
    assert fresh.tracker.history == agent.tracker.history
    assert all(torch.equal(fresh.worlds[k].table(), v) for k, v in original.items())
    assert torch.equal(prior, fresh.learner.memory.predict(fresh.learner.memory.views))
    metrics.write_text(
        json.dumps(
            {
                "worlds": len(original),
                "records": len(prior),
                "device": torch.cuda.get_device_name(),
                "rows": rows,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), *map(int, sys.argv[5:]))
