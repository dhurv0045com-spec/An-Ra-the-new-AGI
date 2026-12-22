"""Online timing under random curricula with cyclically yoked controls."""

from pathlib import Path
import sys, random, json
import torch
from growth import batch
from growth_factorial import fit


def decide(seed, order, shuffle=False):
    history = []
    novelty = []
    events = []
    for pos, task in enumerate(order):
        pairs = [batch(seed, task, 16, 1000 + 128 * pos + i, "cpu") for i in range(4)]
        x, y = [torch.cat([a[:12] for a in col]) for col in zip(*pairs)]
        if shuffle:
            y = y[
                torch.randperm(
                    len(y), generator=torch.Generator().manual_seed(seed * 101 + pos)
                )
            ]
        v = torch.nn.functional.normalize((2 * y.float() - 1) @ x, dim=0)
        score = max([abs(float(v @ w)) for w in history], default=0.0)
        history.append(v)
        novelty.append(1 - score)
        if pos in (1, 3, 5):
            events.append(pos if score < 0.65 else pos + 1)
    return events, novelty


if __name__ == "__main__":
    torch.set_num_threads(1)
    seeds = [307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373]
    orders = [random.Random(s).sample(range(8), 8) for s in seeds]
    policies = [decide(s, o) for s, o in zip(seeds, orders)]
    rows = []
    for i, (s, o) in enumerate(zip(seeds, orders)):
        for arm, events in [
            ("online", policies[i][0]),
            ("yoked", policies[i - 1][0]),
            ("shuffle", decide(s, o, True)[0]),
            ("early", [1, 3, 5]),
            ("wide", []),
        ]:
            row = fit(s, False, arm, "rotate", o, events)
            row.update(order=o, novelty=policies[i][1])
            rows.append(row)
        print(s, policies[i][0], flush=True)
    assert sorted(r["active_steps"] for r in rows if r["timing"] == "online") == sorted(
        r["active_steps"] for r in rows if r["timing"] == "yoked"
    )
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
