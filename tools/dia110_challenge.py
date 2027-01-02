"""Post-freeze failure search. No changes to the evaluated agent."""

import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from janus_nova_three.dia106 import bank, memory
from tools.janus110_eval import load
from tools.run_dia110 import OUT, evaluate, save_json


def prefix_control(seed=110905):
    """Privileged control. Supply the transfer boundary and its source address.

    Score the same source query immediately before transfer or after overwriting
    the source. Both are compared to the destination's final gold value.
    """
    from dataclasses import replace

    rng = random.Random(seed)
    pairs = {"before": [], "after": [], "destination": []}
    for i in range(96):
        dst, src, *others = rng.sample(bank("LOCKED_TEST"), 5)
        old, u, v = rng.sample("0123", 3)
        op = ("COPY", "MOVE", "SWAP")[i % 3]
        events = [("WRITE", rng.choice(others), rng.choice("0123")) for _ in range(10)]
        events.insert(rng.randrange(11), ("WRITE", dst, old))
        index = rng.randrange(12)
        by = {k: [] for k in pairs}
        for z in (u, v):
            seq = events.copy()
            seq.insert(index, ("WRITE", src, z))
            full = seq + [(op, dst, src), ("WRITE", src, old)]
            goal = memory(full, dst, fmt=2)
            by["destination"].append(goal)
            by["before"].append(replace(memory(seq, src, fmt=2), gold=goal.gold))
            by["after"].append(replace(memory(full, src, fmt=2), gold=goal.gold))
        for k, group in pairs.items():
            group.append(("A", *by[k]))
    return pairs


def challenge(seed=110904):
    rng = random.Random(seed)
    ps = []
    for j in range(64):
        a, b, c, d, e = rng.sample(bank("LOCKED_TEST"), 5)
        u, v, w = rng.sample("0123", 3)

        def write(k, z):
            return ("WRITE", k, z)

        def add(f, l, r, key=a, fmt=2):
            left, right = [memory(rows, key, fmt=fmt) for rows in (l, r)]
            assert left.gold != right.gold
            ps.append((f, left, right))

        # Read a previously unknown query after many unrelated writes.
        tail = [write(rng.choice([b, c, d, e]), rng.choice("0123")) for _ in range(25)]
        add("A", [write(a, u)] + tail, [write(a, v)] + tail)
        # Same address prefix and suffix. Deliberate one-character confusables.
        mid = rng.choice("abcdefghijklmno".replace(a[1], ""))
        near = a[0] + mid + a[2]
        add(
            "D",
            [write(a, u)] + [write(near, w)] * 16,
            [write(a, v)] + [write(near, w)] * 16,
        )
        # Revisions of two keys with changing order and stale values.
        lead = [write(a, w), write(b, v), ("DELETE", a), ("RESTORE", a)]
        end = [write(b, w), ("DELETE", c), ("DELETE", a), ("RESTORE", a)]
        add("K", lead + [write(a, u)] + end, lead + [write(a, v)] + end)
        # Expose unsupported operators and harder question semantics separately.
        for label, op in [("copy", "COPY"), ("move", "MOVE"), ("swap", "SWAP")]:

            def transfer(z, op=op, a=a, b=b, w=w):
                return [write(a, w), write(b, z), (op, a, b), write(b, w)]

            add(label, transfer(u), transfer(v))
        # Self-guarded write versus a failed guard, same initial state.
        add(
            "conditional",
            [write(a, w), ("COND_UPDATE", a, w, u)],
            [write(a, w), ("COND_UPDATE", a, v, u)],
        )
    return [], ps


if __name__ == "__main__":
    torch.set_num_threads(1)
    part = challenge()
    control = prefix_control()
    out = {}
    for seed in [7, 19, 31]:
        agent = load(OUT / f"janus110-{seed}.pt")
        counts, _ = evaluate(agent, part)
        out[str(seed)] = {
            k: v for k, v in counts.items() if k not in ("changed", "flipped", "stable")
        }
        out[str(seed)]["privileged_timing"] = {
            k: evaluate(agent, ([], v))[0]["changed"] for k, v in control.items()
        }
    print(out)
    save_json(OUT / "challenge.json", out)
