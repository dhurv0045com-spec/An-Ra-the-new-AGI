"""DIA-47 and 49. Public proposals and target-disjoint challenge cohorts."""

import random
from pathlib import Path

import torch

from experiments import dia33 as d
from experiments import dia35, dia43
from experiments.united42_programs import proposals, transcript
from tools.run_united42 import save


def evaluate(expr):
    stack = []
    for c in expr:
        if c == "?":
            off, on, key = stack.pop(), stack.pop(), stack.pop()
            stack.append((key & on) | (~key & off))
        elif c in d.OPS:
            b, a = stack.pop(), stack.pop()
            stack.append(d.OPS[c](a, b))
        else:
            stack.append(d.LEAVES[int(c)][2])
    if len(stack) != 1:
        raise ValueError(expr)
    return stack[0]


def extend(public, labels, names):
    if len(set(public)) != len(public) or len(labels) != len(public):
        raise ValueError("bad examples")
    mask = sum(1 << x for x in public)
    y = sum(int(v) << x for x, v in zip(public, labels, strict=True))

    def cost(p):
        return ((evaluate(p) ^ y) & mask).bit_count(), len(p), p

    seen = {evaluate(p) for p in names}
    extra = []

    def add(pool):
        stop = len(extra) + 16
        for p in sorted(pool, key=cost):
            t = evaluate(p)
            if t not in seen:
                extra.append(p)
                seen.add(t)
                if len(extra) == stop:
                    return
        raise ValueError("short proposal set")

    edits = set()
    for p in sorted(names, key=cost)[:16]:
        for k, c in enumerate(p):
            for z in d.OPS if c in d.OPS else "01234567":
                if z != c and (z in d.OPS or z not in p):
                    edits.add(p[:k] + z + p[k + 1 :])
    add(edits)
    forks = set()
    for key, _, bits in d.LEAVES:
        atoms = [a for a in d.LEAVES + d.PAIRS if key not in a[0]]

        def side(m, atoms=atoms):
            return [
                p
                for _, p in sorted((((t ^ y) & m).bit_count(), p) for p, _, t in atoms)[
                    :6
                ]
            ]

        for a in side(mask & bits):
            for b in side(mask & ~bits):
                if a != b:
                    forks.add(key + a + b + "?")
    add(forks)
    return names + extra


def training_truths():
    out = set()
    for b in range(938000000, 944000000, 1000000):
        for i in range(33, 43):
            xs, _, ys = transcript(i, b)
            for row, truth in zip(xs.tolist(), ys.tolist(), strict=True):
                out.add(sum(int(y) << x for x, y in zip(row, truth, strict=True)))
    return out


def target(r, i):
    a, b, c, e, f, g = r.sample("01234567", 6)
    if i == 33:
        return d.world("balanced", r.randrange(10**9))[0]
    if i == 34:
        return a + "".join(v + "^" for v in [b, c, e, f, g][: r.randint(3, 5)])
    if i == 35:
        return dia35.make_target("stress", r)[-1][0]
    if i == 43:
        return a + b + c + r.choice("&|^") + e + f + r.choice("&|^") + "?"
    if i == 44:
        return a + b + "^" + a + c + "|&"
    return a + "".join(
        v + r.choice("&|^") for v in [b, c, e, f, g][: (5 if i == 36 else 4)]
    )


def generate(seed, seen):
    rng = random.Random(seed)
    rows = []
    for i in range(33, 45):
        for j in range(24):
            for _ in range(2000):
                p = target(rng, i)
                t = evaluate(p)
                if t not in seen:
                    break
            else:
                raise RuntimeError("target family exhausted")
            seen.add(t)
            order = rng.sample(range(256), 256)
            obs = [t >> k & 1 for k in order[:32]]
            if i in (38, 39, 40) or (
                i in (41, 42) and rng.random() < (0.5 if i == 41 else 0.3)
            ):
                obs[30] ^= 1
            if i == 39:
                obs[31] ^= 1
            if i == 40 and j % 2 == 0:
                obs[1] ^= 1
            xs = order[:32]
            initial = proposals(xs, obs, True)
            names, _ = dia43.expand(xs, obs, initial)
            rows.append(
                {
                    "panel": i,
                    "expr": p,
                    "order": order,
                    "obs": obs,
                    "names": extend(xs, obs, names),
                }
            )
    main, novel = rows[:240], rows[240:]
    rng.shuffle(main)
    rng.shuffle(novel)
    return main + novel


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    used = training_truths()
    for seed in (95501, 95502):
        records = generate(seed, used)
        save(Path(sys.argv[1]) / f"blind-{seed}.json", records)
        print("Prepared", seed, len(records), flush=True)
