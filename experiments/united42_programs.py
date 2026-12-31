"""Boolean follow-up. The program search sees observations, never hidden truth."""

import itertools
from functools import lru_cache

import torch

from experiments import dia33
from experiments.united42 import boolean_worlds, read_binary, record


def proposals(order, observed, flex=False):
    mask = sum(1 << v for v in order)
    labels = sum(1 << v for v, y in zip(order, observed, strict=True) if y)
    if len(order) != len(set(order)):
        raise ValueError("duplicate inputs")
    programs = []
    dia33.search(mask, labels, collect=programs)

    def rank(p):
        errors = ((p[2] & mask) ^ labels).bit_count()
        return errors, len(p[0]), p[0]

    # Restore six-leaf reach and the full parity family.
    for p in sorted((v for v in programs if v[1].bit_count() == 5), key=rank)[:16]:
        for leaf in dia33.LEAVES:
            if not p[1] & leaf[1]:
                programs.extend(dia33.join(p, leaf, op) for op in dia33.OPS)
    for size in (4, 5, 6):
        for a, *rest in itertools.combinations(dia33.LEAVES, size):
            for leaf in rest:
                a = dia33.join(a, leaf, "^")
            programs.append(a)
    if flex:
        from experiments import dia36

        score = dia36.pair_scorer(mask, labels)
        programs.extend(
            dia36.proposals(mask, labels, lambda nodes: [r[2] for r in score(nodes)])
        )
    unique = {}
    for p in sorted(programs, key=rank):
        unique.setdefault(p[2], p[0])
        if len(unique) == 8:
            break
    if len(unique) != 8:
        raise ValueError("short candidate set")
    return list(unique.values())


def transcript(i, base):
    order, gold = boolean_worlds(i, base, n=24)
    public = gold[:, :32].clone()
    g = torch.Generator().manual_seed(base + i)
    rows = torch.arange(len(order))
    if i in (38, 39, 40):
        public[:, 30] = 1 - public[:, 30]
    if i == 39:
        public[:, 31] = 1 - public[:, 31]
    if i == 40:
        public[::2, 1] = 1 - public[::2, 1]
    if i in (41, 42):
        first = torch.rand(len(order), generator=g) < (0.5 if i == 41 else 0.75)
        bad = first ^ (rows >= len(rows) // 2)
        if i == 42:
            bad &= torch.rand(len(order), generator=g) < 0.6
        public[bad, 30] = 1 - public[bad, 30]
    return order, public, gold


@lru_cache(maxsize=20)
def prepare(i, base, flex=False):
    order, public, gold = transcript(i, base)
    expr = [
        proposals(xs, ys, flex)
        for xs, ys in zip(order[:, :32].tolist(), public.tolist(), strict=True)
    ]
    table = torch.tensor(
        [
            [[dia33.execute(p, x) for p in group] for x in xs]
            for group, xs in zip(expr, order.tolist(), strict=True)
        ]
    ).float()
    return table, public, gold, expr


def choose(model, table, observed, source, mode):
    # 32 initial examples, pool of 64, 160 withheld. All methods pay three times.
    rows = torch.arange(len(table))
    used = torch.zeros_like(source, dtype=torch.bool)
    counts = (table[:, :32] != observed[..., None]).sum(1)
    x = table[:, 28:32]
    y = observed[:, 28:32]
    pool = table[:, 32:96]
    choices = []
    for _ in range(3):
        if mode == "janus":
            p = read_binary(model, torch.cat([x, pool], 1), y)
        elif mode == "split":
            p = (pool * (-counts.float()).softmax(-1)[:, None]).sum(-1)
        elif mode == "fixed":
            p = torch.zeros_like(source)
        else:
            raise ValueError(mode)
        idx = (p * (1 - p)).masked_fill(used, -1).argmax(-1)
        used[rows, idx] = True
        answer = source[rows, idx]
        response = pool[rows, idx]
        choices.append(idx)
        counts = counts + (response != answer[:, None])
        x = torch.cat([x, response[:, None]], 1)
        y = torch.cat([y, answer[:, None]], 1)
    return counts.argmin(1), torch.stack(choices, 1)


def programs(model, base, flex=False):
    results = {}
    for i in range(33, 43):
        table, public, gold, expr = prepare(i, base, flex)
        arms = {}
        evidence = {}
        for mode in ("fixed", "split", "janus"):
            chosen, idx = choose(model, table, public, gold[:, 32:96], mode)
            pred = table[torch.arange(len(gold)), :, chosen]
            arms[mode] = pred[:, 96:]
            evidence[mode] = {
                "picks": idx.tolist(),
                "exact": (pred == gold).all(-1).tolist(),
                "programs": [
                    row[j] for row, j in zip(expr, chosen.tolist(), strict=True)
                ],
            }
        evidence["covered"] = (table == gold[..., None]).all(1).any(1).tolist()
        results[i] = record("Program selection", arms, gold[:, 96:], evidence=evidence)
    return results
