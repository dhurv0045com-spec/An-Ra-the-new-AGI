"""Versioned compact byte panel. The simulator and renderer never enter the model."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from .dia102_benchmark import (
    MEM_OPTIONS,
    PLAN_OPTIONS,
    PLAN_PERMS,
    SPLITS,
    _sample_memory_problem,
    execute_memory_oracle,
    execute_plan_oracle,
)

CAP = 208  # Includes the task, query, BOS, longest answer and EOS.
FIELDS = ("pos", "key_pos", "door_pos", "has_key")
CODES = ("pos", "key", "dor", "has")
VALUES = "0123"
SYMBOLS = {
    "WRITE": "=",
    "UPDATE": "=",
    "COPY": "<",
    "MOVE": "!",
    "SWAP": "%",
    "DELETE": "-",
    "RESTORE": "+",
    "LINK": ">",
    "COND_UPDATE": "^",
}
CHANGED = frozenset("ADFGIJK")
NAMES = ["".join(x) for x in itertools.product("abcdefghijklmno", repeat=3)]
random.Random(106).shuffle(NAMES)


def bank(split):
    i = SPLITS.index(split)
    return NAMES[500 * i : 500 * (i + 1)]


@dataclass(frozen=True)
class Example:
    history: str
    query: str
    mode: str
    gold: str
    semantic: str
    layout: tuple = ()

    @property
    def choices(self):
        return PLAN_OPTIONS if self.mode == "PLAN" else MEM_OPTIONS

    @property
    def prompt(self):
        return self.history + "?" + self.mode + ":" + self.query + "="

    @property
    def label(self):
        return self.choices.index(self.gold)


def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


def semantic(events, query, mode):
    # Canonicalize every entity operand, including both sides of a reference.
    ids = {}

    def token(x):
        if x in VALUES:
            return x
        return ids.setdefault(x, len(ids))

    rows = [
        (("=" if op in ("WRITE", "UPDATE") else op), *map(token, args))
        for op, *args in events
    ]
    return digest((rows, token(query), mode))


def memory(events, q, mode="LATEST", fmt=0):
    sep = (";", "|", ",", " / ")[fmt]

    def record(ev):
        op, key, *args = ev
        sym = SYMBOLS[op]
        if sym == "=":
            sym = ("=", ":", "~", " is ")[fmt]
        return key + sym + "".join(args)

    history = sep.join(map(record, events))
    y = execute_memory_oracle(tuple(events), q, mode)
    return Example(history, q, mode, y, semantic(events, q, mode))


def plans(split):
    pools = defaultdict(list)
    for x in itertools.product(range(8), range(8), range(1, 8), range(2)):
        pools[execute_plan_oracle(*x)].append(x)
    rng = random.Random(106110)
    i = SPLITS.index(split)
    for y, xs in pools.items():
        rng.shuffle(xs)
        # All four classes have at least 56 distinct states.
        yield y, xs[(0, 24, 32, 40)[i] : (24, 32, 40, 56)[i]]


def render_plan(x, order, fmt):
    fields = {k: c + "=:~"[fmt] + str(v) for k, c, v in zip(FIELDS, CODES, x)}
    return Example(
        ";|,"[fmt].join(fields[k] for k in order),
        "act",
        "PLAN",
        execute_plan_oracle(*x),
        digest(x),
        tuple(order),
    )


def pair(rng, split, family, fmt, length):
    a, b, c, *rest = rng.sample(bank(split), 6)
    val = lambda: rng.choice(VALUES)
    u, v, w = rng.sample(VALUES, 3)
    write = lambda k, x: ("WRITE", k, x)
    ev = [write(rng.choice(rest), val()) for _ in range(length)]
    # Ordered target events are interleaved with unrelated writes at random offsets.
    left, right = [write(a, u), write(b, v)], [write(a, u), write(b, v)]
    qb, mode = a, "LATEST"
    if family == "A":
        right[0] = write(a, v)
    elif family == "B":
        right[1] = write(b, w)
    elif family == "D":
        right = [write(b, u), write(a, v)]
    elif family == "F":
        qb = b
    elif family == "G":
        mode = "REF2"
        left = [("LINK", a, b), write(b, u), write(c, v)]
        right = [("LINK", a, c), write(b, u), write(c, v)]
    elif family == "I":
        left = [write(a, u), write(a, v)]
        right = left[::-1]
    elif family == "J":
        left = [write(a, u), write(b, v), ("DELETE", b)]
        right = [write(a, u), write(b, v), ("DELETE", a)]
    elif family == "K":
        left = [write(a, w), write(a, u), ("DELETE", a), ("RESTORE", a)]
        right = [write(a, w), write(a, v), ("DELETE", a), ("RESTORE", a)]
    elif family not in ("C", "E"):
        raise ValueError(family)
    # Vary relative target order except when the manipulation requires chronology.
    if family not in "IJK":
        perm = rng.sample(range(len(left)), len(left))
        left, right = [[z[i] for i in perm] for z in (left, right)]
    offsets = sorted(rng.sample(range(len(ev) + len(left)), len(left)))

    def interleave(values):
        seq = list(ev)
        for i, event in zip(offsets, values):
            seq.insert(i, event)
        return seq

    x, y = interleave(left), interleave(right)
    if family == "C":
        keys = [a, b, *rest]
        ren = dict(
            zip(keys, rng.sample([k for k in bank(split) if k not in keys], len(keys)))
        )
        y = [write(ren[k], z) for _, k, z in x]
        qb = ren[a]
    elif family == "E":
        y += [write(rng.choice(rest), val()) for _ in range(4)]
    return memory(x, a, mode, fmt), memory(y, qb, mode, fmt)


def panel(seed, *, final=False):
    """A final draw uses a separately frozen seed. No locked examples in development."""
    seen = set()
    result = {}
    for i, split in enumerate(SPLITS[: 4 if final else 3]):
        rng = random.Random(seed + 1009 * i)
        rows, pairs = [], []
        orders = PLAN_PERMS[split]
        for y, xs in plans(split):
            for j, order in enumerate(orders):
                for k in range(2):
                    state = xs[2 * j + k]
                    fmt = k if i < 2 else 2
                    a = render_plan(state, order, fmt)
                    b = render_plan(state, orders[(j + 1) % len(orders)], fmt)
                    assert a.gold == b.gold == y
                    rows.append(a)
                    pairs.append(("H", a, b))
        n = (96, 16, 24, 32)[i]
        for family in "ABCDEFGIJK":
            for _ in range(n):
                for attempt in range(100):
                    fmt = rng.randrange(2) if i < 2 else 2
                    length = rng.randint(3, 9) if i < 2 else rng.randint(10, 16)
                    a, b = pair(rng, split, family, fmt, length)
                    ids = {a.semantic, b.semantic}
                    if not ids & seen:
                        seen.update(ids)
                        break
                else:
                    raise RuntimeError("insufficient distinct histories")
                pairs.append((family, a, b))
        # Keep rich transfer operations in the panel even if the reader cannot solve them.
        for j in range(n * 3):
            while True:
                old = _sample_memory_problem(
                    rng, split, j, query_op="FIRST" if j % 4 == 0 else "LATEST"
                )
                names = dict(
                    zip(old.entities, rng.sample(bank(split), len(old.entities)))
                )
                ev = [
                    (op, *(names.get(t, t) for t in args)) for op, *args in old.events
                ]
                row = memory(
                    ev,
                    names[old.query_entity],
                    old.query_op,
                    2 if i >= 2 else rng.randrange(2),
                )
                if row.semantic not in seen:
                    seen.add(row.semantic)
                    rows.append(row)
                    break
        rng.shuffle(rows)
        rng.shuffle(pairs)
        result[split] = (rows, pairs)
    return result


def audit(suite):
    report = {}
    seen, byte_seen = set(), set()
    for split, (rows, pairs) in suite.items():
        examples = rows + [e for _, a, b in pairs for e in (a, b)]
        ids = {x.semantic for x in examples}
        prompts = {x.prompt for x in examples}
        if ids & seen or prompts & byte_seen:
            raise ValueError("cross-split overlap")
        seen.update(ids)
        byte_seen.update(prompts)
        orders = defaultdict(Counter)
        sizes = []
        for e in examples:
            sizes.append(len(e.prompt.encode()) + 2 + max(map(len, e.choices)))
            if e.layout:
                orders[e.layout][e.gold] += 1
            if e.gold not in e.choices:
                raise ValueError("unreachable answer")
        if max(sizes) > CAP or set(orders) != set(PLAN_PERMS[split]):
            raise ValueError("size/layout mismatch")
        for cnt in orders.values():
            if set(cnt) != set(PLAN_OPTIONS) or len(set(cnt.values())) != 1:
                raise ValueError("layout predicts answer")
        for f, a, b in pairs:
            if a.prompt == b.prompt or (a.gold != b.gold) != (f in CHANGED):
                raise ValueError(f"invalid {f} pair")
        report[split] = {
            "rows": len(rows),
            "pairs": len(pairs),
            "unique_semantics": len(ids),
            "max_encoded": max(sizes),
            "layouts": len(orders),
            "fingerprint": digest([(x.prompt, x.gold) for x in examples]),
        }
    return report
