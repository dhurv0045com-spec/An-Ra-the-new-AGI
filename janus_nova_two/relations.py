"""Public syntax and independently generated counterfactual assignment problems."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from string import ascii_lowercase

OPTIONS = tuple("0123")
FIRST = "First recorded value of target?"
LAST = "Latest overwritten value of target?"


@dataclass(frozen=True)
class Record:
    prompt: str
    gold: str
    group: str
    parent: str
    side: int


def parse(prompt):
    """Read assignment syntax only. A plain log has implicit chronological order."""
    parts = dict(line.split(":", 1) for line in prompt.splitlines() if ":" in line)
    fields = dict(bit.split("=", 1) for bit in parts["FACTS"].split("; "))
    entries = []
    for index, token in enumerate(fields["log"].split(";")):
        m = re.fullmatch(r"(\w+)(?:@(\d+))?=(\w+)", token)
        if not m:
            raise ValueError(token)
        key, t, value = m.groups()
        entries.append((key, int(t) if t is not None else index, value))
    return fields["target"], entries, parts["QUERY"]


def oracle(prompt):
    key, entries, query = parse(prompt)
    versions = defaultdict(list)
    for k, t, v in entries:
        versions[k].append((t, v))
    pick = min if query.startswith(("First", "Earliest")) else max
    for _ in range(len(entries) + 1):
        if key in OPTIONS:
            return key
        key = pick(versions[key])[1]
    raise ValueError("unresolved query")


def make_groups(seed, n, *, training=False):
    """Every edit changes just the live terminal write. Same world across test layouts."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i in range(n):
        latest = bool(i % 2)
        chosen = (i // 2) % 4
        alt = (chosen + 1 + i // 8 % 3) % 4
        negatives = sorted(set(range(4)) - {chosen, alt})
        stale, decoy = rng.sample(negatives, 2)
        keys = rng.sample([f"k{j}" for j in range(10)], 9)
        alias = rng.sample([a + b for a in ascii_lowercase for b in "xyz"], 9)
        noise = [(rng.randrange(3, 9), rng.randrange(4)) for _ in range(10)]
        decoy = rng.randrange(4)
        layouts = [
            "near",
            "shuffled",
            "renamed",
            "far",
            "joint",
            "chain2",
            "chain3",
            "paraphrase",
        ]
        if training:
            layouts = ["train"]
        for layout in layouts:
            mixed = layout in ("shuffled", "joint", "chain2", "chain3", "paraphrase")
            names = (
                alias
                if layout in ("renamed", "joint", "chain2", "chain3", "paraphrase")
                else keys
            )
            depth = {"chain2": 2, "chain3": 3}.get(layout, 1)
            if training:
                depth = 1 + (i // 24) % 2
            length = (
                8 if layout in ("far", "joint", "chain2", "chain3", "paraphrase") else 2
            )
            facts = [(names[h], names[h + 1]) for h in range(depth - 1)]
            k = names[depth - 1]
            wrong = [(names[j], str(v)) for j, v in noise[:length]]
            history = [(k, str(stale)), (k, "?")]
            if not latest:
                history.reverse()
            facts += history + wrong + [(names[8], str(decoy))]
            events = [f"{a}@{j}={b}" for j, (a, b) in enumerate(facts)]
            if mixed:
                rng.shuffle(events)
            q = LAST if latest else FIRST
            if layout == "paraphrase":
                q = (
                    "Most recent value of target?"
                    if latest
                    else "Earliest value of target?"
                )
            for side, val in enumerate((chosen, alt)):
                log = ";".join(events).replace("?", str(val))
                fields = [f"log={log}", f"target={names[0]}"]
                if mixed:
                    fields.reverse()
                prompt = (
                    "TASK:long_range_assoc_recall\nFACTS:"
                    + "; ".join(fields)
                    + f"\nQUERY:{q}\nCANDIDATES:0 | 1 | 2 | 3\nOUTPUT:"
                )
                if len(prompt.encode()) > 223 or oracle(prompt) != str(val):
                    raise ValueError(prompt)
                groups[layout].append(
                    Record(prompt, str(val), layout, f"{seed}-{layout}-{i}", side)
                )
    return dict(groups)


def dataset(rows):
    return [
        {
            "case_id": f"{r.parent}.{r.side}",
            "parent_id": r.parent,
            "prompt": r.prompt,
            "gold": r.gold,
            "view": "relevant_edit" if r.side else "base",
            "oracle_expected": oracle(r.prompt),
        }
        for r in rows
    ]


def branch_cases(seed, n):
    """Out-of-template test. Both the first link and the final write have stale alternatives."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i in range(n):
        latest = bool(i % 2)
        names = rng.sample([c + d for c in "QWERTYUIOP" for d in "ABCDEFGH"], 9)
        root, mid, end, other, leaf = names[:5]
        y = i // 2 % 4
        z = (y + 1 + i // 8 % 3) % 4
        bad = rng.choice(sorted(set(range(4)) - {y, z}))
        edges = [
            (root, mid),
            (root, other),
            (mid, end),
            (end, "?"),
            (end, str(bad)),
            (other, leaf),
            (leaf, str(bad)),
        ]
        edges.extend((name, str(rng.randrange(4))) for name in names[5:])
        times = rng.sample(range(10, 100), len(edges))
        for a, b in [(0, 1), (3, 4)]:
            if (times[a] > times[b]) != latest:
                times[a], times[b] = times[b], times[a]
        records = [f"{k}@{t}={v}" for (k, v), t in zip(edges, times)]
        rng.shuffle(records)
        for j, val in enumerate([y, z]):
            fields = [
                f"target={root}",
                "log=" + ";".join(records).replace("?", str(val)),
            ]
            if i % 4 < 2:
                fields.reverse()
            q = LAST if latest else FIRST
            p = (
                "TASK:long_range_assoc_recall\nFACTS:"
                + "; ".join(fields)
                + f"\nQUERY:{q}\nCANDIDATES:0 | 1 | 2 | 3\nOUTPUT:"
            )
            if len(p.encode()) > 223 or oracle(p) != str(val):
                raise ValueError(p)
            groups["fork"].append(Record(p, str(val), "fork", f"{seed}-fork-{i}", j))
    return groups
