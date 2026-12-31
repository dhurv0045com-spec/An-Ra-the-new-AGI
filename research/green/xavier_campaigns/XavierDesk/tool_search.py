"""Search over observed outputs, without using a fixed set of action names."""

import json
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from tool_registry import BASE, PROBES, fingerprint


def features(a, b):
    scale = max(1, len(a), len(b))

    def match(x, y):
        return sum(u == v for u, v in zip(x, y)) / scale

    def overlap(x, y):
        return sum((Counter(x) & Counter(y)).values()) / scale

    def grams(x):
        return list(zip(x, x[1:]))

    x, y = a.casefold(), b.casefold()
    return [
        len(a) / scale,
        len(b) / scale,
        abs(len(a) - len(b)) / scale,
        match(a, b),
        match(a[::-1], b[::-1]),
        match(x, y),
        match(x[::-1], y[::-1]),
        overlap(a, b),
        overlap(x, y),
        overlap(grams(a), grams(b)),
        overlap(grams(x), grams(y)),
        float(a == b),
        float(x == y),
        float(a.strip() == b.strip()),
        float(x.strip() == y.strip()),
        float(a[::-1] == b),
        float(x[::-1] == y),
        float(a in b or b in a),
        abs(sum(c.isspace() for c in a) - sum(c.isspace() for c in b)) / scale,
        abs(sum(c.isdigit() for c in a) - sum(c.isdigit() for c in b)) / scale,
    ]


def rank_net():
    return nn.Sequential(
        nn.Linear(20, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
    )


@lru_cache(maxsize=1)
def network():
    model = rank_net()
    model.load_state_dict(
        torch.load(BASE / "tool_rank.pt", map_location="cpu", weights_only=True)
    )
    return model.cuda().eval()


@torch.inference_mode()
def order(rows, target, mode):
    if mode == "hybrid":
        primary = order(rows, target, "distance")
        best = primary[:3]
        rest = order(primary[3:], target, "neural") if len(primary) > 3 else []
        return best + rest
    if mode == "blind":
        return rows
    if mode == "distance":
        return sorted(
            rows,
            key=lambda r: sum(
                abs(len(a) - len(b)) + sum(x != y for x, y in zip(a, b))
                for a, b in zip(r[0], target)
            ),
        )
    data = torch.tensor(
        [features(a, b) for values, _ in rows for a, b in zip(values, target)],
        device="cuda",
    )
    scores = network()(data).reshape(len(rows), -1).mean(1).tolist()
    return [rows[i] for i in sorted(range(len(rows)), key=lambda i: -scores[i])]


class Skills:
    def __init__(self, folder, limit=128):
        self.folder = Path(folder)
        self.limit = limit

    def read(self):
        if not self.folder.exists():
            return []
        records = []
        for file in sorted(self.folder.glob("*.skill"))[: self.limit]:
            try:
                record = json.loads(file.read_text(encoding="utf8"))
                if fingerprint(record) == file.stem:
                    records.append(record)
            except (OSError, ValueError):
                continue
        return records

    def keep(self, reg, path):
        record = {
            "path": list(path),
            "tools": reg.signature(path),
            "behavior": fingerprint(reg.apply(path, PROBES)),
        }
        self.folder.mkdir(exist_ok=True, parents=True)
        dest = self.folder / (fingerprint(record) + ".skill")
        if dest.exists():
            return "already saved"
        if len(list(self.folder.glob("*.skill"))) >= self.limit:
            return "memory full, older skills preserved"
        with dest.open("x", encoding="utf8") as file:
            json.dump(record, file)
        return "saved"

    def recall(self, reg):
        for r in self.read():
            try:
                path = tuple(r["path"])
                if (
                    1 <= len(path) <= 5
                    and reg.signature(path) == r["tools"]
                    and fingerprint(reg.apply(path, PROBES)) == r["behavior"]
                ):
                    yield path
            except Exception:
                continue


class Search:
    def __init__(self, reg, skills=None, mode="neural", beam=5, depth=5):
        self.reg = reg
        self.skills = skills
        self.mode = mode
        self.beam = beam
        self.depth = depth
        self.probes = 0
        self.reused = False

    def solve(self, source, target, timeout=20):
        source, target = tuple(source), tuple(target)
        if (
            not source
            or len(source) != len(target)
            or len(source) > 8
            or any(len(s.encode()) > 256 for s in source + target)
        ):
            raise ValueError("Provide 1 to 8 short input and output pairs.")
        if any(
            len({y for x, y in zip(source, target) if x == k}) > 1 for k in set(source)
        ):
            raise ValueError("The examples contradict each other.")
        if source == target:
            raise ValueError("Show at least one change.")
        start = time.monotonic()
        self.probes = 0
        self.reused = False
        if self.skills:
            for path in self.skills.recall(self.reg):
                try:
                    self.probes += 1
                    if self.reg.apply(path, source) == target:
                        self.reused = True
                        return path
                except Exception:
                    continue
        rows = [(source, ())]
        seen = {source}
        keys = sorted(self.reg.tools, key=lambda k: (not k.startswith("arrow.utf8"), k))
        for depth in range(self.depth):
            next_rows = []
            for values, path in rows:
                for key in keys:
                    if time.monotonic() - start > timeout:
                        raise ValueError(
                            "Search budget reached. No task output created."
                        )
                    self.probes += 1
                    try:
                        new = self.reg.tools[key](values)
                    except Exception:
                        continue
                    if new == target:
                        return path + (key,)
                    if new in seen or len(set(new)) < len(set(target)):
                        continue
                    seen.add(new)
                    next_rows.append((new, path + (key,)))
            if not next_rows:
                break
            rows = order(next_rows, target, self.mode)[: self.beam]
        raise ValueError(
            "No tool sequence matched every example within the search budget. No task output created."
        )


class Clarify(ValueError):
    def __init__(self, row):
        self.row = row
        super().__init__(
            f"Two matching rules disagree on {row[:80]!r}. Add a before/after example for that value."
        )


def choose(reg, source, target, test, skills=None):
    """Use the stronger baseline, but check a competing neural proposal against unseen inputs."""
    plans = []
    count = 0
    reused = False
    for mode in ("distance", "neural"):
        search = Search(reg, skills if mode == "distance" else None, mode=mode)
        try:
            plans.append(search.solve(source, target))
            reused = reused or search.reused
        except ValueError:
            pass
        count += search.probes
    if not plans:
        wider = Search(reg, mode="hybrid", beam=18)
        plans.append(wider.solve(source, target))
        count += wider.probes
    if len(plans) > 1 and plans[0] != plans[1]:
        a, b = (reg.apply(p, test) for p in plans)
        for s, x, y in zip(test, a, b):
            if x != y:
                raise Clarify(s)
    return plans[0], count, reused
