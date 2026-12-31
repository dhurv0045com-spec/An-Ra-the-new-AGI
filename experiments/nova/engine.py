"""Induce and execute sparse programs. Only public observations cross this API."""

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch


def binary(a, ndim):
    a = np.asarray(a)
    if a.ndim != ndim or not a.size or not np.isin(a, [0, 1]).all():
        raise ValueError("nonempty binary array required")
    return a.astype(np.uint8)


def examples(x, y):
    x, y = binary(x, 2), binary(y, 1)
    if len(x) != len(y):
        raise ValueError("unpaired labels")
    return x, y


@dataclass(frozen=True)
class Program:
    """A reduced decision program. Bit j of the address reads wires[j]."""

    width: int
    wires: tuple
    values: tuple
    counts: tuple

    def __post_init__(self):
        if (
            self.width < 1
            or len(set(self.wires)) != len(self.wires)
            or any(not 0 <= i < self.width for i in self.wires)
            or len(self.wires) > 10
            or len(self.counts) != len(self.values)
            or len(self.values) != 1 << len(self.wires)
            or any(not 0 <= p <= 1 for p in self.values)
            or any(n < 0 for n in self.counts)
        ):
            raise ValueError("invalid program")

    def run(self, x):
        x = binary(x, 2)
        if x.shape[1] != self.width:
            raise ValueError("wrong width")
        return np.asarray(self.values)[address(x, self.wires)]

    def export(self):
        return asdict(self)

    @classmethod
    def restore(cls, d):
        return cls(
            d["width"], tuple(d["wires"]), tuple(d["values"]), tuple(d["counts"])
        )

    def source(self):
        """Emit an executable expression in a restricted binary language."""

        def emit(wires, v):
            if len(v) == 1:
                return str(int(v[0] >= 0.5))
            off = emit(wires[1:], v[::2])
            on = emit(wires[1:], v[1::2])
            if on == off:
                return on
            if on == "1" and off == "0":
                return f"x[{wires[0]}]"
            return f"({on} if x[{wires[0]}] else {off})"

        return emit(self.wires, self.values)


def address(x, wires):
    return x[:, list(wires)] @ (1 << np.arange(len(wires)))


def compile_rule(x, y, wires):
    x, y = examples(x, y)
    wires = tuple(map(int, wires))
    if len(wires) > 10 or any(i < 0 or i >= x.shape[1] for i in wires):
        raise ValueError("support exceeds limits")
    idx = address(x, wires)
    n = np.bincount(idx, minlength=1 << len(wires))
    c = np.bincount(idx, weights=y, minlength=len(n))
    p = (c + 0.5) / (n + 1)
    # Unseen addresses borrow from all nearest occupied cells, without peeking at queries.
    known = np.flatnonzero(n)
    for j in np.flatnonzero(n == 0):
        dist = np.array([int(i ^ j).bit_count() for i in known])
        p[j] = 0.5 + 0.5 * (p[known[dist == dist.min()]].mean() - 0.5)
    return Program(x.shape[1], wires, tuple(p.tolist()), tuple(n.tolist()))


def uncertainty(p):
    p = np.asarray(p).clip(1e-8, 1 - 1e-8)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def error(program, x, y):
    return int(((program.run(x) >= 0.5) != y).sum())


def split_scores(x, y, wires):
    """Conditional entropy for all remaining wires, vectorized over input dimensions."""
    idx = address(x, wires)
    d = x.shape[1]
    code = (idx[:, None] * 2 + x) * d + np.arange(d)
    size = (2 << len(wires)) * d
    n = np.bincount(code.ravel(), minlength=size)
    pos = np.bincount(code.ravel(), weights=np.repeat(y, d), minlength=size)
    return (n * uncertainty(pos / n.clip(min=1))).reshape(-1, d).sum(0)


def neural_scores(model, x, y):
    dev = next(model.parameters()).device
    with torch.no_grad():
        a, b = (
            torch.as_tensor(t, device=dev, dtype=torch.float32)[None] for t in (x, y)
        )
        return model(a, b)[0].cpu().numpy().astype(float)


def induce(x, y, model=None, limit=6, forced=(), prior=1.5):
    """Autoregressively select a bounded support by conditional compression and neural prior."""
    x, y = examples(x, y)
    if not 1 <= limit <= 10 or len(set(forced)) != len(forced) or len(forced) > limit:
        raise ValueError("invalid support")
    z = (
        neural_scores(model, x, y).clip(-5, 5)
        if model is not None
        else np.zeros(x.shape[1])
    )
    path = list(forced)
    best = None
    cost = math.inf
    while True:
        prog = compile_rule(x, y, path)
        p = prog.run(x)
        bits = -np.log2(np.where(y, p, 1 - p)).sum()
        penalty = len(path) * math.log2(x.shape[1] + 1) + 0.55 * sum(
            np.asarray(prog.counts) > 0
        )
        value = bits + penalty - prior * z[path].sum()
        if value < cost:
            cost, best = value, prog
        if len(path) >= min(x.shape[1], limit) or error(prog, x, y) == 0:
            return best
        score = split_scores(x, y, path) - prior * z
        score[path] = np.inf
        path.append(int(score.argmin()))


@dataclass(frozen=True)
class Circuit:
    """Execute a variable number of output heads or compose two learned maps."""

    heads: tuple

    def __post_init__(self):
        if not self.heads or len({h.width for h in self.heads}) != 1:
            raise ValueError("incompatible heads")

    def run(self, x):
        return np.stack([h.run(x) for h in self.heads], 1)

    def then(self, other, x):
        return other.run(self.run(x) >= 0.5)


def generate(model, x, y, limit=6):
    y = np.asarray(y)
    if y.ndim == 1:
        y = y[:, None]
    y = binary(y, 2)
    return Circuit(tuple(induce(x, col, model, limit) for col in y.T))


class Explorer:
    """Find a missing dependency by shrinking pairs that disagree inside one cell."""

    def __init__(self, model=None, limit=6):
        self.model = model
        self.limit = limit

    def research(self, x, y, ask, budget=12, kind="active", seed=0, stop=False):
        x, y = examples(x, y)
        if kind not in {"random", "active"} or budget < 0:
            raise ValueError("bad exploration policy")
        rng = np.random.default_rng(seed)
        original = induce(x, y, self.model, self.limit)
        current = original
        known = {tuple(row) for row in x}
        witnesses = []
        log = []

        def purchase(row):
            nonlocal x, y
            val = ask(row.copy())
            if val not in (0, 1):
                raise ValueError("nonbinary reply")
            known.add(tuple(row))
            log.append((row.tolist(), int(val)))
            x = np.vstack((x, row))
            y = np.append(y, np.uint8(val))
            return len(y) - 1

        while len(log) < budget:
            idx = address(x, current.wires)
            left, right = np.where((idx[:, None] == idx) & (y[:, None] < y))
            if stop and not len(left) and min(current.counts) >= 2:
                break
            changed = False
            if kind == "active" and len(left):
                distances = (x[left] != x[right]).sum(1)
                order = np.argsort(distances)
                for j in order:
                    a, b = int(left[j]), int(right[j])
                    if distances[j] == 0:
                        continue
                    while len(log) < budget:
                        diff = np.flatnonzero(x[a] != x[b])
                        if len(diff) == 1:
                            break
                        rng.shuffle(diff)
                        mid = x[a].copy()
                        mid[diff[: len(diff) // 2]] = x[b, diff[: len(diff) // 2]]
                        if tuple(mid) in known:
                            break
                        m = purchase(mid)
                        changed = True
                        if y[m] == y[a]:
                            a = m
                        else:
                            b = m
                    diff = np.flatnonzero(x[a] != x[b])
                    if (
                        len(diff) == 1
                        and int(diff[0]) not in witnesses
                        and len(witnesses) < self.limit
                    ):
                        witnesses.append(int(diff[0]))
                        changed = True
                    if changed:
                        break
            if not changed:
                pool = rng.integers(0, 2, (64, x.shape[1]), dtype=np.uint8)
                pool = np.array([r for r in pool if tuple(r) not in known])
                if not len(pool):
                    break
                k = (
                    int(uncertainty(current.run(pool)).argmax())
                    if kind == "active"
                    else 0
                )
                purchase(pool[k])
            current = induce(x, y, self.model, self.limit, forced=witnesses)
        return current, {
            "purchases": log,
            "witnesses": witnesses,
            "original": original.export(),
        }


def evolve(incumbent, challenger, x, y, min_advantage=2):
    """Retain a new program only on separate, post-proposal audit feedback."""
    x, y = examples(x, y)
    old = error(incumbent, x, y)
    new = error(challenger, x, y)
    take = old - new >= min_advantage
    return (challenger if take else incumbent), {
        "before": old,
        "after": new,
        "accept": take,
    }


def repair(model, x, y, trial, trace, limit=6):
    """Compare two proposed supports with identical evidence, no extra teacher calls."""
    x, y = examples(x, y)
    if trace["purchases"]:
        rows, labels = zip(*trace["purchases"], strict=True)
        x, y = examples(np.vstack((x, rows)), np.append(y, labels))
    free = induce(x, y, model, limit)

    def loo(p):
        ids = address(x, p.wires)
        cells = len(p.counts)
        pos = np.bincount(ids, weights=y, minlength=cells)[ids]
        count = np.bincount(ids, minlength=cells)[ids]
        correct = np.where(y, pos, count - pos)
        return float(-np.log2((correct - 0.5) / count).sum())

    hard, soft = loo(trial), loo(free)
    use_free = soft < hard
    return (
        (free if use_free else trial),
        free,
        {"hard_bits": hard, "free_bits": soft, "use_free": use_free},
    )
