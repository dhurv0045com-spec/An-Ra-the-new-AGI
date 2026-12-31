"""DIA-43. A larger symbolic library and a fixed-budget policy comparison."""

import time
from functools import lru_cache

import numpy as np
import torch

from experiments import dia33
from experiments.united42 import read_binary
from experiments.united42_programs import choose, proposals, transcript

BASES = (938000000, 939000000)
REPEAT = (940000000, 941000000)
WIDTH = 128


class FixedBatch(torch.nn.Module):
    """Match the CUDA shape for tied question scores, including single rows."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, h, q):
        outputs = []
        for x, y in zip(h.split(32), q.split(32), strict=True):
            pad = (0, 0, 0, 0, 0, 32 - len(x))
            result = self.model(
                torch.nn.functional.pad(x, pad), torch.nn.functional.pad(y, pad)
            )
            outputs.append(result[0][: len(x)])
        return (torch.cat(outputs),)


def evaluate(expr):
    """Evaluate a read-once program as a 256-bit truth vector."""
    stack = []
    for char in expr:
        if char in dia33.OPS:
            b, a = stack.pop(), stack.pop()
            stack.append(dia33.join(a, b, char))
        else:
            stack.append(dia33.LEAVES[int(char)])
    if len(stack) != 1:
        raise ValueError("invalid expression")
    return stack[0][2]


def chains(limit=6):
    """Deduplicate by function after each extension. Every used leaf is essential."""
    level = {v: (p, m) for p, m, v in dia33.PAIRS}
    for depth in range(3, limit + 1):
        nxt = {}
        for vec, (expr, mask) in level.items():
            for bit, used, leaf in dia33.LEAVES:
                if not mask & used:
                    for char, op in dia33.OPS.items():
                        table = op(vec, leaf)
                        if table not in nxt:
                            nxt[table] = (expr + bit + char, mask | used)
        level = nxt
        if depth >= 4:
            for table, (expr, _) in level.items():
                yield expr, table


@lru_cache(maxsize=1)
def library():
    expr = []
    raw = bytearray()
    for p, v in chains():
        expr.append(p)
        raw.extend(v.to_bytes(32, "little"))
    return expr, np.frombuffer(raw, dtype="<u8").reshape(-1, 4)


def expand(order, obs, initial, width=WIDTH):
    if (
        len(order) != 32
        or len(obs) != 32
        or len(set(order)) != 32
        or any(v not in range(256) for v in order)
    ):
        raise ValueError("invalid public examples")
    if any(y not in (0, 1) for y in obs) or width < len(initial):
        raise ValueError("invalid labels or width")
    expr, bank = library()
    mask = sum(1 << i for i in order)
    labels = sum(1 << i for i, y in zip(order, obs, strict=True) if y)
    dist = np.zeros(len(bank), dtype=np.uint8)
    for k in range(4):
        support = np.uint64((mask >> (k * 64)) & ((1 << 64) - 1))
        target = np.uint64((labels >> (k * 64)) & ((1 << 64) - 1))
        dist += np.bitwise_count((bank[:, k] & support) ^ target)
    found = {evaluate(p): p for p in initial}
    # Preserve generation order (shorter expressions first) within a tie.
    for error, n in enumerate(np.bincount(dist)):
        if n:
            for idx in np.flatnonzero(dist == error)[:width]:
                if len(found) == width:
                    break
                found.setdefault(
                    int.from_bytes(bank[idx].tobytes(), "little"), expr[idx]
                )
        if len(found) == width:
            break
    if len(found) != width:
        raise ValueError("insufficient distinct programs")
    return list(found.values()), list(found)


def prepare(base):
    start = time.monotonic()
    expr, bank = library()
    costs = {
        "chains": len(expr),
        "bytes": bank.nbytes,
        "build_seconds": time.monotonic() - start,
    }
    flex_s = wide_s = 0.0
    cases = []
    for i in range(33, 43):
        order, obs, gold = transcript(i, base)
        for j, (xs, ys) in enumerate(zip(order.tolist(), obs.tolist(), strict=True)):
            stamp = time.monotonic()
            initial = proposals(xs[:32], ys, flex=True)
            mid = time.monotonic()
            names, truth = expand(xs[:32], ys, initial)
            flex_s += mid - stamp
            wide_s += time.monotonic() - mid
            packed = np.frombuffer(
                b"".join(t.to_bytes(32, "little") for t in truth), dtype=np.uint8
            )
            table = np.unpackbits(packed.reshape(WIDTH, 32), axis=1, bitorder="little")[
                :, xs
            ].T
            cases.append((names, torch.from_numpy(table), obs[j], gold[j]))
    names, tables, labels, targets = zip(*cases, strict=True)
    costs.update(flex_seconds=flex_s, expand_seconds=wide_s)
    return (
        names,
        torch.stack(tables).float(),
        torch.stack(labels),
        torch.stack(targets),
        costs,
    )


def policy(model, table, obs, source, mode):
    """Only candidate outputs for public examples and the 64 available questions."""
    if table.shape[1] != 96 or obs.shape[1] != 32 or source.shape[1] != 64:
        raise ValueError("budget mismatch")
    if mode in ("original", "old_janus", "soft"):
        if mode != "soft":
            # The original DIA-42 controls only see the retained eight programs.
            table = table[:, :, :8]
        return choose(
            model, table, obs, source, "janus" if mode == "old_janus" else "split"
        )
    if mode not in (
        "fixed",
        "committee",
        "janus",
        "mix",
        "paired",
        "vote4",
        "late",
        "shuffled",
    ):
        raise ValueError("unknown policy")
    pool = table[:, 32:]
    n = len(table)
    rows = torch.arange(n)
    mismatch = table[:, :32] != obs[..., None]
    if mode in ("late", "shuffled"):
        penalty = torch.tensor([3] * 24 + [1] * 8)
        if mode == "shuffled":
            # Reorder the public pairs jointly, equivalently permute their weights.
            penalty = penalty[
                torch.randperm(32, generator=torch.Generator().manual_seed(43))
            ]
        initial = (mismatch * penalty[None, :, None]).sum(1)
        scale = 1
    else:
        initial = mismatch.sum(1)
        scale = 2
    stride = initial.amax(1, keepdim=True) + 1
    paid = torch.zeros_like(initial)
    used = torch.zeros_like(source, dtype=torch.bool)
    chosen = []
    x, y = table[:, 28:32], obs[:, 28:]
    for _ in range(3):
        feasible = paid == paid.amin(1, keepdim=True)
        weight = (
            (-scale * initial.float()).masked_fill(~feasible, -torch.inf).softmax(1)
        )
        p = (pool * weight[:, None]).sum(-1)
        utility = p * (1 - p)
        if mode == "fixed":
            utility.zero_()
        if mode in ("janus", "mix", "paired", "vote4"):
            shortlist = (stride * paid + initial).argsort(dim=1, stable=True)[:, :8]
            inputs = torch.cat([x, pool], 1)
            bits = inputs.gather(2, shortlist[:, None].expand(-1, inputs.size(1), -1))
            if mode in ("paired", "vote4"):
                bits = torch.cat((bits[:, :, :4], 1 - bits[:, :, :4]), 2)
            q = (
                bits[:, y.size(1) :, :4].mean(-1)
                if mode == "vote4"
                else read_binary(model, bits, y)
            )
            neural = q * (1 - q)
            utility = 0.75 * utility + 0.25 * neural if mode == "mix" else neural
        idx = utility.masked_fill(used, -1).argmax(1)
        used[rows, idx] = True
        reply = source[rows, idx]
        z = pool[rows, idx]
        paid += z != reply[:, None]
        chosen.append(idx)
        x = torch.cat([x, z[:, None]], 1)
        y = torch.cat([y, reply[:, None]], 1)
    return (stride * paid + initial).argmin(1), torch.stack(chosen, 1)


def run(model, batch, neural, revision=False):
    names, tables, obs, gold, costs = batch
    results = {}
    arms = (
        (("old_janus", 8), ("janus", WIDTH), ("mix", WIDTH))
        if neural
        else (
            ("original", 8),
            ("narrow", 8),
            ("fixed", WIDTH),
            ("soft", WIDTH),
            ("committee", WIDTH),
        )
    )
    if revision:
        arms = (
            (("janus", WIDTH), ("paired", WIDTH))
            if neural
            else (
                ("committee", WIDTH),
                ("vote4", WIDTH),
                ("late", WIDTH),
                ("shuffled", WIDTH),
            )
        )
    for mode, k in arms:
        idx, picks = policy(
            model,
            tables[:, :96, :k],
            obs,
            gold[:, 32:96],
            "committee" if mode == "narrow" else mode,
        )
        prediction = tables[torch.arange(len(idx)), :, idx]
        results[mode] = {
            "picks": picks.tolist(),
            "winner": idx.tolist(),
            "exact": (prediction == gold).all(1).tolist(),
            "heldout": (prediction[:, 96:] == gold[:, 96:]).sum(1).tolist(),
        }
    if neural:
        return results
    correct = (tables == gold[..., None]).all(1)
    return {
        "programs": names,
        "cost": costs,
        "arms": results,
        "flex": correct[:, :8].any(1).tolist(),
        "wide": correct.any(1).tolist(),
    }
