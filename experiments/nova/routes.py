"""Sparse routes and matched exhaustive control for 16 binary inputs."""

from functools import lru_cache
from itertools import combinations
import math

import numpy as np
import torch
from experiments.nova.model import Nova
from experiments.nova.scout import evidence2


@lru_cache(None)
def indices(width, k):
    return np.array(list(combinations(range(width), k)), dtype=np.intp)


def low():
    return [indices(16, k) for k in (1, 2)]


def exhaustive():
    return low() + [indices(16, k) for k in (3, 4)]


def shortlist(order):
    selected = np.sort(order[:8])
    return low() + [selected[indices(8, k)] for k in (3, 4)]


def rank(policy, a, b, model=None, seed=0):
    if policy == "random":
        return np.random.default_rng(seed).permutation(16)
    if policy in ("marginal", "max", "energy"):
        unary, pairs = evidence2(a, b)
        z = unary if policy == "marginal" else torch.maximum(unary, pairs.amax(2))
        if policy == "energy":
            z = unary.square() + pairs.amax(2).square()
    else:
        z = model(a, b)
    return z[0].argsort(descending=True, stable=True).numpy()


@lru_cache(None)
def lookup(n):
    # log Beta(m + 1/2, n - m + 1/2) minus log Beta(1/2, 1/2)
    half = np.array([math.lgamma(i + 0.5) for i in range(n + 1)])
    full = np.array([math.lgamma(i + 1) for i in range(2 * n + 1)])
    r = np.arange(n + 1)
    return half[:, None] + half[None, :] - full[r[:, None] + r] - math.log(math.pi)


def posterior(x, y, groups):
    """Restrict the original group prior to visited sets, then renormalize."""
    n = len(x)
    table = lookup(n)
    scores = []
    for k, ix in enumerate(groups, 1):
        # Every incidence column below corresponds to a selected group.
        arity = 1 << k
        codes = np.zeros((16, len(ix)), np.float32)
        codes[ix, np.arange(len(ix))[:, None]] = 1 << np.arange(k)
        addr = (x @ codes).astype(np.intp)
        addr += (np.arange(len(ix)) * arity)[None, :]
        addr += y[:, None] * (arity * len(ix))
        neg, pos = np.bincount(addr.ravel(), minlength=2 * arity * len(ix)).reshape(
            2, len(ix), arity
        )
        scores.append(table[neg, pos].sum(1) - math.log(math.comb(16, k)))
    weights = np.concatenate(scores)
    weights = np.exp(weights - weights.max())
    weights /= weights.sum()
    inclusion = np.zeros(16)
    offset = 0
    for ix in groups:
        w = weights[offset : offset + len(ix)]
        inclusion += np.bincount(
            ix.ravel(), weights=w.repeat(ix.shape[1]), minlength=16
        )
        offset += len(ix)
    return torch.logit(torch.from_numpy(inclusion).float(), eps=1e-6)[None, :]


def evaluate(x, y, q, groups):
    z = posterior(x[0].numpy(), y[0].long().numpy(), groups)
    return z, Nova.predict(x, y, q, z)[0]


@lru_cache(None)
def slices(n):
    # Data-independent row subsets, no task seed or labels.
    if n < 10:
        raise ValueError("Ten observations required")
    return np.random.default_rng(710).random((10, n)).argsort(1)[:, :10]


@lru_cache(None)
def symbols():
    singles, pairs = low()
    return np.r_[1 << singles[:, 0], (1 << pairs).sum(1)]


def masks(ix):
    return (1 << ix).sum(1)


def unpack(keys, k):
    return np.nonzero(keys[:, None] & (1 << np.arange(16)))[1].reshape(-1, k)


def retrieve(x, y):
    """One representative per bucket. Only actual matches become group proposals."""
    rows = slices(len(x))
    # Ten rows into ten bits, using a dense matrix of 10 by 17 only per slice.
    packed = (1 << np.arange(10)) @ np.column_stack([x, y])[rows].astype(np.int32)
    singles = packed[:, :16]
    i, j = indices(16, 2).T
    words = np.column_stack([singles, singles[:, i] ^ singles[:, j]])
    target = words ^ packed[:, 16:17]
    offsets = 512 * np.arange(len(rows))[:, None]
    index = np.zeros(512 * len(rows), dtype=np.int32)
    keys = symbols()
    # Fold a string and its bitwise complement onto the same address.
    destinations = (offsets + np.minimum(words, 1023 - words)).ravel()
    np.maximum.at(index, destinations, np.tile(keys.astype(np.int32), len(rows)))
    match = index[offsets + np.minimum(target, 1023 - target)]
    ok = (match > 0) & ((match & keys) == 0)
    ok[:, :16] &= match[:, :16] & (match[:, :16] - 1) != 0
    unique, counts = np.unique((match | keys)[ok], return_counts=True)
    if np.any(unique >= 65536) or not np.isin(np.bitwise_count(unique), [3, 4]).all():
        raise ValueError("Invalid group in index")
    return unique[np.argsort(-counts, kind="stable")], int(ok.sum())


def augment(groups, hits):
    prior = np.r_[masks(groups[2]), masks(groups[3])]
    extras = hits[~np.isin(hits, prior)][:64]
    size = np.bitwise_count(extras.astype(np.uint32))
    return groups[:2] + [
        np.vstack([groups[k - 1], unpack(extras[size == k], k)]) for k in (3, 4)
    ]


@lru_cache(None)
def frontier(k, width):
    core = indices(width, k - 1)
    partial = np.repeat(core, 16 - width, axis=0)
    tail = np.tile(np.arange(width, 16), len(core))
    return np.vstack([indices(width, k), np.column_stack([partial, tail])])


def open_slot(order):
    return low() + [np.sort(order[frontier(k, k + 1)], axis=1) for k in (3, 4)]


@lru_cache(maxsize=100)
def layout(sizes):
    counts = np.repeat([2, 4, 8, 16], sizes)
    offsets = counts.cumsum() - counts
    prior = np.repeat([math.log(math.comb(16, k)) for k in range(1, 5)], sizes)
    return offsets, counts.sum(), prior


def fast_posterior(x, y, groups):
    """All orders share one packed table of addresses. No padding to order four."""
    sizes = tuple(map(len, groups))
    offset, ncell, prior = layout(sizes)
    codes = np.zeros((16, len(offset)), np.float32)
    start = 0
    for k, g in enumerate(groups, 1):
        codes[g, np.arange(start, start + len(g))[:, None]] = 1 << np.arange(k)
        start += len(g)
    addr = (x @ codes).astype(np.intp)
    addr += offset
    addr += y[:, None] * ncell
    neg, pos = np.bincount(addr.ravel(), minlength=2 * ncell).reshape(2, ncell)
    ll = np.add.reduceat(lookup(len(x))[neg, pos], offset) - prior
    w = np.exp(ll - ll.max())
    inclusion = (codes > 0) @ (w / w.sum())
    return torch.logit(torch.from_numpy(inclusion).float(), eps=1e-6)[None, :]


@lru_cache(None)
def mixed_pattern(k):
    partial = np.repeat(indices(k, k - 1), 8, axis=0)
    tail = np.tile(np.arange(8, 16), k)
    return np.vstack([indices(8, k), np.column_stack([partial, tail])])


def mixed(order):
    return low() + [np.sort(order[mixed_pattern(k)], axis=1) for k in (3, 4)]


class Packed:
    """CPU single-history equivalent of Scout. Parameters are copied once on load."""

    def __init__(self, model):
        self.weights = {
            k: p.detach().double().numpy().copy() for k, p in model.named_parameters()
        }

    def __call__(self, x, y):
        w = self.weights

        def linear(key, h):
            return h @ w[key + ".weight"].T + w[key + ".bias"]

        def norm(key, h):
            c = h - h.mean(-1, keepdims=True)
            return (
                c / np.sqrt((c * c).mean(-1, keepdims=True) + 1e-5) * w[key + ".weight"]
                + w[key + ".bias"]
            )

        def silu(h):
            return h / (1 + np.exp(-h))

        a = x.astype(float) * 2 - 1
        y = y.astype(float)
        d = x.shape[1]
        n = len(x) ** -0.5
        scaled = a * ((y - y.mean()) * 2 * n)[:, None]
        first = np.abs(scaled.sum(0))
        edge = np.abs(a.T @ scaled)
        np.fill_diagonal(edge, 0)
        u = np.broadcast_to(first[:, None], edge.shape)
        pair = np.stack((u, u.T, edge), -1).reshape(-1, 3)
        messages = linear("pair.2", silu(linear("pair.0", pair))).reshape(d, d, -1)
        stats = np.column_stack(
            [
                first,
                edge.max(1),
                np.full(d, n),
                np.full(d, abs(2 * y.mean() - 1)),
                messages.max(1),
                messages.mean(1),
            ]
        )
        h = linear("input", stats)
        z = norm("blocks.0.norm", h)
        joint = np.column_stack([z, np.broadcast_to(z.mean(0), z.shape)])
        g = linear("blocks.0.message", joint)
        h += linear("blocks.0.ff.2", silu(linear("blocks.0.ff.0", g)))
        return linear("out.1", norm("out.0", h))[:, 0].astype(np.float32)


def extend(x, y, order):
    """Use observed consistency to prioritize seven cores for a one-input extension."""
    groups = shortlist(order)
    triples = groups[2]
    address = (x[:, triples] @ np.array([1, 2, 4])).astype(np.intp)
    address += 8 * np.arange(len(triples))
    address += y[:, None] * (8 * len(triples))
    neg, pos = np.bincount(address.ravel(), minlength=16 * len(triples)).reshape(
        2, -1, 8
    )
    evidence = lookup(len(y))[neg, pos].sum(1)
    best = triples[np.argsort(-evidence, kind="stable")[:7]]
    more = np.column_stack([np.repeat(best, 8, axis=0), np.tile(order[8:], 7)])
    groups[3] = np.vstack([groups[3], np.sort(more, axis=1)])
    return groups
