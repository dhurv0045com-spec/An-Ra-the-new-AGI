"""Vectorized DIA-71 inference. Each example has its own retrieval table."""

from functools import lru_cache
import math
import numpy as np
import torch
from experiments.nova.model import Nova
from experiments.nova.routes import indices, lookup, slices, symbols, exhaustive, masks


def probe_batch(x, y):
    b, n, d = x.shape
    rows = slices(n)
    data = np.concatenate((x, y[..., None]), axis=2)
    packed = (1 << np.arange(10)) @ data[:, rows].astype(np.int32)
    i, j = indices(d, 2).T
    a = packed[:, :, :d]
    words = np.concatenate([a, a[:, :, i] ^ a[:, :, j]], axis=2)
    target = words ^ packed[:, :, d:]
    offsets = 512 * np.arange(10 * b).reshape(b, 10, 1)
    index = np.zeros(512 * 10 * b, np.int32)
    keys = symbols().astype(np.int32)
    dest = offsets + np.minimum(words, 1023 - words)
    np.maximum.at(index, dest.ravel(), np.tile(keys, b * 10))
    found = index[offsets + np.minimum(target, 1023 - target)]
    ok = (found > 0) & ((found & keys) == 0)
    ok[:, :, :16] &= (found[:, :, :16] & (found[:, :, :16] - 1)) != 0
    # Collapse duplicates within each world only, then sort by count and mask.
    tags = (found | keys) + 65536 * np.arange(b)[:, None, None]
    flat, count = np.unique(tags[ok], return_counts=True)
    p = np.lexsort((flat, -count, flat >> 16))
    return flat[p]


def select_batch(x, y, order):
    b = len(x)
    selected = 1 << order[:, :8]
    core = np.column_stack(
        [
            np.broadcast_to(symbols(), (b, 136)),
            *(selected[:, indices(8, k)].sum(2) for k in (3, 4)),
        ]
    )
    hits = probe_batch(x, y)
    # Tag before set difference so another history cannot veto a group.
    extras = hits[
        ~np.isin(
            hits,
            (core + 65536 * np.arange(b)[:, None]).ravel(),
            assume_unique=True,
            kind="sort",
        )
    ]
    owner = extras >> 16
    counts = np.bincount(owner, minlength=b)
    rank = np.arange(len(owner)) - (counts.cumsum() - counts)[owner]
    include = rank < 64
    tail = np.zeros((b, 64), dtype=core.dtype)
    tail[owner[include], rank[include]] = extras[include] & 65535
    return np.column_stack([core, tail])


def prepare(keys):
    bits = ((keys[:, :, None] >> np.arange(16)) & 1).astype(np.int32)
    k = bits.sum(2)
    # Empty padding carries no evidence or posterior mass.
    prior = np.array([np.inf] + [math.log(math.comb(16, i)) for i in range(1, 5)])[k]
    codes = (bits << (bits.cumsum(2, dtype=np.int32) - bits)).transpose(0, 2, 1)
    sizes = 1 << k
    offsets = sizes.cumsum(1) - sizes
    return codes.astype(np.float32), offsets, prior, sizes.sum(1)


@lru_cache(None)
def dense_tables():
    groups = np.concatenate([masks(i) for i in exhaustive()])[None]
    return prepare(groups)


def posterior_batch(x, y, tables):
    codes, offsets, prior, width = tables
    width = np.broadcast_to(width, (len(x),))
    end = width.cumsum()
    cells = end[-1]
    offset = offsets + (end - width)[:, None]
    addr = (x @ codes).astype(np.intp)
    addr += offset[:, None]
    addr += y[:, :, None] * cells
    neg, pos = np.bincount(addr.ravel(), minlength=2 * cells).reshape(2, cells)
    scores = (
        np.add.reduceat(lookup(x.shape[1])[neg, pos], offset.ravel()).reshape(
            offset.shape
        )
        - prior
    )
    w = np.exp(scores - scores.max(1, keepdims=True))
    inc = (codes > 0) @ (w / w.sum(1, keepdims=True))[:, :, None]
    return torch.logit(torch.from_numpy(inc[:, :, 0]).float(), eps=1e-6)


@torch.no_grad()
def predict_batch(a, b, c, model):
    if (
        a.shape != (len(a), 48, 16)
        or b.shape != a.shape[:2]
        or c.size(-1) != 16
        or len(c) != len(a)
    ):
        raise ValueError(
            "Expected batches with 48 observations of width 16 and aligned queries"
        )
    x, y = a.numpy(), b.long().numpy()
    if model is None:
        keys = None
        tables = dense_tables()
    else:
        order = model(a, b).argsort(dim=1, descending=True, stable=True).numpy()
        keys = select_batch(x, y, order)
        tables = prepare(keys)
    z = posterior_batch(x, y, tables)
    return Nova.predict(a, b, c, z), keys
