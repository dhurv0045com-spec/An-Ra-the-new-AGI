"""A query-conditioned, causal byte-window memory. Width and query type are supplied."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .dia106 import CAP, CODES

MODES = ("LATEST", "FIRST", "REF2", "PLAN")


def encode(rows):
    n = max(len(e.history) for e in rows)
    if any(len(e.prompt.encode()) + 2 + max(map(len, e.choices)) > CAP for e in rows):
        raise ValueError("history too long, refusing to truncate")
    hist = torch.tensor([list(e.history.encode("ascii").ljust(n, b"\0")) for e in rows])
    query = torch.tensor([list(e.query.encode("ascii")) for e in rows])
    modes = torch.tensor([MODES.index(e.mode) for e in rows])
    return hist, query, modes


class TraceReader(nn.Module):
    """Learn a kernel on every trigram, then distribute read mass over possible last writes.

    The memory is a bounded append-only trace. No event offsets, equality table or
    gold keys are provided. At each candidate position the value can start at a
    learned relative byte offset. A learned tombstone competes with the last value.
    """

    def __init__(self, width=12, *, flexible=False, attention=False):
        super().__init__()
        self.attention = attention
        self.embed = nn.Embedding(128, width, padding_idx=0)
        self.project = nn.Linear(width, width, bias=False)
        self.offset = nn.Parameter(torch.zeros(4))
        self.sharp = nn.Parameter(torch.tensor(16.0))
        self.bias = nn.Parameter(torch.tensor(2.0))
        # Unfamiliar punctuation gets neutral read/write defaults. Context effects
        # start at zero and are learned only for bytes observed during training.
        self.before = nn.Embedding(128, 1)
        self.after = nn.Embedding(128, 4)
        nn.init.zeros_(self.before.weight)
        nn.init.zeros_(self.after.weight)
        self.special = nn.Embedding(128, width)
        self.decode = nn.Linear(width, 5)
        self.empty = nn.Parameter(torch.zeros(width))
        self.plan_head = nn.Sequential(
            nn.Linear(width * 4, 48), nn.SiLU(), nn.Linear(48, 4)
        )
        self.register_buffer("fields", torch.tensor([list(k.encode()) for k in CODES]))
        self.flexible = flexible
        if flexible:
            self.salience = nn.Embedding(128, 1)
            nn.init.zeros_(self.salience.weight)
            del self.offset

    def keys(self, ids):
        return F.normalize(self.project(self.embed(ids)), dim=-1)

    def windows(self, h):
        # Each window becomes visible only after all of its local bytes arrive.
        x = self.embed(F.pad(h, (1, 8)))
        n = h.shape[1]
        k = self.keys(F.pad(h, (0, 2))).unfold(1, 3, 1).transpose(-1, -2)
        after = F.pad(h, (0, 3))[:, 3:]
        before = F.pad(h[:, :-1], (1, 0))
        local = self.after(after) * 6
        gate = torch.cat(
            [local[..., :1] + 6 * self.before(before), local[..., 1:3] - 3], -1
        )
        if self.flexible:
            # Content-dependent read over offsets 1..5. No digit detector.
            ids = F.pad(h, (0, 8))[:, 4:]
            weights = (6 * self.salience(ids).squeeze(-1).unfold(1, 5, 1)).softmax(-1)
            v = (x[:, 5:].unfold(1, 5, 1) * weights.unsqueeze(2)).sum(-1)
        else:
            v = x[:, 4 : 4 + n + 3].unfold(1, 4, 1) @ self.offset.softmax(0)
        v = torch.lerp(v, self.special(after), (local[..., 3:] - 4).sigmoid())
        return k, v, gate

    def read(self, cache, q, first, ablation=""):
        k, v, gate, valid = cache
        per_byte = (k * q[:, None]).sum(-1)
        sim = (per_byte.mean(-1) + per_byte.amin(-1)) / 2
        if ablation == "no_address":
            sim = sim * 0 + 1
        strength = self.sharp * (sim - 1) + self.bias + gate[..., 0]
        if self.attention:
            # Matched single softmax over the same addresses with ALiBi-style recency.
            pos = torch.arange(k.shape[1], device=k.device)
            rel = torch.where(first[:, None], -pos, pos) * 0.04
            scores = (strength + rel).masked_fill(~valid, -1e6)
            w = scores.softmax(1) * valid
            return (w[:, :, None] * v).sum(1), w
        alpha = strength.sigmoid() * valid
        # A later restoration can cancel a deletion. Learn both signals from outcomes.
        undo = alpha * gate[..., 2].sigmoid()
        later = (undo.flip(1).cumsum(1).flip(1) - undo).clamp(0, 1)
        alpha = (alpha - undo) * (1 - gate[..., 1].sigmoid() * later)
        if ablation == "no_revision":
            w = alpha / alpha.sum(1, keepdim=True).clamp_min(1e-6)
            return (w[:, :, None] * v).sum(1), w
        alpha = torch.where(first[:, None], alpha.flip(1), alpha)
        survive = (1 - alpha).flip(1).cumprod(1).flip(1)
        w = alpha * F.pad(survive[:, 1:], (0, 1), value=1.0)
        w = torch.where(first[:, None], w.flip(1), w)
        return (w[:, :, None] * v).sum(1) + (1 - w.sum(1, keepdim=True)) * self.empty, w

    def forward(self, hist, query, mode, ablation="", *, return_trace=False):
        if hist.shape[1] < 4:
            hist = F.pad(hist, (0, 4 - hist.shape[1]))
        k, v, gate = self.windows(hist)
        valid = F.pad(hist[:, 3:].ne(0), (0, 3))
        return self.recall((k, v, gate, valid), query, mode, ablation, return_trace)

    def recall(self, cache, query, mode, ablation="", return_trace=False):
        k = cache[0]
        value, w = self.read(cache, self.keys(query), mode == 1, ablation)
        if (mode == 2).any():
            # LINK's referent is another three-byte name in the stream.
            ptr = torch.einsum("bt,btnd->bnd", w, F.pad(k, (0, 0, 0, 0, 0, 4))[:, 4:])
            hopped, _ = self.read(cache, F.normalize(ptr, dim=-1), mode == 1, ablation)
            value = torch.where((mode == 2)[:, None], hopped, value)
        logits = self.decode(value)
        if (mode == 3).any():
            idx = mode == 3
            fields = [
                self.read(
                    tuple(t[idx] for t in cache), key[None], mode[idx] == 1, ablation
                )[0]
                for key in self.keys(self.fields)
            ]
            logits[idx] = F.pad(
                self.plan_head(torch.cat(fields, -1)), (0, 1), value=-100.0
            )
        if return_trace:
            return logits, w
        return logits


class PersistentTrace:
    """Inference cache. Preserve sealed writes, refreshing only the trailing context."""

    def __init__(self, reader):
        self.reader = reader
        self.cache = None
        self.tail = b""
        self.length = 0

    @torch.no_grad()
    def append(self, raw):
        data = raw.encode("ascii")
        if self.length + len(data) > CAP:
            raise ValueError("trace capacity exceeded")
        if not data:
            return
        block = self.tail + data
        ids = torch.tensor([list(block)])
        k, v, g = self.reader.windows(ids)
        mask = torch.arange(len(block))[None] + 3 < len(block)
        start = max(0, self.length - 8)
        offset = start - (self.length - len(self.tail))
        new = tuple(t[:, offset:] for t in (k, v, g, mask))
        if self.cache is not None:
            new = tuple(
                torch.cat((old[:, :start], cur), 1) for old, cur in zip(self.cache, new)
            )
        self.cache = new
        self.tail = block[-9:]
        self.length += len(data)

    @torch.no_grad()
    def query(self, name, mode="LATEST", ablation=""):
        if self.cache is None or len(name) != 3:
            raise ValueError("need a history and a three-byte query")
        q = torch.tensor([list(name.encode("ascii"))])
        return self.reader.recall(
            self.cache, q, torch.tensor([MODES.index(mode)]), ablation
        )[0]


def paired_loss(logits, gold, weight):
    ce = F.cross_entropy(logits, gold)
    if not weight:
        return ce
    a, b = logits[::2], logits[1::2]
    u, v = gold[::2, None], gold[1::2, None]
    # Cross-example log-odds contrast. Stable edits penalize distribution drift.
    delta = a - b
    odds = delta.gather(1, u) - delta.gather(1, v)
    stable = (a.softmax(-1) - b.softmax(-1)).square().sum(1, keepdim=True)
    return ce + weight * torch.where(u == v, stable, F.softplus(2 - odds)).mean()
