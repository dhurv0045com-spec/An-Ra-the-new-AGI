"""Compact CPU research encoders. Only public example matrices cross this boundary."""

from functools import lru_cache
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F
from experiments.nova.model import Nova


@lru_cache(maxsize=16)
@torch.inference_mode(
    False
)  # Cached indices must remain valid for autograd after evaluation.
def groups(d, order):
    """Unordered views and their incidence lists. No task-dependent caching."""
    if not 1 <= d <= 16 or not 1 <= order <= min(d, 4):
        raise ValueError("Prism supports 1–16 columns and views up to four inputs")
    items = list(combinations(range(d), order))
    membership = torch.zeros(len(items), d)
    membership.scatter_(1, torch.tensor(items), 1.0)
    links = torch.stack([torch.where(col > 0)[0] for col in membership.T])
    return membership.T.contiguous(), links


def contrasts(x, y, order):
    """Sum centered signs at each count. Exactly equivalent to embedding before pooling."""
    b, n, d = x.shape
    membership, links = groups(d, order)
    count = (x @ membership).transpose(1, 2).long()
    signed = 2 * (y - y.mean(1, keepdim=True))
    hist = x.new_zeros(b, count.size(1), order + 1)
    hist.scatter_add_(2, count, signed[:, None].expand_as(count))
    return hist / n, links


class Prism(Nova):
    """Learn a shared bank of row contrasts, then let views vote for their members."""

    def __init__(self, variant="prism"):
        super().__init__(24, 2)
        self.variant = variant
        if variant == "w4":
            self.register_buffer(
                "filters", torch.tensor([[1.0], [-1.0], [1.0], [-1.0], [1.0]])
            )
        elif variant in ("prism", "frozen"):
            initial = torch.randn(5, 6)
            if variant == "prism":
                self.filters = nn.Parameter(initial)
            else:
                self.register_buffer("filters", initial)
        else:
            raise ValueError(variant)
        self.input = nn.Linear(4 * self.filters.size(1) + 3, 24)

    def encode(self, x, y):
        b, n, d = x.shape
        if x.device.type != "cpu" or n == 0 or d < 1 or d > 16:
            raise ValueError("Prism requires nonempty CPU observations up to width 16")
        parts = []
        for k in range(1, 5):
            if k > d:
                parts.append(x.new_zeros(b, d, self.filters.size(1)))
                continue
            hist, links = contrasts(x, y, k)
            weights = self.filters[: k + 1]
            # Centering cancels against the zero-sum histogram. Normalize filter scale.
            weights = (
                F.normalize(weights - weights.mean(0), dim=0, eps=1e-4) * (k + 1) ** 0.5
            )
            act = (hist @ weights).abs()
            parts.append(act[:, links].amax(2))
        bias = (2 * y.mean(1) - 1).abs()[:, None, None].expand(b, d, 1)
        return torch.cat(
            [
                *parts,
                bias,
                torch.full_like(bias, n**-0.5),
                torch.full_like(bias, d**-0.5),
            ],
            2,
        )

    def forward(self, x, y=None):
        if y is None:
            y = (x & 1).float()
            x = ((x[..., None] >> torch.arange(1, 8)) & 1).float()
        h = self.input(self.encode(x.float(), y.float()))
        for layer in self.blocks:
            h = layer(h)
        return self.out(h).squeeze(-1)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def addresses(d, order):
    membership, links = groups(d, order)
    index = membership * (2.0 ** (membership.cumsum(0) - 1))
    return index, links


class Cells(Prism):
    """Pool a learned score over occupied input patterns before comparing candidate views."""

    def __init__(self, variant="cells"):
        super().__init__("w4")
        if variant not in ("cells", "lattice", "mirror", "mirror4", "static4"):
            raise ValueError(variant)
        self.variant = variant
        self.cell = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 2))
        self.input = nn.Linear(
            19 + (4 if variant in ("lattice", "mirror4", "static4") else 0), 24
        )

        if variant == "static4":
            del self.cell

    def dictionary(self, n):
        # Evaluate the learned cell map once per possible pair of label counts.
        counts = torch.arange(n + 1, dtype=torch.float32)
        total = counts[:, None].expand(-1, n + 1)
        minority = counts[None, :].expand(n + 1, -1)
        if self.variant == "static4":
            gap = 1 - 2 * minority / total.clamp_min(1)
            return (
                torch.stack([gap, gap.square()], -1) * total[..., None] / n
            ).flatten(0, 1)
        features = torch.stack(
            [total.log1p(), minority.log1p(), minority / (total + 1)], -1
        )
        return (self.cell(features) * total[..., None] / n).flatten(0, 1)

    def encode(self, x, y):
        b, n, d = x.shape
        if x.device.type != "cpu" or not 1 <= n <= 128 or not 1 <= d <= 16:
            raise ValueError(
                "Cells requires CPU histories with 1–128 rows and 1–16 columns"
            )
        dictionary = self.dictionary(n)
        parts = []
        for k in range(1, 5):
            if k > d:
                parts.append(x.new_zeros(b, d, 4))
                continue
            index, links = addresses(d, k)
            addr = (x @ index).transpose(1, 2).long()
            size = (b, addr.size(1), 2**k)
            total = x.new_zeros(size).scatter_add_(
                2, addr, torch.ones_like(addr, dtype=x.dtype)
            )
            pos = x.new_zeros(size).scatter_add_(2, addr, y[:, None].expand_as(addr))
            code = (total * (n + 1) + torch.minimum(pos, total - pos)).long()
            view = dictionary[code].sum(2)
            incident = view[:, links]
            parts.extend(
                [
                    incident.amax(2),
                    incident.mean(2)
                    if self.variant in ("cells", "lattice")
                    else incident.amin(2),
                ]
            )
        if self.variant in ("lattice", "mirror4", "static4"):
            parts.append(super().encode(x, y))
        else:
            bias = (2 * y.mean(1) - 1).abs()[:, None, None].expand(b, d, 1)
            parts.extend(
                [bias, torch.full_like(bias, n**-0.5), torch.full_like(bias, d**-0.5)]
            )
        return torch.cat(parts, 2)
