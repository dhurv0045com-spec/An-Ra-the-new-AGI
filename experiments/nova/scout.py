"""Select columns for higher-order investigation using unary and pair evidence only."""

import torch
from torch import nn
from torch.nn import functional as F
from experiments.nova.model import Nova


def evidence2(x, y):
    """Signed binary correlations with label imbalance removed."""
    a = x * 2 - 1
    target = (y - y.mean(1, keepdim=True)) * 2
    scaled = a * target.unsqueeze(2) / x.shape[1] ** 0.5
    unary = scaled.sum(1).abs()
    edges = (a.transpose(1, 2) @ scaled).abs()
    mask = torch.eye(x.size(2), dtype=torch.bool, device=x.device)
    return unary, edges.masked_fill(mask, 0)


class Scout(Nova):
    """A message from j to i depends on both endpoints and their interaction."""

    def __init__(self):
        super().__init__(width=24, depth=1)
        self.pair = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 6))
        self.input = nn.Linear(16, 24)

    def forward(self, x, y=None):
        if y is None:
            y = (x & 1).float()
            x = ((x[..., None] >> torch.arange(1, 8, device=x.device)) & 1).float()
        first, edge = evidence2(x.to(self.input.weight), y.to(self.input.weight))
        a = first.unsqueeze(-1).expand_as(edge)
        messages = self.pair(torch.stack([a, a.transpose(1, 2), edge], -1))
        n, d = x.shape[1:]
        stats = torch.stack(
            [
                first,
                edge.amax(2),
                torch.full_like(first, n**-0.5),
                (2 * y.float().mean(1, keepdim=True) - 1).abs().expand_as(first),
            ],
            -1,
        )
        h = self.input(torch.cat([stats, messages.amax(2), messages.mean(2)], -1))
        for layer in self.blocks:
            h = layer(h)
        return self.out(h).squeeze(-1).float()


def exclusion(logits, active):
    """Smooth penalty at the boundary of the shortlist. Training labels only."""
    size = logits.shape[1] // 2
    k = active.sum(1).long()
    # Include at least k columns on narrow training worlds.
    rank = (size - k).clamp_min(0)
    weakest = logits.masked_fill(active == 0, torch.inf).amin(1)
    others = logits.masked_fill(active != 0, -torch.inf).sort(descending=True).values
    cutoff = others.gather(1, rank[:, None]).squeeze(1)
    return F.softplus(cutoff - weakest).mean()
