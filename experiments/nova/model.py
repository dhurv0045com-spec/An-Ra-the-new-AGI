"""Nova. Equivariant neural support induction with a differentiable predictive readout."""

import copy

import torch
from torch import nn
from torch.nn import functional as F

PRESETS = {"micro": (24, 2), "small": (48, 3), "20m": (496, 10), "50m": (624, 16)}


def evidence(x, y):
    """x [B,N,D] and y [B,N]. Each variable is a token. No names or output keys."""
    a = x.float() * 2 - 1
    b = y.float() * 2 - 1
    n, d = a.shape[1:]
    target = b - b.mean(1, keepdim=True)
    center = a - a.mean(1, keepdim=True)
    first = (target.unsqueeze(-1) * center).mean(1).abs()
    pair = (center.transpose(1, 2) @ (center * target.unsqueeze(-1))).abs() / n
    corr = (center.transpose(1, 2) @ center).abs() / n
    eye = torch.eye(d, device=x.device, dtype=torch.bool)
    pair = pair.masked_fill(eye, 0)
    corr = corr.masked_fill(eye, 0)

    def stat(z):
        return z.expand_as(first)

    top = pair.amax(2)
    return torch.stack(
        [
            first,
            first * n**0.5,
            top,
            top * n**0.5,
            pair.mean(2),
            pair.std(2, unbiased=False),
            corr.amax(2),
            corr.mean(2),
            a.mean(1).abs(),
            stat(b.mean(1, keepdim=True).abs()),
            stat(first.amax(1, keepdim=True)),
            stat(top.amax(1, keepdim=True)),
            torch.full_like(first, n**-0.5),
            torch.full_like(first, d**-0.5),
        ],
        -1,
    )


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.message = nn.Linear(2 * w, w)
        self.ff = nn.Sequential(nn.Linear(w, 3 * w), nn.SiLU(), nn.Linear(3 * w, w))

    def forward(self, h):
        z = self.norm(h)
        g = z.mean(1, keepdim=True).expand_as(z)
        return h + self.ff(self.message(torch.cat((z, g), -1)))


class Twin(nn.Module):
    """The two equal, independent branches have opposite gradients at birth."""

    def __init__(self, w):
        super().__init__()
        self.left = nn.Sequential(
            nn.LayerNorm(2 * w),
            nn.Linear(2 * w, w),
            nn.SiLU(),
            nn.Linear(w, w),
            nn.SiLU(),
            nn.Linear(w, w),
        )
        self.right = copy.deepcopy(self.left)

    def forward(self, h):
        u = torch.cat((h, h.mean(1, keepdim=True).expand_as(h)), -1)
        return h + (self.left(u) - self.right(u))


class Nova(nn.Module):
    def __init__(self, width=24, depth=2, interactions=False, twins=0):
        super().__init__()
        self.width = width
        self.input = nn.Linear(14, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.twins = nn.ModuleList(Twin(width) for _ in range(twins))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

        self.interaction = nn.Linear(4, width, bias=False) if interactions else None

    def forward(self, x, y=None):
        if y is None:
            # Numeric adapter encodes one binary target and seven observations per byte.
            y = (x & 1).float()
            x = ((x[..., None] >> torch.arange(1, 8, device=x.device)) & 1).float()
        h = self.input(evidence(x, y))
        if self.interaction is not None:
            h = h + self.interaction(third_order(x, y))
        for layer in self.blocks:
            h = layer(h)
        for layer in self.twins:
            h = layer(h)
        return self.out(h).squeeze(-1)

    def extend(self, layers=0, interactions=False):
        child = self.grow(layers) if layers else copy.deepcopy(self)
        if interactions and child.interaction is None:
            child.interaction = nn.Linear(4, self.width, bias=False).to(
                self.input.weight
            )
            nn.init.zeros_(child.interaction.weight)
        return child

    def grow(self, layers=1):
        """Exact function-preserving depth expansion. Construct a new optimizer after growth."""
        if layers < 1:
            raise ValueError("add positive depth")
        result = copy.deepcopy(self)
        for _ in range(layers):
            result.twins.append(Twin(self.width).to(self.input.weight))
        return result

    @staticmethod
    def predict(x, y, query, logits):
        # Expected Hamming distance in the inferred subspace.
        w = logits.sigmoid()
        score = ((2 * query.float() - 1) * w[:, None]) @ (2 * x.float() - 1).transpose(
            1, 2
        )
        return (torch.softmax(2.5 * score, -1) @ y.float().unsqueeze(-1)).squeeze(-1)

    def stream(self, x, y):
        # Predict the next row before observing its answer.
        return torch.cat(
            [
                self.predict(
                    x[:, :i], y[:, :i], x[:, i : i + 1], self(x[:, :i], y[:, :i])
                )
                for i in range(1, x.size(1))
            ],
            1,
        )


def third_order(x, y):
    """Summarize third-order Walsh moments without materializing any rule library."""
    z = 2 * x.float() - 1
    b, n, d = z.shape
    product = (z[:, :, :, None] * z[:, :, None, :]).flatten(2)
    moments = ((z * (2 * y.float() - 1).unsqueeze(-1)).transpose(1, 2) @ product).view(
        b, d, d, d
    ).abs() / n
    axis = torch.arange(d, device=x.device)
    neq = axis[:, None] != axis
    eligible = neq[:, :, None] & neq[:, None, :] & neq[None, :, :]
    flat = moments.masked_fill(~eligible, 0).flatten(2)
    top = flat.amax(2)
    return torch.stack(
        [top, top * n**0.5, flat.mean(2), flat.std(2, unbiased=False)], -1
    )


def batch(seed, step, size=32, device="cpu", enriched=False):
    """Train-only, stateless. Inject the exact support solely into the auxiliary loss."""
    g = torch.Generator(device=device).manual_seed(seed * 100000 + step)
    d = (6, 8, 10)[step % 3]
    n = (24, 48, 64, 32)[step % 4]

    def rand(*shape):
        return torch.rand(*shape, generator=g, device=device)

    ids = rand(size, d).argsort(1)[:, :4]
    mode = (rand(size) * (7 if enriched else 6)).long()
    x = rand(size, n + 12, d) > 0.5
    invert = rand(size, 1, 4) > 0.5

    def rule(bits):
        a, b, c, e = (bits ^ invert).unbind(-1)
        return (
            torch.stack(
                (
                    a,
                    a & b,
                    a | b,
                    a ^ b,
                    torch.where(a, b, c),
                    (a & b) | (c & e),
                    (a & b) | (a & c) | (b & c),
                ),
                2,
            )
            .gather(2, mode[:, None, None].expand(-1, bits.size(1), 1))
            .squeeze(2)
        )

    y = rule(x.gather(-1, ids[:, None].expand(-1, n + 12, -1)))
    arity = torch.tensor([1, 2, 2, 2, 3, 4, 3], device=device)[mode]
    active = torch.zeros(size, d, device=device).scatter_(
        1, ids, (torch.arange(4, device=device) < arity[:, None]).float()
    )
    noisy = y[:, :n] ^ (rand(size, n) < rand(size, 1) * 0.18)
    return x[:, :n].float(), noisy.float(), x[:, n:].float(), y[:, n:].float(), active


def loss(model, data):
    x, y, q, t, active = data
    logits = model(x, y)
    p = model.predict(x, y, q, logits)
    return F.binary_cross_entropy_with_logits(logits, active) + F.binary_cross_entropy(
        p * 0.98 + 0.01, t
    )
