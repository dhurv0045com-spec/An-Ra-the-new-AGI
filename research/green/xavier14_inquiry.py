"""Bounded experimental design over simple finite input/output laws.

A task supplies an input domain and a measurement callback. No reference formula or
test outputs enter identification. The candidate library is an explicit prior.
"""

from dataclasses import dataclass, field

import torch


def candidates(n, device):
    if type(n) is not int or not 5 <= n <= 19:
        raise ValueError("domain must be an integer between 5 and 19")
    x = torch.arange(n, device=device)
    a, b, c = torch.cartesian_prod(x, x, x).T[:, :, None]
    curves = (a * x * x + b * x + c) % n
    steps = torch.where(x < a, b, c)
    return torch.cat([curves, steps]).unique(dim=0)


@dataclass
class Inquiry:
    capacity: int = 16
    laws: dict = field(default_factory=dict)

    def predict(self, key, x):
        if key not in self.laws:
            return None
        row = self.laws[key]
        if not 0 <= x < len(row):
            raise ValueError("outside domain")
        return row[x]

    def discover(self, key, n, observe, *, budget=7, errors=1, device="cpu"):
        if errors not in (0, 1) or budget < 1:
            raise ValueError("unsupported evidence budget")
        if key not in self.laws and len(self.laws) >= self.capacity:
            return {"status": "full", "observations": []}
        if key in self.laws and len(self.laws[key]) != n:
            raise ValueError("use a new context for a changed domain")
        laws = candidates(n, device)
        misses = torch.zeros(len(laws), device=device, dtype=torch.long)
        trace = []
        used = set()
        for _ in range(min(n, budget)):
            # Prefer inputs on which plausible explanations disagree most.
            counts = F_onehot_counts(laws, n)
            disagreement = 1 - (counts.float() / len(laws)).square().sum(-1)
            if used:
                disagreement[list(used)] = -1
            x = int(disagreement.argmax())
            used.add(x)
            y = observe(x)
            if type(y) is not int or not 0 <= y < n:
                raise ValueError("invalid observation")
            trace.append([x, y])
            misses = misses + (laws[:, x] != y)
            keep = misses <= errors
            laws, misses = laws[keep], misses[keep]
            if not len(laws):
                break
            # Reserve a disjoint verification input before committing a unique law.
            if len(laws) == 1 and len(trace) < budget and len(used) < n:
                check = next(i for i in range(n) if i not in used)
                value = observe(check)
                if type(value) is not int or not 0 <= value < n:
                    raise ValueError("invalid observation")
                trace.append([check, value])
                if value != int(laws[0, check]):
                    return {"status": "verification_failed", "observations": trace}
                row = tuple(laws[0].tolist())
                if key in self.laws and self.laws[key] != row:
                    return {"status": "conflict", "observations": trace}
                self.laws[key] = row
                return {"status": "verified", "observations": trace}
        return {
            "status": "ambiguous" if len(laws) else "unsupported",
            "observations": trace,
        }


def F_onehot_counts(laws, n):
    counts = torch.zeros(n, n, dtype=torch.long, device=laws.device)
    return counts.scatter_add_(1, laws.T, torch.ones_like(laws.T))
