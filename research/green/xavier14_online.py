"""Bounded task-local learning. Only observed input/output pairs supervise the new network."""

import torch
from torch import nn
from torch.nn import functional as F


class Predictor(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.register_buffer("center", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.net = nn.Sequential(
            nn.Linear(inputs, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, outputs),
        )

    def forward(self, x):
        return self.net((x - self.center) / self.scale)


class Online(nn.Module):
    """Named tasks with independent parameters and disjoint validation observations."""

    capacity = 8

    def __init__(self):
        super().__init__()
        self.bank = nn.ModuleDict()
        self.register_buffer("anchor", torch.empty(0), persistent=False)

    def restore(self, state):
        dims = {k.split(".")[2] for k in state if k.startswith("online.bank.")}
        if len(dims) > self.capacity:
            raise ValueError("too many tasks")
        for key in sorted(dims):
            p = "online.bank." + key + "."
            self.bank[key] = Predictor(
                state[p + "center"].numel(), state[p + "net.4.bias"].numel()
            ).requires_grad_(False)

    @torch.no_grad()
    def predict(self, key, x):
        if key not in self.bank:
            return None
        out = self.bank[key](x.to(self.anchor))
        return out.argmax(-1) if out.shape[-1] > 1 else out.squeeze(-1)

    def discover(
        self, key, pool, observe, *, classes=1, budget=160, seed=14, active=True
    ):
        """observe accepts a batch of point vectors and returns one label per row."""
        if key in self.bank:
            return {"status": "protected", "queries": 0}
        if len(self.bank) >= self.capacity:
            return {"status": "full", "queries": 0}
        if not key.isidentifier() or hasattr(self.bank, key) or len(key) > 64:
            raise ValueError("invalid key")
        dev = self.anchor.device
        x = pool.detach().to(self.anchor)
        if (
            x.ndim != 2
            or not 1 <= x.size(1) <= 32
            or not 1 <= classes <= 64
            or not torch.isfinite(x).all()
        ):
            raise ValueError("invalid pool or output size")
        x = x.unique(dim=0)
        if not 40 <= budget <= len(x):
            raise ValueError("insufficient distinct observations")
        perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).to(
            dev
        )
        hold = budget // 4
        valid = perm[:hold]
        avail = perm[hold:]

        def measure(idx):
            y = torch.as_tensor(observe(x[idx].clone()), device=dev).detach()
            if y.shape != (len(idx),) or not torch.isfinite(y).all():
                raise ValueError("invalid measurements")
            if classes > 1:
                if not ((y == y.long()) & (y >= 0) & (y < classes)).all():
                    raise ValueError("invalid class")
                return y.long()
            return y.float()

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            models = nn.ModuleList(Predictor(x.size(1), classes) for _ in range(3)).to(
                dev
            )
        for m in models:
            m.center.copy_(x.mean(0))
            m.scale.copy_(x.std(0).clamp_min(1e-5))
        opt = torch.optim.AdamW(models.parameters(), lr=0.008, weight_decay=0.001)
        count = (budget - hold) // 2
        idx, avail = avail[:count], avail[count:]
        gold = measure(idx)
        for phase in range(3):
            for _ in range(100):
                opt.zero_grad(set_to_none=True)
                z = torch.stack([m(x[idx]) for m in models])
                if classes > 1:
                    loss = F.cross_entropy(z.flatten(0, 1), gold.repeat(3))
                else:
                    loss = F.smooth_l1_loss(z.squeeze(-1), gold.expand(3, -1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    models.parameters(), 5, error_if_nonfinite=True
                )
                opt.step()
            if phase == 2:
                break
            with torch.no_grad():
                n = (budget - hold - len(idx)) // (2 - phase)
                if active:
                    z = torch.stack([m(x[avail]) for m in models])
                    uncertainty = (z.softmax(-1) if classes > 1 else z).var(0).mean(1)
                    avail = avail[uncertainty.argsort(descending=True)]
                new, avail = avail[:n], avail[n:]
                idx = torch.cat((idx, new))
                gold = torch.cat((gold, measure(new)))
        # Pick a representative using training disagreement only. Validation is single-use.
        with torch.no_grad():
            fit = torch.stack([m(x[idx]) for m in models])
            winner = int((fit - fit.mean(0)).square().mean((1, 2)).argmin())
            chosen = models[winner].eval()
            y = measure(valid)
            pred = chosen(x[valid])
            if classes > 1:
                metric = "accuracy"
                score = float((pred.argmax(-1) == y).float().mean())
                baseline = float((gold.mode().values == y).float().mean())
                accept = score >= 0.8 and score > baseline + 0.1
            else:
                metric = "relative_mse"
                baseline = float((y - gold.mean()).square().mean())
                score = float((pred[:, 0] - y).square().mean()) / max(1e-8, baseline)
                accept = baseline > 1e-6 and score < 0.15
        if accept:
            self.bank[key] = chosen.requires_grad_(False)
        return {
            "status": "accepted" if accept else "rejected",
            "queries": budget,
            "validation": hold,
            "metric": metric,
            "score": score,
            "baseline_accuracy_or_mse": baseline,
        }
