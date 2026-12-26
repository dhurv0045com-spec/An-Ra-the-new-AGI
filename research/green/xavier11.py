"""Xavier 11: sequential experiment design and observation-only backbone training."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .xavier7_core import Xavier7Config
from .xavier9 import Xavier9Core
from .xavier10 import Xavier10


class Forecaster(nn.Module):
    """Adapt a private copy of the pretrained transformer to forecast four readings."""

    def __init__(self, core):
        super().__init__()
        self.encoder = deepcopy(core)
        self.encoder.head = nn.Identity()
        self.readout = nn.Linear(4 * core.cfg.d_model, 4)
        nn.init.normal_(self.readout.weight, std=0.002)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        return self.readout(self.encoder(x))

    @torch.no_grad()
    def numeric(self, prompts):
        x = torch.tensor(
            [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts],
            device=self.readout.weight.device,
        )
        return self(x).argmax(1).tolist()


def load_forecaster(checkpoint_path, device, io_contract):
    data = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    cfg = Xavier7Config(**data["cfg"])
    width = data["weights"]["encoder.context.0.weight"].shape[0]
    net = Forecaster(
        Xavier9Core(
            cfg,
            context_net=nn.Sequential(
                nn.Linear(16, width), nn.Tanh(), nn.Linear(width, 12)
            ),
        )
    )
    net.load_state_dict(data["weights"])
    net.to(device).eval()
    return {"module": net, "predict_numeric_fn": net.numeric}


def controls(n, width, g):
    if width not in range(1, 17):
        raise ValueError("expected 1..16 enabled controls")
    out = torch.zeros(n, 16)
    out[:, :width] = (torch.randn(n, width, generator=g) * 0.48).clamp(-1, 1)
    return out


class Laboratory:
    LIMIT = 8

    def __init__(self, core, seed=12001):
        self.model = Forecaster(core).to(core.place.device).eval()
        self.rng = torch.Generator().manual_seed(seed)
        self.history = []
        self.frozen = {}
        self.width = 0

    def design(self, candidates, mode="active"):
        """Rank by ridge predictive variance and measured response sensitivity."""
        if mode == "random" or not self.history:
            return candidates[0]
        x = torch.cat([r[0] for r in self.history])
        y = torch.cat([r[1] for r in self.history])
        if mode == "interaction":
            # Opposite settings separate the odd and even terms. Estimate
            # integrated variance reduction over the proposed settings.
            width = int(candidates.ne(0).any(0).sum())
            z = self.features(x[:, :width], 2)
            u = self.features(candidates[:, :width], 2)
            score = 0
            for part in (slice(None, width), slice(width, None)):
                t = z[:, part]
                q = u[:, part]
                prior = t.T @ t + 0.5 * torch.eye(t.shape[1])
                inv_q = torch.linalg.solve(prior, q.T)
                decrease = (q @ inv_q).square().mean(0) / (0.5 + (q.T * inv_q).sum(0))
                score = score + decrease
            return candidates[score.argmax()]
        cov = x.T @ x + 0.5 * torch.eye(16)
        pred = torch.linalg.solve(cov, x.T @ y)
        novelty = (torch.linalg.solve(cov, candidates.T).T * candidates).sum(1)
        sensitivity = (candidates @ pred).square().mean(1)
        # Avoid using all trials at the highest amplitudes.
        score = novelty / (1 + candidates.square().sum(1)) * (1 + 0.3 * sensitivity)
        # Match the radial distribution of random probes, optimizing direction.
        energy = candidates.square().sum(1)
        close = (
            (energy - energy[0]).abs().topk(min(12, len(energy)), largest=False).indices
        )
        return candidates[close[score[close].argmax()]]

    @torch.no_grad()
    def collect(self, observe, width, mode="active"):
        """Only send selected settings to the instrument. Never inspect alternatives."""
        if mode not in (
            "active",
            "random",
            "interaction",
            "matched_interaction",
            "matched_active",
        ):
            raise ValueError("unknown design policy")
        if type(width) != int or not self.width <= width <= 16 or width < 1:
            raise ValueError("enabled controls must stay fixed or expand")
        if len(self.history) >= self.LIMIT:
            raise ValueError("experiment memory full")
        xs, ys = [], []
        # Update the design within each wave. Do not retain incomplete transactions.
        saved = self.rng.get_state()
        start = len(self.history)
        try:
            for _ in range(64):
                candidates = controls(32, width, self.rng)
                if mode.startswith("matched_"):
                    # Permute magnitudes while preserving the random arm's exact intervention energy.
                    ranks = candidates[:, :width].abs().argsort(1)
                    ranks[0] = torch.arange(width)
                    candidates[:, :width] = (
                        candidates[0, :width].abs()[ranks]
                        * candidates[:, :width].sign()
                    )
                selected = self.design(candidates, mode.removeprefix("matched_"))
                x = torch.stack((selected, -selected))
                y = self._read(observe, x)
                xs.append(x)
                ys.append(y)
                self.history.append((x, y))
            audit = controls(48, width, self.rng)
            check = self._read(observe, audit)
        except Exception:
            self.rng.set_state(saved)
            raise
        finally:
            del self.history[start:]
        if self.width and width > self.width:
            self._seal_width()
        self.width = width
        self.history.append((torch.cat(xs), torch.cat(ys), audit, check))

    def _seal_width(self):
        self.frozen[self.width] = deepcopy(self.model).eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, x):
        """Use the earliest applicable domain. Inactive channels are exactly zero."""
        if x.ndim != 2 or x.shape[1] != 16 or not torch.isfinite(x).all():
            raise ValueError("expected finite settings [N,16]")
        x = x.to(self.model.readout.weight)
        result = x.new_empty(len(x), 4)
        pending = torch.ones(len(x), device=x.device, dtype=torch.bool)
        for width, net in self.frozen.items():
            take = pending & (x[:, width:] == 0).all(1)
            if take.any():
                result[take] = net(x[take])
                pending[take] = False
        if pending.any():
            result[pending] = self.model(x[pending])
        return result

    @staticmethod
    def features(x, degree):
        if degree == 1:
            return x
        i, j = torch.triu_indices(x.shape[1], x.shape[1], device=x.device)
        return torch.cat((x, x[:, i] * x[:, j]), 1)

    @torch.no_grad()
    def forecast(self, settings):
        """Choose a predictor by noisy validation alone, with no new observations."""
        output = self.predict(settings)
        x = settings.to(output)
        decisions = []
        if not self.history:
            return output, decisions
        if x[:, self.width :].count_nonzero():
            raise ValueError("settings outside the enabled controls")
        prev = 0
        for width in [*self.frozen, self.width]:
            # Replay only data available in this domain or an earlier one.
            rows = [r for r in self.history if not r[0][:, width:].count_nonzero()]
            current = [r for r in rows if r[0][:, prev:width].count_nonzero()]
            take = (x[:, width:] == 0).all(1)
            if prev:
                take &= (x[:, prev:width] != 0).any(1)
            prev = width
            if not take.any() or not current:
                continue
            a, b = [torch.cat([r[i] for r in current]) for i in (2, 3)]
            train, y = [torch.cat([r[i] for r in rows]) for i in (0, 1)]
            losses = {"neural": F.mse_loss(self.predict(a).cpu(), b).item()}
            candidates = {}
            for degree, name in ((1, "linear"), (2, "quadratic")):
                z = self.features(train[:, :width].double(), degree)
                weights = torch.linalg.solve(
                    z.T @ z + 0.5 * torch.eye(z.shape[1], dtype=z.dtype),
                    z.T @ y.double(),
                )
                val = self.features(a[:, :width].double(), degree) @ weights
                losses[name] = F.mse_loss(val, b.double()).item()
                candidates[name] = (
                    self.features(x[take, :width].cpu().double(), degree) @ weights
                ).to(output)
            winner = min(losses, key=losses.get)
            if winner != "neural":
                output[take] = candidates[winner]
            decisions.append({"width": width, "choice": winner, "validation": losses})
        return output, decisions

    @staticmethod
    def _read(observe, x):
        y = observe(x.clone())
        if (
            not isinstance(y, torch.Tensor)
            or y.shape != (len(x), 4)
            or not y.is_floating_point()
            or not torch.isfinite(y).all()
        ):
            raise ValueError("instrument must return finite [N,4] measurements")
        return y.detach().float().cpu().clone()

    @torch.no_grad()
    def losses(self):
        device = self.model.readout.weight.device
        return [
            F.mse_loss(self.predict(a.to(device)), b.to(device)).item()
            for _, _, a, b in self.history
        ]

    @staticmethod
    def safe(old, new):
        return (
            len(old) > 0
            and len(old) == len(new)
            and all(b <= a for a, b in zip(old, new, strict=True))
            and new[-1] < old[-1]
        )

    def improve(self, head_only=False, steps=24):
        """Replay all retained observations. Reject a candidate if any prior audit worsens."""
        if not self.history:
            raise ValueError("collect observations first")
        model = self.model
        device = model.readout.weight.device
        old = self.losses()
        original = deepcopy(model.state_dict())
        encoder = [p for p in model.encoder.parameters() if p.requires_grad]
        groups = [{"params": model.readout.parameters(), "lr": 0.001}]
        if not head_only:
            groups.append({"params": encoder, "lr": 0.000035})
        opt = torch.optim.AdamW(groups, foreach=False)
        x, y = [torch.cat([r[i] for r in self.history]).to(device) for i in (0, 1)]
        if head_only:
            with torch.no_grad():
                features = model.encoder(x)
        best = old
        chosen = original
        accepted = 0
        try:
            model.train()
            for k in range(1, steps + 1):
                idx = torch.randint(len(x), (64,), generator=self.rng).to(device)
                opt.zero_grad(set_to_none=True)
                out = model.readout(features[idx]) if head_only else model(x[idx])
                F.mse_loss(out, y[idx]).backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                if k % 8 == 0 or k == steps:
                    model.eval()
                    losses = self.losses()
                    if self.safe(old, losses) and sum(losses) < sum(best):
                        chosen = deepcopy(model.state_dict())
                        best = losses
                        accepted = k
                    model.train()
        except Exception:
            model.load_state_dict(original)
            raise
        finally:
            model.eval()
            model.zero_grad(set_to_none=True)
        model.load_state_dict(chosen)
        changed = [
            int(
                any(
                    not torch.equal(v, original[f"encoder.blocks.{i}.{n}"])
                    for n, v in block.named_parameters()
                )
            )
            for i, block in enumerate(model.encoder.blocks)
        ]
        return {
            "before": old,
            "after": best,
            "step": accepted,
            "blocks_changed": sum(changed),
        }

    def state(self):
        return {
            "width": self.width,
            "frozen": {w: m.state_dict() for w, m in self.frozen.items()},
            "weights": self.model.state_dict(),
            "history": self.history,
            "rng": self.rng.get_state(),
        }

    def restore(self, data):
        rows = data["history"]
        if len(rows) > self.LIMIT or any(
            len(row) != 4
            or any(
                t.shape != shape or not torch.isfinite(t).all()
                for t, shape in zip(
                    row, ((128, 16), (128, 4), (48, 16), (48, 4)), strict=True
                )
            )
            for row in rows
        ):
            raise ValueError("invalid experiments")
        width = data["width"]
        frozen = data["frozen"]
        if (
            type(width) != int
            or not 0 <= width <= 16
            or bool(width) != bool(rows)
            or len(frozen) >= max(1, len(rows))
            or any(type(k) != int or not 0 < k < width for k in frozen)
        ):
            raise ValueError("invalid domain history")
        self.width = width
        self.frozen = {}
        self.model.load_state_dict(data["weights"])
        for k in sorted(frozen):
            net = deepcopy(self.model).eval().requires_grad_(False)
            net.load_state_dict(frozen[k])
            self.frozen[k] = net
        self.rng.set_state(data["rng"].cpu())
        self.history = rows


class Xavier11(Xavier10):
    FORMAT = "xavier-11"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lab = Laboratory(self.core)

    @classmethod
    def upgrade(cls, path, device="cpu"):
        old = Xavier10.load(path, device)
        agent = cls(core=old.core, device=device)
        for attr in (
            "voc_head",
            "skills",
            "tracker",
            "concepts",
            "online_pseudo_accepted",
            "online_pseudo_rejected",
        ):
            setattr(agent, attr, getattr(old, attr))
        return agent

    def _extra_state(self):
        return {**super()._extra_state(), "lab": self.lab.state()}

    def _load_extra(self, data):
        super()._load_extra(data)
        self.lab.restore(data["lab"])
