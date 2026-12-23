"""Xavier 10. Discover sensor contexts and consolidate independently trained skills."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .xavier91 import Xavier91


class ConceptNet(nn.Module):
    """A learned nonlinear response surface over continuous residual readings."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 2)
        )

    def forward(self, x):
        if not x.is_floating_point():
            x = F.pad(x[:, :16].float() / 128 - 0.5, (0, max(0, 16 - x.shape[1])))
        return self.net(x)

    @torch.no_grad()
    def numeric(self, prompts):
        x = torch.tensor(
            [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts],
            device=next(self.parameters()).device,
        )
        return self(x).argmax(1).tolist()


def load_head(checkpoint_path, device, io_contract):
    model = ConceptNet().to(device)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()
    return {"module": model, "predict_numeric_fn": model.numeric}


def fit(model, x, y, steps, lr):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def accuracy(net, x, y):
    with torch.no_grad():
        return (net(x).argmax(1) == y).float().mean().item()


class Concepts:
    MAX_HEADS = 6
    MAX_CONTEXTS = 16
    RADIUS = 7.5

    def __init__(self, device):
        self.device = device
        self.centers = torch.empty(0, 16, device=device)
        self.waves = []
        self.shifts = []
        self.links = []
        self.heads = []

    def frames(self, x):
        if (
            x.ndim != 2
            or x.shape[1] != 16
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
        ):
            raise ValueError("expected finite floating point frames [N,16]")
        return x.detach().to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def route(self, x):
        x = self.frames(x)
        if not len(self.centers):
            return torch.full((len(x),), -1, dtype=torch.long, device=self.device)
        # Freeze existing routes across waves. Resolve peers by nearest centroid.
        distance = torch.cdist(
            x, self.centers, compute_mode="donot_use_mm_for_euclid_dist"
        )
        waves = torch.tensor(self.waves, device=self.device)
        priority = distance + waves[None] * (self.RADIUS + 1)
        priority.masked_fill_(distance > self.RADIUS, float("inf"))
        score, chosen = priority.min(1)
        return chosen.masked_fill(~score.isfinite(), -1)

    @staticmethod
    def partition(x):
        # Estimate signal rank above the empirical noise floor. For independent
        # offsets, k centers span k-1 directions after centering.
        z = x - x.mean(0)
        eig = torch.linalg.eigvalsh(z.T @ z / len(z))
        floor = eig.median().clamp_min(1e-5)
        k = min(
            1 + int((eig > floor * (1 + (16 / len(x)) ** 0.5) ** 2 * 1.22).sum()),
            len(x) // 32,
            16,
        )
        if k <= 1:
            return x.mean(0, keepdim=True)
        best, loss = None, float("inf")
        g = torch.Generator().manual_seed(11110)
        for _ in range(6):
            centers = x[torch.randperm(len(x), generator=g)[:1]]
            for _ in range(k - 1):
                d = torch.cdist(x, centers).min(1).values.square()
                if d.sum() == 0:
                    break
                centers = torch.cat((centers, x[torch.multinomial(d, 1, generator=g)]))
            for _ in range(24):
                labels = torch.cdist(x, centers).argmin(1)
                counts = torch.bincount(labels, minlength=len(centers))
                updated = (
                    torch.zeros_like(centers).index_add_(0, labels, x)
                    / counts.clamp_min(1)[:, None]
                )
                if torch.allclose(updated, centers):
                    break
                centers = updated[counts > 0]
            error = float(torch.cdist(x, centers).min(1).values.square().mean())
            if error < loss:
                best, loss = centers, error
        # Collinear groups can share a single signal direction. Split a group
        # again when it still contains a dominant axis after clustering.
        assignment = torch.cdist(x, best).argmin(1)
        parts = []
        for i, mean in enumerate(best):
            group = x[assignment == i]
            if 64 <= len(group) < len(x):
                residual = group - group.mean(0)
                spectrum = torch.linalg.eigvalsh(residual.T @ residual / len(group))
                if spectrum[-1] > 6 * spectrum.median().clamp_min(1e-5):
                    parts.append(Concepts.partition(group))
                    continue
            parts.append(mean[None])
        return torch.cat(parts)

    @torch.no_grad()
    def discover(self, x):
        x = self.frames(x)
        novel = x[self.route(x) < 0].cpu()
        if len(novel) < 32 or len(self.links) >= self.MAX_CONTEXTS:
            return []
        centers = self.partition(novel)
        dist, labels = torch.cdist(novel, centers).min(1)
        found = []
        wave = len(self.links)
        for i, center in enumerate(centers):
            if len(self.links) >= self.MAX_CONTEXTS:
                break
            if int(((labels == i) & (dist <= self.RADIUS)).sum()) < 32:
                continue
            found.append(len(self.links))
            self.centers = torch.cat((self.centers, center.to(self.device)[None]))
            self.links.append(-1)
            self.shifts.append(torch.zeros(16, device=self.device))
            self.waves.append(wave)
        return found

    def learn(self, context, feedback, verified, audit, initial=None):
        """Fit privately, correct on verified mistakes, commit only after an audit."""
        if context not in range(len(self.links)) or self.links[context] != -1:
            raise ValueError("expected a discovered uncommitted context")

        def subset(pair):
            x, y = pair
            x = self.frames(x)
            if y.shape != (len(x),) or not ((y == 0) | (y == 1)).all():
                raise ValueError("expected binary labels")
            take = self.route(x) == context
            return x[take] - self.centers[context], y.to(self.device, dtype=torch.long)[
                take
            ]

        (x, y), (v, w), (a, b) = map(subset, (feedback, verified, audit))
        if min(len(x), len(v), len(a)) < 64 or b.unique().numel() != 2:
            return {"event": "query"}
        # Prevent audit leakage when the caller reuses labeled frames.
        if len(torch.unique(torch.cat((x, v, a)), dim=0)) != len(x) + len(v) + len(a):
            raise ValueError("need distinct feedback, correction and audit frames")
        draft = fit(
            deepcopy(initial) if initial is not None else ConceptNet().to(self.device),
            x,
            y,
            32,
            0.006,
        )
        original = accuracy(draft, a, b)
        candidate = draft
        trigger = accuracy(draft, v, w) < 0.95
        if trigger:
            # Increase weight on independently verified errors. Retain a clean reference draft.
            candidate = fit(deepcopy(draft), v, w, 48, 0.004)
        updated = accuracy(candidate, a, b)
        accepted = updated > original + 0.01
        best = candidate if accepted else draft
        quality = updated if accepted else original
        # Select on correction examples, then audit the transfer on independent data.
        support = [accuracy(h, v, w) for h in self.heads]
        shared_score = 0.0
        agreement = 0.0
        if support and max(support) >= 0.80:
            j = support.index(max(support))
            old = self.heads[j]
            shift = torch.zeros(16, device=self.device, requires_grad=True)
            opt = torch.optim.Adam([shift], lr=0.035)
            for _ in range(24):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(old(v + shift), w) + 0.05 * shift.square().sum()
                loss.backward()
                opt.step()
            shift = shift.detach()
            if accuracy(old, v + shift, w) < support[j]:
                shift.zero_()
            shared_score = accuracy(old, a + shift, b)
            with torch.no_grad():
                agreement = accuracy(old, a + shift, best(a).argmax(1))
        if (
            shared_score >= 0.85
            and agreement >= 0.85
            and quality - shared_score <= 0.06
        ):
            self.links[context] = j
            self.shifts[context] = shift
            event = "shared"
        elif quality < 0.80:
            event = "defer"
        elif len(self.heads) >= self.MAX_HEADS:
            event = "full"
        else:
            self.links[context] = len(self.heads)
            self.heads.append(best.requires_grad_(False))
            event = "learned"
        return {
            "event": event,
            "trigger": trigger,
            "accepted": accepted,
            "draft_audit": original,
            "corrected_audit": updated,
            "shared_audit": shared_score,
            "agreement": agreement,
            "draft": draft,
            "selected": best,
        }

    @torch.no_grad()
    def predict(self, x):
        x = self.frames(x)
        route = self.route(x)
        result = torch.full_like(route, -1)
        for i, j in enumerate(self.links):
            if j >= 0:
                take = route == i
                result[take] = self.heads[j](
                    x[take] - self.centers[i] + self.shifts[i]
                ).argmax(1)
        return result

    def state(self):
        return {
            "centers": self.centers.cpu().clone(),
            "links": self.links.copy(),
            "waves": self.waves.copy(),
            "shifts": [s.cpu().clone() for s in self.shifts],
            "heads": [
                {k: v.detach().cpu().clone() for k, v in h.state_dict().items()}
                for h in self.heads
            ],
        }

    @classmethod
    def restore(cls, data, device):
        c = cls(device)
        c.centers = c.frames(data["centers"])
        c.links = list(data["links"])
        c.waves = list(data.get("waves", range(len(c.links))))
        if (
            len(c.waves) != len(c.links)
            or any(type(w) != int or w < 0 or w > i for i, w in enumerate(c.waves))
            or c.waves != sorted(c.waves)
        ):
            raise ValueError("invalid discovery order")
        c.shifts = [
            v.to(device) for v in data.get("shifts", torch.zeros_like(c.centers))
        ]
        if len(c.shifts) != len(c.links) or any(
            v.shape != (16,) or not torch.isfinite(v).all() for v in c.shifts
        ):
            raise ValueError("invalid shift bank")
        if (
            len(c.links) != len(c.centers)
            or len(c.links) > c.MAX_CONTEXTS
            or len(data["heads"]) > c.MAX_HEADS
            or any(type(i) != int or not -1 <= i < len(data["heads"]) for i in c.links)
        ):
            raise ValueError("invalid concept bank")
        for state in data["heads"]:
            h = ConceptNet().to(device)
            h.load_state_dict(state)
            c.heads.append(h.eval().requires_grad_(False))
        return c


class Xavier10(Xavier91):
    FORMAT = "xavier-10"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.concepts = Concepts(self.device)

    @classmethod
    def upgrade(cls, path, device="cpu"):
        old = Xavier91.load(path, device)
        agent = cls(core=old.core, device=device)
        agent.voc_head = old.voc_head
        agent.skills = old.skills
        agent.tracker = old.tracker
        agent.online_pseudo_accepted = old.online_pseudo_accepted
        agent.online_pseudo_rejected = old.online_pseudo_rejected
        return agent

    def _extra_state(self):
        return {**super()._extra_state(), "concepts": self.concepts.state()}

    def _load_extra(self, data):
        super()._load_extra(data)
        self.concepts = Concepts.restore(data["concepts"], self.device)
