"""Bounded online neural operator bank. The learner never receives a context ID."""

from itertools import product
import torch
from torch import nn
from torch.nn import functional as F


def encoder():
    return nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 12))


def calibrate(views, steps=160):
    """Self-supervised learning from simultaneous paired sensor views only."""
    net = encoder()
    opt = torch.optim.Adam(net.parameters(), lr=0.008)
    for _ in range(steps):
        a, b = views()
        left, right = (F.normalize(net(x), dim=1) for x in (a, b))
        logits = left @ right.T / 0.1
        truth = torch.arange(len(a))
        loss = (F.cross_entropy(logits, truth) + F.cross_entropy(logits.T, truth)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval().requires_grad_(False)


class NeuralMemory(nn.Module):
    """All persistent tensor storage is allocated before the first example."""

    def __init__(
        self, net, slots=12, skills=6, threshold=0.79, policy="protected", packed=False
    ):
        super().__init__()
        if min(slots, skills) < 1 or policy not in (
            "protected",
            "nearest",
            "raw",
            "fifo",
            "private",
        ):
            raise ValueError("invalid configuration")
        self.net = net.eval().requires_grad_(False)
        self.policy = policy
        self.threshold = threshold
        dtype = torch.int8 if packed else torch.float32
        self.register_buffer("cursor_skill", torch.zeros((), dtype=torch.long))
        self.register_buffer("cursor_route", torch.zeros((), dtype=torch.long))
        self.register_buffer("keys", torch.zeros(slots, 16))
        self.register_buffer("refs", torch.full((slots,), -1, dtype=torch.long))
        self.register_buffer("hidden", torch.zeros(skills, 4, 8, dtype=dtype))
        self.register_buffer("output", torch.zeros(skills, 8, 4, dtype=dtype))
        self.register_buffer("cursor", torch.zeros(2, dtype=torch.long))
        self.register_buffer(
            "hypotheses",
            torch.tensor(list(product(range(4), repeat=4)), dtype=torch.long),
        )

    @classmethod
    def compact(cls, net, policy="protected", threshold=0.79):
        return cls(net, 22, 12, threshold, policy, True)

    def decoded(self):
        if self.hidden.dtype == torch.int8:
            return self.hidden.float() / 32, self.output.float() / 32
        return self.hidden, self.output

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.state_dict().values())

    @torch.no_grad()
    def encode(self, x):
        if x.ndim != 2 or x.shape[1] != 16 or not torch.isfinite(x).all():
            raise ValueError("bad sensor view")
        h = x if self.policy == "raw" else F.pad(self.net(x), (0, 4))
        return F.normalize(h, dim=1)

    def candidates(self):
        return self.hypotheses

    def rule_table(self):
        h, v = self.decoded()
        return (h.tanh() @ v).argmax(2)

    def key_table(self):
        return self.keys

    def route_scores(self, z):
        return z @ self.keys.T

    def route_limit(self):
        return len(self.keys)

    def routes(self, z):
        score = self.route_scores(z)
        valid = (score >= self.threshold) & (self.refs >= 0)
        idx = (
            valid.long().argmax(1)
            if self.policy != "nearest"
            else score.masked_fill(~valid, -2).argmax(1)
        )
        return torch.where(valid.any(1), self.refs[idx], -1)

    @torch.no_grad()
    def predict(self, x):
        # Each row is the prediction for all four input states. -1 means abstain.
        route = self.routes(self.encode(x))
        rules = self.rule_table()
        return torch.where(route[:, None] >= 0, rules[route.long()], -1)

    @torch.enable_grad()
    def train_skill(self, labels):
        # Optimize a separate two-layer network on four one-hot states.
        g = torch.Generator().manual_seed(42)
        w = (torch.randn(4, 8, generator=g) * 0.35).requires_grad_()
        v = (torch.randn(8, 4, generator=g) * 0.35).requires_grad_()
        for _ in range(24):
            loss = F.cross_entropy(w.tanh() @ v, labels)
            dw, dv = torch.autograd.grad(loss, (w, v))
            w = (w - 0.8 * dw).detach().requires_grad_()
            v = (v - 0.8 * dv).detach().requires_grad_()
        if not torch.equal((w.tanh() @ v).argmax(1), labels):
            raise RuntimeError("candidate did not fit")
        if self.hidden.dtype == torch.int8:
            w, v = [
                (t.detach() * 32).round().clamp(-127, 127).to(torch.int8)
                for t in (w, v)
            ]
            if not torch.equal(
                ((w.float() / 32).tanh() @ (v.float() / 32)).argmax(1), labels
            ):
                raise RuntimeError("quantization changed predictions")
        return w.detach(), v.detach()

    @torch.no_grad()
    def observe(self, view, ask, budget=4, noise=0.0, confidence=0.999):
        """One arrival. ask(i) returns one noisy output label for state i."""
        if budget < 0 or not 0 <= noise < 0.75 or not 0 < confidence <= 1:
            raise ValueError("invalid evidence settings")
        z = self.encode(view.reshape(1, 16))
        route = int(self.routes(z)[0])
        if route >= 0:
            return "hit", 0, False
        s, k = map(int, self.cursor)
        if s == self.route_limit() and self.policy != "fifo":
            return "route_full", 0, False
        used = (self.refs >= 0).nonzero().flatten()
        donor = None
        choices = self.candidates()
        weights = torch.full((len(choices),), 1 / len(choices), dtype=torch.float64)
        if len(used):
            slot = used[(self.key_table()[used] @ z[0]).argmax()]
            i = self.refs[slot]
            donor = self.rule_table()[int(i)]
            weights *= 0.5
            weights[(choices == donor).all(1)] += 0.5

        def ready():
            return (
                bool(weights.max() >= confidence)
                if noise
                else int((weights > 0).sum()) == 1
            )

        q = 0
        while q < budget and not ready():
            marginal = torch.zeros(4, 4, dtype=weights.dtype)
            marginal.scatter_add_(1, choices.T, weights.expand(4, -1))
            marginal = marginal * (1 - 4 * noise / 3) + noise / 3
            state = int((-torch.special.xlogy(marginal, marginal)).sum(1).argmax())
            y = ask(state)
            if y not in range(4):
                raise ValueError("bad evidence")
            q += 1
            weights *= torch.where(choices[:, state] == y, 1.0 - noise, noise / 3)
            weights /= weights.sum()
        if not ready():
            return "uncertain", q, False
        labels = choices[weights.argmax()]
        rejected = donor is not None and not torch.equal(donor, labels)
        return self._store(z, labels, q, rejected)

    @torch.no_grad()
    def _store(self, z, labels, q, rejected):
        s, k = map(int, self.cursor)
        if s == len(self.keys) and self.policy != "fifo":
            return "route_full", q, rejected
        h, v = self.decoded()
        rules = (h[:k].tanh() @ v[:k]).argmax(2)
        match = (rules == labels).all(1).nonzero().flatten()
        if len(match) and self.policy != "private":
            i = int(match[0])
            action = "reuse"
        else:
            if k == len(self.hidden):
                if self.policy != "fifo":
                    return "skill_full", q, rejected
                i = int(self.cursor_skill)
            else:
                i = k
            w, v = self.train_skill(labels)
            if k == len(self.hidden):
                self.refs[self.refs == i] = -1
            self.hidden[i].copy_(w)
            self.output[i].copy_(v)
            if self.policy == "fifo":
                self.cursor_skill.fill_((i + 1) % len(self.hidden))
            self.cursor[1] = min(k + 1, len(self.hidden))
            action = "grow"
        j = s if s < len(self.keys) else int(self.cursor_route)
        self.keys[j].copy_(z[0])
        self.refs[j] = i
        self.cursor[0] = min(s + 1, len(self.keys))
        self.cursor_route.fill_((j + 1) % len(self.keys))
        return action, q, rejected

    @torch.no_grad()
    def resolve(self, view, ask, budget=4, learn=True):
        """Disambiguate with clean evidence. Return predictions, action and query count.
        A single compatible candidate is a proposal, not proof of identity.
        """
        if self.policy != "protected" or not 0 <= budget <= 4:
            raise ValueError("clean protected resolution requires 0..4 probes")
        z = self.encode(view.reshape(1, 16))
        candidates = self.refs[
            (self.route_scores(z)[0] >= self.threshold) & (self.refs >= 0)
        ].unique()
        rules = self.rule_table()[candidates.long()].unique(dim=0)
        evidence = {}
        while len(evidence) < budget:
            if not len(rules) and not learn:
                break
            remaining = [i for i in range(4) if i not in evidence]
            # Prefer a state that splits hypotheses. Sensor coordinates break ties.
            state = max(
                remaining, key=lambda i: (rules[:, i].unique().numel(), float(z[0, i]))
            )
            y = ask(state)
            if y not in range(4):
                raise ValueError("bad evidence")
            evidence[state] = int(y)
            rules = rules[rules[:, state] == int(y)]
            if len(rules) == 1:
                return rules[0].clone(), "verified_candidate", len(evidence)
        if len(evidence) < 4 or not learn:
            return None, "uncertain", len(evidence)
        labels = torch.tensor([evidence[i] for i in range(4)])
        action, q, _ = self._store(z, labels, 4, True)
        return (labels if action in ("grow", "reuse") else None), action, q
