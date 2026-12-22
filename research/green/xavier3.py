"""Xavier 3: factored neural dynamics, autonomous interaction and goal composition."""

from collections import Counter, deque
from copy import deepcopy
from itertools import combinations
from random import Random

import torch
from torch import nn
from torch.nn import functional as F


class Dynamics(nn.Module):
    """Predict which of eight state bits change, conditional on state and action."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 9, 8) * 0.01)
        self.register_buffer("bits", 1 << torch.arange(8))

    def forward(self, inputs):
        state = inputs[:, 0]
        action = inputs[:, 1] % 8
        features = ((state[:, None] & self.bits) != 0).float() * 2 - 1
        features = F.pad(features, (0, 1), value=1)
        # Fixed accumulation order makes serial and batched logits identical.
        products = features[:, :, None] * self.weight[action]
        return products.sum(1)

    @torch.no_grad()
    def align(self, episodes):
        """Copy an action only when one source operator explains all its observations."""
        source = self.table()
        before = self.weight.clone()
        mapping = {}
        for a in range(8):
            pairs = [(s, t) for s, b, t in episodes if a == b]
            candidates = [
                j for j in range(8) if all(int(source[s, j]) == t for s, t in pairs)
            ]
            if len(candidates) == 1 and len(set(pairs)) >= 3:
                mapping[a] = candidates[0]
                self.weight[a].copy_(before[candidates[0]])
            else:
                self.weight[a].zero_()
        return mapping

    @torch.no_grad()
    def simplify(self, episodes, *, pairs_allowed=False):
        """Prefer a constant or a unique one-feature rule consistent with every example."""
        rules = 0
        for action in range(8):
            pairs = [(s, s ^ t) for s, a, t in episodes if action == a]
            if len(set(pairs)) < 4:
                continue
            for bit in range(8):
                values = [(delta >> bit) & 1 for _, delta in pairs]
                candidates = [
                    (k, polarity)
                    for k in range(8)
                    for polarity in (1, -1)
                    if all(
                        (((s >> k) & 1) == y) == (polarity == 1)
                        for (s, _), y in zip(pairs, values, strict=True)
                    )
                ]
                if len(set(values)) == 1:
                    k, polarity = 8, 2 * values[0] - 1
                elif len(candidates) == 1:
                    k, polarity = candidates[0]
                elif pairs_allowed and not candidates:
                    positive = [s for s, d in pairs if (d >> bit) & 1]
                    literals = [
                        (j, (positive[0] >> j) & 1)
                        for j in range(8)
                        if len({(s >> j) & 1 for s in positive}) == 1
                    ]
                    fits = [
                        terms
                        for terms in combinations(literals, 2)
                        if all(
                            all(((s >> j) & 1) == v for j, v in terms) == bool(y)
                            for (s, _), y in zip(pairs, values, strict=True)
                        )
                    ]
                    if len(fits) != 1:
                        continue
                    self.weight[action, :, bit].zero_()
                    for j, v in fits[0]:
                        self.weight[action, j, bit] = 6 * (2 * v - 1)
                    self.weight[action, 8, bit] = -6
                    rules += 1
                    continue
                else:
                    continue
                self.weight[action, :, bit].zero_()
                self.weight[action, k, bit] = 6 * polarity
                rules += 1
        return rules

    def fit(self, episodes, steps=100):
        data = torch.tensor(episodes, device=self.weight.device, dtype=torch.long)
        if (
            data.ndim != 2
            or data.shape[1] != 3
            or (data < 0).any()
            or (data >= 256).any()
            or (data[:, 1] >= 8).any()
        ):
            raise ValueError("expected (state,action,next state) triples")
        labels = (((data[:, 0] ^ data[:, 2])[:, None] & self.bits) != 0).float()
        opt = torch.optim.Adam(self.parameters(), lr=0.16)
        for _ in range(steps):
            loss = (
                F.binary_cross_entropy_with_logits(self(data), labels)
                + 0.003 * self.weight[:, :8].abs().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        return float(loss.detach())

    @torch.no_grad()
    def table(self):
        x = torch.arange(2048, device=self.weight.device)
        state = x // 8
        logits = self(torch.stack((state, x % 8), 1))
        return (state ^ ((logits > 0).long() * self.bits).sum(1)).reshape(256, 8).cpu()


def explore(step, start, limit, seed, active=True):
    """Single trajectory. Prefer untried actions and rare feature/action pairs."""
    rng = Random(seed)
    history = []
    seen = Counter()
    observations = Counter()
    state = start
    for _ in range(limit):
        if active:

            def value(action, current=state):
                coverage = sum(
                    1 / (1 + observations[action, k, (current >> k) & 1])
                    for k in range(8)
                )
                return (not seen[current, action], coverage, rng.random())

            action = max(range(8), key=value)
        else:
            action = rng.randrange(8)
        nxt = step(state, action)
        history.append((state, action, nxt))
        seen[state, action] += 1
        for k in range(8):
            observations[action, k, (state >> k) & 1] += 1
        state = nxt
    return history


def compose(table, start, goals):
    """Shortest paths to ordered milestones. No access to the environment."""
    if not 0 <= start < len(table):
        raise ValueError("bad start")
    program = []
    for target in goals:
        if not 0 <= target < len(table):
            raise ValueError("bad goal")
        queue = deque([(start, ())])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            if state == target:
                program.append(path)
                start = target
                break
            for action, nxt in enumerate(table[state]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, (*path, action)))
        else:
            return None
    return tuple(program)


class Xavier3(nn.Module):
    """Retain Xavier 2 and isolate learned transition models by named domain."""

    def __init__(self, learner):
        super().__init__()
        self.learner = learner
        self.worlds = nn.ModuleDict()

    def add_world(self, name, source=None):
        if name in self.worlds:
            raise ValueError("world already exists")
        model = Dynamics() if source is None else deepcopy(self.worlds[source])
        self.worlds[name] = model.to(next(self.learner.core.parameters()).device)
        return model

    @torch.no_grad()
    def perceive(self, views):
        digits = self.learner.decide(views).answer
        return torch.where(
            (digits < 0).any(1), -1, digits @ torch.tensor([64, 16, 4, 1])
        )

    @torch.no_grad()
    def sense(self, views, read_again, *, budget, threshold=0.98):
        """Allocate up to two extra readings to low-confidence observations."""
        if type(budget) is not int or budget < 0 or not 0 <= threshold <= 1:
            raise ValueError("invalid sensor policy")
        mean = views.clone()
        calls = 0
        for n in (1, 2):
            if calls >= budget:
                break
            out = self.learner.decide(mean)
            scores = out.logits.softmax(-1).amax(-1).prod(-1)
            scores[(out.answer < 0).any(1)] = 0
            if n == 1:
                eligible = torch.ones(len(mean), dtype=torch.bool)
            ids = torch.where(eligible & (scores < threshold))[0]
            if not len(ids):
                break
            ids = ids[scores[ids].argsort()[: budget - calls]]
            extra = read_again(ids, n)
            if extra.shape != mean[ids].shape or not torch.isfinite(extra).all():
                raise ValueError("bad repeated observations")
            mean[ids] = (n * mean[ids] + extra) / (n + 1)
            calls += len(ids)
            eligible.zero_()
            eligible[ids] = True
        return self.perceive(mean), calls

    def plan(self, name, start, goals):
        return compose(self.worlds[name].table().tolist(), start, goals)

    FORMAT = "xavier-3"

    def _records(self):
        return {}

    def _restore_records(self, records):
        if records:
            raise ValueError("unsupported replay records")

    def save(self, path):
        torch.save(
            {
                "format": self.FORMAT,
                "records": self._records(),
                "threshold": self.learner.memory.bank.threshold,
                "core": self.learner.core.state_dict(),
                "memory": self.learner.memory.state_dict(),
                "worlds": {k: v.state_dict() for k, v in self.worlds.items()},
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        from .neural_memory import encoder
        from .xavier2 import Xavier2
        from .xavier_memory import XavierMemory

        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] not in (
            "xavier-2",
            "xavier-3",
            *getattr(cls, "COMPATIBLE", ()),
            cls.FORMAT,
        ):
            raise ValueError("expected Xavier 2 or 3")
        model = cls(
            Xavier2(XavierMemory.restore(encoder(), data["memory"], data["threshold"]))
        )
        model.learner.core.load_state_dict(data["core"])
        model.learner.accelerate(device)
        for name, state in data.get("worlds", {}).items():
            model.add_world(name).load_state_dict(state)
        model._restore_records(data.get("records", {}))
        return model.eval()


def load_dynamics(checkpoint_path, device, io_contract):
    model = Dynamics()
    model.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    )
    return model.to(device).eval()
