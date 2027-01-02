"""Two tests with different intervention effects. Train on one lock, compose on two.

A public color indexes the mechanism. A probe returns a byte stream with stale
readings, other devices and a fresh pulse. The final action attempts the route
or declares it blocked. No state labels are included in the agent observation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import nn

from .dia106 import bank
from .dia108 import PersistentTrace, TraceReader

COST = 0.045


@dataclass(frozen=True)
class Observation:
    text: str
    key: str


class Route:
    def __init__(self, seed, n, split, *, force=None):
        self.rng = random.Random(seed)
        self.names = self.rng.sample(bank(split), n + 4)
        self.colors = tuple(self.rng.randrange(2) for _ in range(n))
        self._works = (
            tuple(self.rng.randrange(2) for _ in range(n)) if force is None else force
        )
        self.separator = "~" if split != "TRAIN" else self.rng.choice("=:")
        self.finished = False
        self.steps = 0

    def probe(self, index, intervention):
        if self.finished or self.steps >= 3 * len(self.colors):
            raise RuntimeError("terminal or out of budget")
        self.steps += 1
        color = self.colors[index]
        # The other sensor is high-variance but independent of the outcome.
        pulse = (
            self._works[index] ^ color ^ (self.rng.random() < 0.08)
            if intervention == color
            else self.rng.randrange(2)
        )
        key = self.names[index]
        other = [k for k in self.names if k != key]
        events = [(self.rng.choice(other), self.rng.randrange(2)) for _ in range(9)]
        i, j = sorted(self.rng.sample(range(11), 2))
        events.insert(i, (key, self.rng.randrange(2)))
        events.insert(j, (key, pulse))
        return Observation(
            ";".join(k + self.separator + str(v) for k, v in events), key
        )

    def finish(self, attempt):
        if self.finished:
            raise RuntimeError("terminal")
        self.finished = True
        possible = all(self._works)
        hit = possible == bool(attempt)
        return {
            "goal": bool(possible and attempt),
            "declared": bool(not possible and not attempt),
            "possible": possible,
            "correct": hit,
            "tests": self.steps,
            "utility": float(hit) - COST * self.steps,
        }


class JanusAgent(nn.Module):
    """Learn P(pulse | public color, do(sensor), eventual success) by exploration.

    A known conjunction defines route success. Planning compares terminal actions
    and the expected value of additional observations in a finite belief tree.
    """

    def __init__(self, flexible=True):
        super().__init__()
        self.reader = TraceReader(flexible=flexible)
        self.effects = nn.Parameter(torch.zeros(2, 2, 2))

    def forward(self, *args, **kwargs):
        return self.reader(*args, **kwargs)

    def pulse(self, observations, ablation=""):
        hs = [list(o.text.encode()) for o in observations]
        h = nn.utils.rnn.pad_sequence([torch.tensor(x) for x in hs], batch_first=True)
        q = torch.tensor([list(o.key.encode()) for o in observations])
        logits = self.reader(h, q, torch.zeros(len(hs), dtype=torch.long), ablation)
        return logits[:, :2].softmax(-1)[:, 1]

    def fit_interventions(self, seed, n=768):
        # Both terminal outcomes come from actually trying the route. No hidden
        # feasibility supplied at inference. Freeze the validated reader here.
        obs, labels = [], []
        for j in range(n):
            env = Route(seed * 10000 + j, 1, "TRAIN")
            action = j % 2
            obs.append(env.probe(0, action))
            labels.append((env.colors[0], action, int(env.finish(True)["goal"])))
        with torch.no_grad():
            targets = torch.cat([self.pulse(obs[i : i + 32]) for i in range(0, n, 32)])
        c, a, y = torch.tensor(labels).T
        if torch.bincount(c * 4 + a * 2 + y, minlength=8).min() < 10:
            raise RuntimeError("insufficient intervention coverage")
        opt = torch.optim.Adam([self.effects], lr=0.15)
        for _ in range(80):
            loss = nn.functional.binary_cross_entropy_with_logits(
                self.effects[c, a, y], targets
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return {
            "n": n,
            "goals": int(y.sum()),
            "blocked": int(n - y.sum()),
            "likelihoods": self.effects.sigmoid().detach().tolist(),
        }


def posterior(p, rates, pulse):
    lo, hi = rates

    def likelihood(r):
        return pulse * r + (1 - pulse) * (1 - r)

    mass = p * likelihood(hi)
    return mass / max(1e-10, mass + (1 - p) * likelihood(lo))


def decision(p, rates, remaining):
    # Per-lock value of information. Branch on both possible pulse outcomes.
    best, action = max(p, 1 - p), None
    if remaining:
        for a, pair in enumerate(rates):
            marginal = (1 - p) * pair[0] + p * pair[1]
            value = -COST
            for pulse, prob in enumerate((1 - marginal, marginal)):
                post = posterior(p, pair, pulse)
                value += prob * decision(post, rates, remaining - 1)[0]
            if value > best:
                best, action = value, a
    return best, action


@torch.inference_mode()
def interact(agent, env, policy="active"):
    effects = agent.effects.sigmoid().tolist()
    trace, success = [], 1.0
    for index, color in enumerate(env.colors):
        belief = 0.5
        rates = effects[color]
        if policy == "informed":
            # A public scripted reference supplied the actual sensor law.
            rates = [[0.5, 0.5], [0.5, 0.5]]
            rates[color] = [0.92, 0.08] if color else [0.08, 0.92]
        for t in range(3):
            _, action = decision(belief, rates, 3 - t)
            if policy == "blind" or action is None:
                break
            if policy == "fixed":
                action = 0
            obs = env.probe(index, action)
            ablation = policy if policy in ("no_address", "no_revision") else ""
            trace_store = PersistentTrace(agent.reader)
            trace_store.append(obs.text[:27])
            trace_store.append(obs.text[27:])
            pulse = (
                trace_store.query(obs.key, ablation=ablation)[:2].softmax(0)[1].item()
            )
            old = belief
            belief = posterior(old, rates[action], pulse)
            trace.append(
                {
                    "lock": index,
                    "color": color,
                    "sensor": action,
                    "text": obs.text,
                    "query": obs.key,
                    "read": pulse,
                    "prior": old,
                    "posterior": belief,
                }
            )
        success *= belief
        if success < 0.5:
            break
    attempt = success >= 0.5
    return dict(
        probability=success, attempt=attempt, trace=trace, **env.finish(attempt)
    )


def assess(agent, split, seed, count=96):
    report = {}
    for n in (1, 2):
        # Equally many feasible and blocked routes. Vary the faulty device.
        rng = random.Random(seed + n)
        cases = []
        for i in range(count):
            status = [1] * n
            if i % 2:
                status[rng.randrange(n)] = 0
            cases.append((seed + 1000 * n + i, tuple(status)))
        for policy in (
            "active",
            "fixed",
            "blind",
            "no_address",
            "no_revision",
            "informed",
        ):
            runs = [
                interact(agent, Route(s, n, split, force=f), policy) for s, f in cases
            ]
            report[f"{n}_{policy}"] = {
                "goals": sum(r["goal"] for r in runs),
                "possible": count // 2,
                "correct_declares": sum(r["declared"] for r in runs),
                "impossible": count // 2,
                "mean_return": round(sum(r["utility"] for r in runs) / count, 4),
                "tests": sum(r["tests"] for r in runs),
                "brier": round(
                    sum((r["probability"] - r["possible"]) ** 2 for r in runs) / count,
                    5,
                ),
            }
    return report
