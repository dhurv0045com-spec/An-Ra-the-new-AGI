"""Xavier 2. Online learning, evidence arbitration and short goal-directed plans."""

from collections import deque
from dataclasses import dataclass

import torch

from .consolidate import ElasticMemory
from .neural_memory import encoder
from .xavier import Xavier
from .xavier_memory import XavierMemory


@dataclass
class Outcome:
    rule: torch.Tensor
    action: str
    novelty: str
    clean_calls: int
    panel_calls: int = 0
    verifier_calls: int = 0


class Xavier2(Xavier):
    def __init__(self, memory=None):
        super().__init__(
            memory if memory is not None else XavierMemory(ElasticMemory(encoder()))
        )

    def accelerate(self, device="cuda"):
        """Keep exact CPU decisions and transfer only the neural core."""
        self.core.to(device)
        return self

    def forward(self, views, evidence=None):
        out = super().forward(views, evidence)
        # Rebuild prototypes from the current non-quarantined archive. Removal
        # therefore has immediate effect and no second copy is checkpointed.
        valid = self.memory.answers >= 0
        if int(valid.sum()) < 16:
            return out
        labels = (
            (self.memory.answers[valid].long()[:, None] >> torch.tensor([6, 4, 2, 0]))
            & 3
        ).flatten()
        if torch.bincount(labels, minlength=4).min() < 8:
            return out
        features = self.memory.views[valid].reshape(-1, 4)
        means = torch.stack([features[labels == i].mean(0) for i in range(4)])
        distances = torch.cdist(views.reshape(-1, 4), means).reshape(-1, 4, 4)
        scores = out.logits - 0.5 * distances.square() / 0.09
        free = (out.recalled < 0) & (out.evidence < 0) & (out.answer >= 0)
        out.answer = torch.where(free, scores.argmax(-1), out.answer)
        return out

    @torch.no_grad()
    def step(
        self,
        view,
        *,
        ask=None,
        budget=None,
        panel=None,
        verify=None,
        panel_budget=64,
        audit=False,
    ):
        """One observation. Only the clean callback can authorize a stored rule."""
        auto = budget is None
        if auto:
            budget = 4 if ask is not None else 0
        if (
            type(budget) is not int
            or not 0 <= budget <= 4
            or (budget and not callable(ask))
        ):
            raise ValueError("expected 0..4 clean questions")
        x = view.reshape(1, 16)
        prediction = self.decide(x)
        pinned = self.memory._find(x)
        if (
            len(pinned)
            and self.memory.answers[pinned[0]] >= 0
            and not audit
            and panel is None
        ):
            return Outcome(prediction.answer[0], "reuse", "familiar", 0)
        calls = checks = 0
        status = "unchecked"
        if panel is not None:
            checked, reports, checks = self.consult(
                x, panel, verify=verify, budget=panel_budget
            )
            status = reports[0].status
            calls = reports[0].queries
            if budget == 0 or (
                auto
                and status == "familiar"
                and (checked.answer >= 0).all()
                and not audit
            ):
                return Outcome(
                    checked.answer[0],
                    "panel" if status != "uncertain" else "abstain",
                    status,
                    0,
                    calls,
                    checks,
                )
        if auto and budget and not audit and panel is None:
            # Spend one check on a high-similarity hit. Escalate a contradiction
            # using that same label, never counting the answer twice.
            risk, state = self.memory.inspect_view(view)
            if risk < 0.1 and (prediction.recalled[0] >= 0).all():
                from operator import index

                value = index(ask(state))
                if value not in range(4):
                    raise ValueError("invalid evidence")
                if value == prediction.recalled[0, state]:
                    return Outcome(prediction.answer[0], "provisional", "unchecked", 1)
                verdict, (rule, action, q) = self.learn(
                    view, ask, prior=((state, value),)
                )
                return Outcome(rule, action, verdict.status, q + 1)
        if budget == 4:
            verdict, (rule, action, q) = self.learn(view, ask)
            return Outcome(rule, action, verdict.status, q, calls, checks)
        if budget:
            out, trace = self.generalize(x, lambda _, s: ask(s), budget)
            prior = tuple((s, int(y)) for s, y in enumerate(out.evidence[0]) if y >= 0)
            verdict, _ = self.memory.inspect_rule(view, None, 0, prior=prior)
            action = "propose"
            if trace:
                action = "transfer" if trace[0][1] else "reject"
            # A contradicted route must not supply the unobserved outputs.
            if (
                (out.recalled[0] >= 0).all()
                and any(out.recalled[0, s] != y for s, y in prior)
                and action != "transfer"
            ):
                out.answer[0] = out.evidence[0]
                action = "reject"
            if panel is not None and (
                status == "uncertain"
                or (verdict.status != "uncertain" and status != verdict.status)
            ):
                out.answer[0] = out.evidence[0]
                action = "abstain"
            return Outcome(
                out.answer[0], action, verdict.status, len(prior), calls, checks
            )
        action = "abstain" if (prediction.answer[0] < 0).any() else "propose"
        return Outcome(prediction.answer[0], action, status, 0)

    @staticmethod
    def guard_revision(previous, proposed, ask, budget):
        """Keep prior complete answers unless clean evidence rejects them."""
        if (
            type(budget) is not int
            or budget < 0
            or previous.shape != proposed.shape
            or previous.ndim != 2
            or previous.shape[1] != 4
        ):
            raise ValueError("invalid revision request")
        for a in (previous, proposed):
            if a.dtype != torch.long or ((a < -1) | (a > 3)).any():
                raise ValueError("invalid proposal")
        out = previous.clone()
        calls = 0
        for i, (old, new) in enumerate(zip(previous, proposed, strict=True)):
            if calls >= budget:
                break
            diff = (old != new).nonzero().flatten()
            if not len(diff) or (new < 0).any():
                continue
            state = int(diff[0])
            label = ask(i, state)
            if label not in range(4):
                raise ValueError("invalid clean answer")
            calls += 1
            if new[state] == label:
                out[i] = new
        return out, calls

    @staticmethod
    def plan(rules, start, goal):
        """Shortest sequence of supplied operators. Unknown transitions are excluded."""
        if (
            rules.ndim != 2
            or rules.shape[1] != 4
            or rules.dtype != torch.long
            or ((rules < -1) | (rules > 3)).any()
            or start not in range(4)
            or goal not in range(4)
        ):
            raise ValueError("bad planning problem")
        frontier = deque([(start, ())])
        visited = {start}
        while frontier:
            current, path = frontier.popleft()
            if current == goal:
                return path
            for op, state in enumerate(rules[:, current].tolist()):
                if state >= 0 and state not in visited:
                    visited.add(state)
                    frontier.append((state, (*path, op)))
        return None

    def save(self, path):
        torch.save(
            {
                "format": "xavier-2",
                "threshold": self.memory.bank.threshold,
                "memory": self.memory.state_dict(),
                "core": self.core.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["format"] not in ("xavier-1", "xavier-2"):
            raise ValueError("unsupported Xavier checkpoint")
        obj = cls(
            XavierMemory.restore(encoder(), data["memory"], threshold=data["threshold"])
        )
        obj.core.load_state_dict(data["core"])
        return obj.eval()
