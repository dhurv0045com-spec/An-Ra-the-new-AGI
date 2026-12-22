"""Xavier: trainable four-state proposal model with independently protected memory."""

from dataclasses import dataclass
from itertools import permutations
from operator import index

import torch
from torch import nn
from torch.nn import functional as F

from .consolidate import ElasticMemory
from .neural_memory import encoder
from .source_trust import SourceTrustMemory


@dataclass
class Decision:
    logits: torch.Tensor
    error_logits: torch.Tensor
    recalled: torch.Tensor
    answer: torch.Tensor
    evidence: torch.Tensor


class Xavier(nn.Module):
    """CPU reference model. Memory owns the frozen sensor encoder."""

    def __init__(self, memory=None):
        super().__init__()
        self.memory = (
            memory
            if memory is not None
            else SourceTrustMemory(ElasticMemory(encoder()))
        )
        # Per state: local features, state ID, frozen context, recall and evidence.
        self.core = nn.Sequential(
            nn.Linear(4 + 4 + 12 + 5 + 5, 512),
            *(
                nn.TransformerEncoderLayer(
                    512,
                    8,
                    2048,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(7)
            ),
            nn.LayerNorm(512),
            nn.Linear(512, 5),
        )

    def forward(self, views, evidence=None):
        if views.dtype != torch.float32 or views.device.type != "cpu":
            raise ValueError("expected CPU float32 views")
        recall = self.memory.predict(views)
        if evidence is None:
            evidence = torch.full_like(recall, -1)
        if (
            evidence.shape != recall.shape
            or evidence.dtype != torch.long
            or ((evidence < -1) | (evidence > 3)).any()
        ):
            raise ValueError("expected integer [batch,4] evidence with -1 for missing")
        context = self.memory.bank.encode(views)[:, :12]
        features = torch.cat(
            (
                views.reshape(-1, 4, 4),
                torch.eye(4).expand(len(views), 4, 4),
                context[:, None].expand(-1, 4, -1),
                F.one_hot(recall + 1, 5),
                F.one_hot(evidence + 1, 5),
            ),
            dim=-1,
        )
        values = self.core(features.to(next(self.core.parameters()).device)).cpu()
        logits = values[:, :, :4]
        predicted = logits.argmax(-1)
        answer = torch.where(recall >= 0, recall, predicted)
        # Ambiguous exact observations stay quarantined, even on neural fallback.
        for i, x in enumerate(views):
            pin = self.memory._find(x)
            if len(pin) and self.memory.answers[pin[0]] < 0:
                answer[i] = -1
        answer = torch.where(evidence >= 0, evidence, answer)
        return Decision(logits, values[:, :, 4], recall, answer, evidence)

    @torch.no_grad()
    def decide(self, views, ask=None, *, budget=0, price=0.0, prior=None):
        """Buy clean labels across a batch. Unobserved fallback states are proposals."""
        if (
            type(budget) is not int
            or budget < 0
            or not 0 <= price <= 1
            or (budget and not callable(ask))
        ):
            raise ValueError("invalid purchase settings")
        out = self(views, None if prior is None else prior.clone())
        for _ in range(min(budget, views.shape[0] * 4)):
            risk = out.error_logits.sigmoid()
            risk = torch.where(out.answer < 0, 1.0, risk)
            risk = risk.masked_fill(out.evidence >= 0, -1.0)
            row, state = divmod(int(risk.argmax()), 4)
            if risk[row, state] <= price:
                break
            value = index(ask(row, state))
            if value not in range(4):
                raise ValueError("bad clean evidence")
            out.evidence[row, state] = value
            out = self(views, out.evidence)
        return out

    @torch.no_grad()
    def consult(self, views, ask, *, verify=None, budget=64):
        """Treat panel conclusions as local evidence, never as learned records.

        Use verified monitoring when a separate verifier is available. With no
        history the adaptive path abstains until feedback initializes it.
        """
        if verify is None:
            reports = self.memory.adaptive_screen(views, ask, budget=budget)
            checks = 0
        else:
            reports, checks = self.memory.monitored_screen(
                views, ask, verify, budget=budget
            )
        evidence = torch.full((len(views), 4), -1, dtype=torch.long)
        for i, r in enumerate(reports):
            for state, value in r.resolved:
                evidence[i, state] = value
        out = self(views, evidence)
        # Return only outputs shared by every compatible completion. Keep raw
        # neural logits available to the caller for planning, not as evidence.
        known = self.memory.known_codes()
        codes = torch.arange(256)
        rules = (codes[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
        familiar = torch.tensor([c in known for c in range(256)])
        out.answer.fill_(-1)
        for i, r in enumerate(reports):
            if r.status == "uncertain":
                continue
            valid = ((evidence[i] < 0) | (rules == evidence[i])).all(1)
            matches = rules[valid & (familiar == (r.status == "familiar"))]
            if len(matches):
                out.answer[i] = torch.where(
                    (matches == matches[0]).all(0), matches[0], -1
                )
        return out, reports, checks

    @torch.no_grad()
    def generalize(self, views, ask, budget):
        """Guard transfers before spending remaining clean probes on neural risk."""
        labels = torch.full((len(views), 4), -1, dtype=torch.long)

        def probe(row, state):
            y = index(ask(row, state))
            if y not in range(4):
                raise ValueError("invalid state answer")
            labels[row, state] = y
            return y

        proposals, trace = self.memory.transfer(views, probe, budget)
        out = self.decide(views, probe, budget=budget - len(trace), prior=labels)
        for row, (_, accepted) in trace.items():
            if accepted:
                out.answer[row] = torch.where(
                    out.evidence[row] >= 0, out.evidence[row], proposals[row]
                )
        return out, trace

    def learn(self, view, ask, *, prior=()):
        """Only complete clean evidence may change the protected store."""
        prior = tuple(prior)
        return self.memory.inspect_rule(
            view, ask, learn=True, prior=prior, budget=4 - len(prior)
        )

    @staticmethod
    def execute(rules, program):
        """Compose a batch of programs from all four starts, propagating unknowns."""
        if (
            rules.ndim != 2
            or rules.shape[1] != 4
            or rules.dtype != torch.long
            or ((rules < -1) | (rules > 3)).any()
        ):
            raise ValueError("invalid rule table")
        if (
            program.ndim != 2
            or program.dtype != torch.long
            or ((program < 0) | (program >= len(rules))).any()
        ):
            raise ValueError("invalid program")
        states = torch.arange(4).expand(len(program), -1)
        for op in program.T:
            states = torch.where(
                states < 0, -1, rules[op[:, None], states.clamp_min(0)]
            )
        return states

    @staticmethod
    def align(views, order):
        """Convert a session's incoming channels to the canonical sensor order."""
        if sorted(order) != list(range(4)) or views.ndim != 2 or views.shape[1] != 16:
            raise ValueError("expected a permutation and a batch of 16 features")
        return views.reshape(-1, 4, 4)[:, :, list(order)].flatten(1)

    @torch.no_grad()
    def calibrate_channels(self, views, verified):
        """Select a common channel ordering on separate, clean session anchors."""
        if (
            len(views) < 2
            or verified.shape != (len(views), 4)
            or verified.dtype != torch.long
            or ((verified < 0) | (verified > 3)).any()
        ):
            raise ValueError("expected at least two complete anchor rules")
        orders = list(permutations(range(4)))
        batch = torch.cat([self.align(views, p) for p in orders])
        scores = self(batch).logits.log_softmax(-1)
        labels = verified.repeat(len(orders), 1)
        fitted = (
            scores.gather(-1, labels.unsqueeze(-1)).reshape(len(orders), -1).mean(1)
        )
        return orders[int(fitted.argmax())]

    @staticmethod
    def execute_events(rules, events):
        """Typed transient stack and editable bindings compile to an exact program."""
        stack = []
        bindings = {}
        program = []
        for op, k in events:
            k = index(k)
            if op == "push" and 0 <= k < len(rules):
                stack.append(k)
            elif op == "save" and stack:
                bindings[k] = stack[-1]
            elif op == "drop" and k in bindings:
                del bindings[k]
            elif op == "load" and k in bindings:
                stack.append(bindings[k])
            elif op == "pop" and stack:
                stack.pop()
            elif op == "apply" and stack:
                program.append(stack[-1])
            else:
                raise ValueError("unknown event, deleted binding or empty stack")
        return Xavier.execute(rules, torch.tensor([program], dtype=torch.long))[0]

    def save(self, path):
        torch.save(
            {
                "format": "xavier-1",
                "threshold": self.memory.bank.threshold,
                "memory": self.memory.state_dict(),
                "core": self.core.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["format"] != "xavier-1":
            raise ValueError("unsupported Xavier checkpoint")
        model = cls(
            SourceTrustMemory.restore(
                encoder(), data["memory"], threshold=data["threshold"]
            )
        )
        model.core.load_state_dict(data["core"])
        return model.eval()
