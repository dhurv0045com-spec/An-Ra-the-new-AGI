"""Xavier 9.1. Active binary skill induction and selective prediction."""

from bisect import bisect_right
from functools import lru_cache
from itertools import combinations
from operator import index

import numpy as np
import torch

from .xavier9_agent import Xavier9


@lru_cache(maxsize=1)
def rules():
    """Unique truth tables over any subset of at most three state bits."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    tables = bits.astype(np.uint8)
    bank = [tables[:, bits[:, cols] @ [1, 2, 4]] for cols in combinations(range(8), 3)]
    packed = np.unique(np.packbits(np.concatenate(bank), axis=1), axis=0)
    result = np.unpackbits(packed, axis=1)
    result.setflags(write=False)
    return result


def valid_name(name):
    if not isinstance(name, str) or not name.strip() or len(name) > 64:
        raise ValueError("expected a task name of 1..64 characters")


class SkillBook:
    """Bounded evidence logs. A verified pair means an externally checked state AND label."""

    LIMIT = 32
    CHECKS = 8

    def __init__(self):
        self.logs = {}
        self.candidates = {}
        self.checks = {}
        self.blocked = {}
        self.errors = {}

    def status(self, name):
        valid_name(name)
        if name in self.blocked:
            return "conflict"
        if name not in self.logs:
            return "full" if len(self.logs) >= self.LIMIT else "new"
        if len(self.candidates[name]) > 1:
            return "learning"
        return "ready" if self.checks[name] >= self.CHECKS else "checking"

    def teach(self, name, state, label):
        stage = self.status(name)
        state, label = index(state), index(label)
        if not 0 <= state < 256 or label not in (0, 1):
            raise ValueError("invalid verified pair")
        if stage in ("full", "conflict"):
            return stage
        if stage == "new":
            self.logs[name] = {}
            self.candidates[name] = np.arange(len(rules()), dtype=np.int32)
            self.checks[name] = 0
            self.errors[name] = [[0, 0] for _ in range(10)]
        ids = self.candidates[name]
        remaining = ids[rules()[ids, state] == label]
        if not len(remaining):
            # Preserve the previously learned rule, suspend use until rechecked.
            self.blocked[name] = state
            return "conflict"
        if stage == "ready" or state in self.logs[name]:
            return stage
        self.logs[name][state] = label
        self.candidates[name] = remaining
        if stage == "checking":
            self.checks[name] += 1
        return self.status(name)

    def recheck(self, name, state, label):
        """Require an independent adjudication of exactly the disputed state."""
        if name not in self.blocked or self.blocked[name] != index(state):
            raise ValueError("no matching disputed state")
        if index(label) not in (0, 1):
            raise ValueError("invalid label")
        del self.blocked[name]
        return self.teach(name, state, label)

    def request(self, name, pool):
        """Choose a previously unseen state which best splits the surviving rules."""
        stage = self.status(name)
        if stage in ("conflict", "ready", "full"):
            return None
        choices = [index(s) for s in pool if s not in self.logs.get(name, {})]
        if any(s not in range(256) for s in choices):
            raise ValueError("invalid state")
        if not choices:
            return None
        if stage in ("new", "checking"):
            return choices[0]
        votes = rules()[self.candidates[name]][:, choices].mean(0)
        return choices[int(np.abs(votes - 0.5).argmin())]

    def table(self, name):
        if self.status(name) != "ready":
            raise ValueError("unverified skill")
        return rules()[self.candidates[name][0]]

    @staticmethod
    def bucket(score):
        return bisect_right(
            (0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999, 0.9999), score
        )

    def reflect(self, name, score, correct):
        """Update reliability from externally graded predictions, never pseudo-labels."""
        if (
            self.status(name) != "ready"
            or not 0 <= score <= 1
            or not isinstance(correct, bool)
        ):
            raise ValueError("expected a checked prediction")
        bucket = self.errors[name][self.bucket(score)]
        if sum(bucket) >= 1024:
            bucket[:] = [n // 2 for n in bucket]
        bucket[int(correct)] += 1

    def decide(self, name, p_one, allow_query=True, threshold=0.95):
        stage = self.status(name)
        if not 0 <= p_one <= 1 or not 0.5 <= threshold <= 1:
            raise ValueError("invalid probability")
        score = max(p_one, 1 - p_one)
        trust = score
        if stage == "ready":
            bad, good = self.errors[name][self.bucket(score)]
            trust = min(score, (good + 8 * score) / (good + bad + 8))
        answer = stage == "ready" and trust >= threshold
        action = (
            "answer"
            if answer
            else ("query" if allow_query and stage != "full" else "abstain")
        )
        return {
            "action": action,
            "label": int(p_one >= 0.5) if answer else None,
            "stage": stage,
            "score": score if stage == "ready" else None,
            "trust": trust if stage == "ready" else None,
            "reason": stage
            if stage != "ready"
            else "verified"
            if answer
            else "uncertain_reading",
        }

    def state(self):
        return {
            "logs": {k: list(v.items()) for k, v in self.logs.items()},
            "blocked": self.blocked.copy(),
            "errors": {k: [b.copy() for b in v] for k, v in self.errors.items()},
        }

    @classmethod
    def restore(cls, data):
        book = cls()
        for name, pairs in data["logs"].items():
            for s, y in pairs:
                if book.teach(name, s, y) in ("conflict", "full"):
                    raise ValueError("invalid skill log")
        if (
            not set(data["blocked"]) <= book.logs.keys()
            or book.logs.keys() != data["errors"].keys()
        ):
            raise ValueError("inconsistent skill index")
        book.blocked = dict(data["blocked"])
        for k, v in data["errors"].items():
            if len(v) != 10 or any(
                len(b) != 2 or any(type(i) != int or not 0 <= i <= 1024 for i in b)
                for b in v
            ):
                raise ValueError("invalid reliability history")
            book.errors[k] = [list(b) for b in v]
        return book


class Xavier91(Xavier9):
    FORMAT = "xavier-9.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.skills = SkillBook()

    @torch.no_grad()
    def skill_probabilities(self, name, views):
        """Marginalize the learned predicate over the four neural digit distributions."""
        table = self.skills.table(name)
        if views.ndim != 2 or views.shape[1] != 16 or not torch.isfinite(views).all():
            raise ValueError("expected finite 16-channel frames")
        self.core.eval()
        probs = self.core.decode(views.to(self.device))[3].softmax(-1)
        joint = torch.stack(
            [probs[:, i, self.core.state_digits[:, i]] for i in range(4)]
        ).prod(0)
        return (joint @ joint.new_tensor(table)).clamp(0, 1).cpu()

    def skill_stream(self, name, views):
        """Predict a single ordered stream before updating calibration each block."""
        if (
            views.ndim != 2
            or views.shape[1] != 16
            or not len(views)
            or not torch.isfinite(views).all()
        ):
            raise ValueError("expected a nonempty stream of finite frames")
        c = self.core.calibrator
        out = []
        while len(views):
            n = len(c.pending) - int(c.used)
            block, views = views[:n], views[n:]
            out.append(self.skill_probabilities(name, block))
            c.observe_batch(block)
        return torch.cat(out)

    def assess(self, name, view, allow_query=True):
        p = 0.5
        if self.skills.status(name) == "ready":
            p = float(self.skill_probabilities(name, view.reshape(1, 16))[0])
        return self.skills.decide(name, p, allow_query)

    def _extra_state(self):
        return {"skills": self.skills.state()}

    def _load_extra(self, data):
        self.skills = SkillBook.restore(data["skills"])
