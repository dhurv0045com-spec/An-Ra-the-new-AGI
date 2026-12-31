"""A Nova agent with finite program memory, feedback-driven context selection and revision."""

from collections import deque

import numpy as np

from .engine import (
    Explorer,
    Program,
    error,
    evolve,
    examples,
    induce,
    repair,
    uncertainty,
)


class Agent:
    """One bit stream, one detector. No public task index, reset or change flag."""

    def __init__(self, model=None, capacity=4, window=48, limit=6):
        if not 1 <= capacity <= 64 or window < 16:
            raise ValueError("invalid memory size")
        self.model = model
        self.capacity, self.window, self.limit = capacity, window, limit
        self.history = deque(maxlen=window)
        self.bank = []
        self.events = 0
        self.recalled = 0

    def state(self):
        return {
            "capacity": self.capacity,
            "window": self.window,
            "limit": self.limit,
            "history": list(self.history),
            "programs": [p.export() for p in self.bank],
            "events": self.events,
            "recalled": self.recalled,
        }

    @classmethod
    def restore(cls, model, state):
        a = cls(model, state["capacity"], state["window"], state["limit"])
        a.bank = [Program.restore(d) for d in state["programs"]]
        if len(a.bank) > a.capacity or len(state["history"]) > a.window:
            raise ValueError("memory overflow")
        a.history.extend(state["history"])
        a.events = state["events"]
        a.recalled = state["recalled"]
        return a

    def install(self, p):
        if self.bank and self.bank[0].width != p.width:
            raise ValueError("input schema change")
        if p in self.bank:
            self.bank.remove(p)
        self.bank.insert(0, p)
        del self.bank[self.capacity :]

    def observe(self, row, bit):
        """Returns prediction made before feedback. Trigger after recent surprise."""
        x, y = examples([row], [bit])
        p = float(self.bank[0].run(x)[0]) if self.bank else 0.5
        self.history.append([x[0].tolist(), int(y[0])])
        self.events += 1
        if self.events % 4 or len(self.history) < 12:
            return p
        a, b = map(np.asarray, zip(*self.history, strict=True))
        if self.bank:
            losses = [error(m, a[-12:], b[-12:]) for m in self.bank]
            best = int(np.argmin(losses))
            if losses[0] >= 4 and losses[best] + 3 <= losses[0] and losses[best] <= 1:
                self.install(self.bank[best])
                self.history = deque(list(self.history)[-12:], maxlen=self.window)
                self.recalled += 1
                return p
            if losses[0] >= 5 and len(a) > 20:
                self.history = deque(list(self.history)[-12:], maxlen=self.window)
                return p
            if losses[0] == 0:
                return p
        if len(a) >= 20:
            candidate = induce(a[:-6], b[:-6], self.model, self.limit)
            if not self.bank or error(candidate, a[-6:], b[-6:]) < error(
                self.bank[0], a[-6:], b[-6:]
            ):
                self.install(candidate)
        return p

    def act(self, x, cost=0.18):
        """Compare a unit error loss with the cost of requesting a check."""
        if not self.bank:
            raise ValueError("no learned program")
        p = self.bank[0].run(x)
        return {
            "answer": (p >= 0.5).astype(int).tolist(),
            "risk": np.minimum(p, 1 - p).tolist(),
            "check": (np.minimum(p, 1 - p) > cost).tolist(),
            "entropy": uncertainty(p).tolist(),
        }

    def discover(self, x, y, ask, audit, budget=12, seed=0):
        """Audit callback is invoked only after both programs are frozen."""
        old = induce(x, y, self.model, self.limit) if not self.bank else self.bank[0]
        new, trace = Explorer(self.model, self.limit).research(
            x, y, ask, budget=budget, seed=seed
        )
        new, _, trace["repair"] = repair(self.model, x, y, new, trace, self.limit)
        check, feedback = audit()
        tested = {tuple(r) for r in x} | {tuple(r) for r, _ in trace["purchases"]}
        if any(tuple(r) in tested for r in check) or len(set(map(tuple, check))) != len(
            check
        ):
            raise ValueError("audit must contain fresh examples")
        chosen, result = evolve(old, new, check, feedback)
        self.install(chosen)
        return {**trace, "audit": result, "expression": chosen.source()}
