"""Composable, serializable programs. No eval, arbitrary Python or hidden operator labels."""

from dataclasses import dataclass

import numpy as np

from .engine import Program, evolve, examples, induce


@dataclass(frozen=True)
class Plan:
    library: tuple
    head: Program

    def run(self, x):
        if self.library:
            x = np.stack([p.run(x) >= 0.5 for p in self.library], axis=1)
        return self.head.run(x)

    def state(self):
        return {
            "library": [p.export() for p in self.library],
            "head": self.head.export(),
        }

    @classmethod
    def restore(cls, data):
        return cls(
            tuple(Program.restore(p) for p in data["library"]),
            Program.restore(data["head"]),
        )

    def render(self):
        lines = []
        for i, p in enumerate(self.library):
            lines.append(f"skill[{i}] = {p.source()}")
        body = self.head.source()
        if self.library:
            body = body.replace("x[", "skill[")
        return "\n".join([*lines, "answer = " + body])


def compose(model, library, x, y, audit_x, audit_y, limit=6):
    """Select inputs and a fresh truth table over earlier functions, or stay with raw inputs."""
    x, y = examples(x, y)
    audit_x, audit_y = examples(audit_x, audit_y)
    if set(map(tuple, x)) & set(map(tuple, audit_x)):
        raise ValueError("reused validation input")
    direct = Plan((), induce(x, y, model, limit))
    if not library:
        return direct, {"accept": False}
    expanded = np.stack([p.run(x) >= 0.5 for p in library], axis=1)
    p = induce(expanded, y, model, limit)
    keep = tuple(library[j] for j in p.wires)
    if not keep:
        return direct, {"accept": False}
    head = Program(len(keep), tuple(range(len(keep))), p.values, p.counts)
    composed = Plan(keep, head)
    return evolve(direct, composed, audit_x, audit_y, min_advantage=1)
