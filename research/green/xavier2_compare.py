"""Paired follow-up on previously unused draws after loading both snapshots."""

import json
import sys
from pathlib import Path

import torch

from .xavier import Xavier
from .xavier2 import Xavier2
from .xavier_pilot import sample


@torch.no_grad()
def compare(first, second, device):
    torch.set_num_threads(4)
    old = Xavier.load(first)
    new = Xavier2.load(second).accelerate(device)
    old.core.to(device)
    assert all(
        torch.equal(a, b)
        for a, b in zip(old.core.parameters(), new.core.parameters(), strict=True)
    )
    for seed in range(4801, 4809):
        x, y = sample(256, torch.Generator().manual_seed(seed))
        base = old.decide(x)
        decision = new.decide(x)
        control = Xavier.forward(new, x)

        def exact(a, labels=y):
            return (a == labels).all(1)

        a, b = exact(base.answer), exact(decision.answer)
        guarded, questions = new.guard_revision(
            base.answer, decision.answer, lambda i, s, truth=y: int(truth[i, s]), len(x)
        )
        assert not (a & ~exact(guarded)).any()
        yield {
            "guarded": int(exact(guarded).sum()),
            "guard_queries": questions,
            "seed": seed,
            "v1": int(a.sum()),
            "v2": int(b.sum()),
            "without_prototypes": int(exact(control.answer).sum()),
            "fixed": int((~a & b).sum()),
            "lost": int((a & ~b).sum()),
        }


if __name__ == "__main__":
    rows = list(
        compare(sys.argv[1], sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else "cpu")
    )
    print({k: sum(r[k] for r in rows) for k in rows[0]})
    Path(sys.argv[3]).write_text(json.dumps(rows, indent=2) + "\n")
