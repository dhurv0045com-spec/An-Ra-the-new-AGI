"""Fresh CPU checks for a saved Xavier pilot, including a cheap sensor baseline."""

import json
import sys
from pathlib import Path

import torch

from .xavier import Xavier
from .xavier_pilot import sample


@torch.no_grad()
def run(model):
    torch.set_num_threads(4)
    # Give a four-centroid baseline the same number of fresh examples as the pilot.
    train, y = sample(128 * 24, torch.Generator().manual_seed(3400))
    centers = torch.stack(
        [train.reshape(-1, 4)[y.flatten() == i].mean(0) for i in range(4)]
    )
    for seed in (3401, 3402, 3403):
        g = torch.Generator().manual_seed(seed)
        base, target = sample(128, g)
        anchors, truth = sample(8, torch.Generator().manual_seed(seed + 500))
        for regime, x in (
            ("ordinary", base),
            ("remapped", base.reshape(-1, 4, 4).roll(1, 2).flatten(1)),
        ):
            centroid = torch.cdist(x.reshape(-1, 4), centers).argmin(1).reshape(-1, 4)
            support = (
                anchors
                if regime == "ordinary"
                else anchors.reshape(-1, 4, 4).roll(1, 2).flatten(1)
            )
            order = model.calibrate_channels(support, truth)
            aligned = model.decide(model.align(x, order))
            passive = model.decide(x)

            def ask(i, s, labels=target):
                return int(labels[i, s])

            adaptive = model.decide(x, ask, budget=8)
            prior = torch.full_like(target, -1)
            ids = torch.randperm(target.numel(), generator=g)[:8]
            prior.view(-1)[ids] = target.view(-1)[ids]
            random = model.decide(x, prior=prior)
            assert int((adaptive.evidence >= 0).sum()) == 8
            yield {
                "seed": seed,
                "regime": regime,
                "order": order,
                "rows": len(x),
                "exact": {
                    name: int((a == target).all(1).sum())
                    for name, a in (
                        ("centroid", centroid),
                        ("passive", passive.answer),
                        ("aligned", aligned.answer),
                        ("random8", random.answer),
                        ("adaptive8", adaptive.answer),
                    )
                },
            }


if __name__ == "__main__":
    rows = list(run(Xavier.load(sys.argv[1])))
    Path(sys.argv[2]).write_text(json.dumps(rows, indent=2) + "\n")
    for regime in ("ordinary", "remapped"):
        print(
            regime,
            {
                k: sum(r["exact"][k] for r in rows if r["regime"] == regime)
                for k in rows[0]["exact"]
            },
        )
