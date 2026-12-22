"""Fresh paired CPU trials. Selection sees sensor observations and bank scores only."""

import json
import random
import sys
from copy import deepcopy
from pathlib import Path

import torch
from consolidate import ElasticMemory
from neural_stream import setup
from self_correction import CorrectingMemory


def run(seed, regime, net, sense):
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed * 123)
    centers = torch.randn(48, 8, generator=g)
    if regime == "overlap":
        centers[1::2] = centers[::2] + 0.12 * centers[1::2]

    def draw(ids):
        return sense(
            centers[ids],
            torch.randn(len(ids), 8, generator=g),
            torch.randn(len(ids), 8, generator=g),
        )

    rules = (
        torch.tensor(rng.sample(range(256), 48))[:, None] >> torch.tensor([6, 4, 2, 0])
    ) & 3
    bank = ElasticMemory(net)
    for x, rule in zip(draw(torch.arange(48)), rules):
        bank.observe(x, lambda i, rule=rule: int(rule[i]))
    ids = torch.randperm(144, generator=g) % 48
    x = draw(ids)
    fresh = draw(ids)
    truth = rules[ids]
    model = CorrectingMemory(bank)
    old = model.predict(x)
    held = model.predict(fresh)
    hits = (old[:, 0] >= 0).nonzero().flatten().tolist()
    rng.shuffle(hits)
    for policy in ("random", "risk"):
        m = deepcopy(model)
        if policy == "risk":
            selected = m.audit_hits(x, lambda i, state: int(truth[i, state]), 128)
        else:
            selected = {
                i: m.check(x[i], lambda state, i=i: int(truth[i, state]))
                for i in hits[:32]
            }
        assert len(selected) == 32
        queries = repairs = 0
        for i, (result, action, q) in selected.items():
            assert torch.equal(result, truth[i]) and action in ("corrected", "verified")
            queries += q
            repairs += action == "corrected"
        after = m.predict(x)
        good = (old == truth).all(1)
        correct = (after == truth).all(1)
        assert torch.equal(held, m.predict(fresh)) and not (good & ~correct).any()
        assert int(correct.sum() - good.sum()) == repairs and queries == 128
        yield {
            "seed": seed,
            "regime": regime,
            "policy": policy,
            "views": len(x),
            "hits": len(hits),
            "before": int(good.sum()),
            "after": int(correct.sum()),
            "repairs": repairs,
            "queries": queries,
            "lost": int((good & ~correct).sum()),
            "fresh_correct": int((held == truth).all(1).sum()),
            "fresh_changed": int((held != m.predict(fresh)).any(1).sum()),
            "bytes": m.nbytes(),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (1601, 1607, 1609, 1613, 1619, 1621, 1627, 1637):
        net, sense = setup(seed)
        for regime in ("ordinary", "overlap"):
            rows.extend(run(seed, regime, net, sense))
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
