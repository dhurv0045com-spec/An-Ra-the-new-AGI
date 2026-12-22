"""Paired CPU experiment on unseen observations, sibling contexts and label conflicts."""

import json
import random
import sys
from pathlib import Path

import torch
from consolidate import ElasticMemory
from correction_transfer import TransferMemory
from neural_stream import setup


def run(seed, development=False):
    net, sense = setup(seed)
    gen = torch.Generator().manual_seed(seed * 409)

    def rand(n):
        return torch.randn(n, 8, generator=gen)

    def draw(x):
        return sense(x, rand(len(x)), rand(len(x)))

    centers = rand(48)
    codes = random.Random(seed).sample(range(256), 96)
    rules = (torch.tensor(codes)[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
    model = TransferMemory(ElasticMemory(net))
    anchors = draw(centers)
    for x, rule in zip(anchors, rules):
        model.bank.observe(x, lambda i, r=rule: int(r[i]))
    source = draw(centers.repeat(2, 1))
    gold = rules[:48].repeat(2, 1)
    audits = model.audit_hits(source, lambda i, s: int(gold[i, s]), 384)
    assert len(audits) == len(model.views)
    assert model.nbytes() <= 14336
    state = {k: v.clone() for k, v in model.state_dict().items()}
    sibling = centers + 0.18 * rand(48)
    for regime, cues in (
        ("fresh", centers),
        ("sibling", sibling),
        ("conflict", sibling),
    ):
        x = draw(cues.repeat(4, 1))
        truth = rules[:48].repeat(4, 1)
        if regime == "conflict":
            truth[::2] = rules[48::2].repeat(4, 1)
        base = model.predict(x)
        good = (base == truth).all(1)
        guard_cost = 0
        for policy in ("single", "pair", "guard", "limited", "random", "cascade"):
            if development and policy == "cascade":
                continue
            after = base.clone()
            q = 0
            if policy in ("single", "pair"):
                _, offers = model._proposals(x, 1 if policy == "single" else 2)
                for _, i, rule, _ in offers:
                    after[i] = rule
            elif policy == "random":
                # Same one-state evidence cost as guard, random eligible hits.
                # Compare against randomly selected hits with one nearest pin.
                _, offers = model._proposals(x, 1, minimum=-1)
                random.Random(seed).shuffle(offers)
                for _, i, rule, s in offers[:guard_cost]:
                    q += 1
                    if rule[s] == truth[i, s]:
                        after[i] = rule
                assert q == guard_cost
            else:
                after, trace = model.transfer(
                    x,
                    lambda i, s, labels=truth: int(labels[i, s]),
                    12 if policy == "limited" else len(x),
                    fallback=policy == "cascade",
                )
                q = len(trace)
                if policy == "guard":
                    guard_cost = q
            exact = (after == truth).all(1)
            lost = int((good & ~exact).sum())
            if policy in ("guard", "limited", "random", "cascade"):
                assert not lost
            yield {
                "seed": seed,
                "regime": regime,
                "policy": policy,
                "views": len(x),
                "base": int(good.sum()),
                "after": int(exact.sum()),
                "fixed": int((~good & exact).sum()),
                "lost": lost,
                "switched": int((after != base).any(1).sum()),
                "queries": q,
                "pins": len(audits),
                "source_queries": 4 * len(audits),
                "bytes": model.nbytes(),
            }
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())


if __name__ == "__main__":
    torch.set_num_threads(1)
    development = sys.argv[2:] == ["--development"]
    seeds = range(1801, 1809) if development else range(1901, 1909)
    rows = [r for seed in seeds for r in run(seed, development)]
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
