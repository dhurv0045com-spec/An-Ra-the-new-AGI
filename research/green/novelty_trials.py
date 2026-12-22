"""Exhaustive novelty checks under maximally misleading familiar sensor cues."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from consolidate import ElasticMemory
from neural_memory import encoder
from novelty_memory import NoveltyMemory, _tree, _walk


def run(seed):
    torch.manual_seed(seed)
    model = NoveltyMemory(ElasticMemory(encoder(), threshold=0.99999))
    cues = torch.randn(205, 16)
    order = random.Random(seed).sample(range(256), 205)
    rules = [[(code >> shift) & 3 for shift in (6, 4, 2, 0)] for code in range(256)]
    for j, code in enumerate(order):
        action, _, _ = model.bank.observe(cues[j], rules[code].__getitem__)
        assert action == "grow"
        size = j + 1
        if size not in (8, 48, 128, 205):
            continue
        known = model.known_codes()
        assert known == set(order[:size])
        before = {k: v.clone() for k, v in model.state_dict().items()}
        # Every code, familiar and unseen, arrives on an existing sensor cue.
        views = cues[torch.arange(256) % size]
        assert (model.predict(views) >= 0).all()
        for budget in (3, 4):
            for mode in ("fixed", "adaptive", "resume"):
                if mode == "resume" and budget != 3:
                    continue
                if mode == "fixed":
                    tree = _tree(known, budget, fixed=True)
                    outcomes = [_walk(tree, row.__getitem__) for row in rules]
                elif mode == "resume":
                    trees = [_tree(known, budget, prior=((0, y),)) for y in range(4)]
                    outcomes = [_walk(trees[row[0]], row.__getitem__) for row in rules]
                else:
                    outcomes = model.screen(views, lambda i, s: rules[i][s], budget)
                counts = Counter()
                for i, v in enumerate(outcomes):
                    target = "familiar" if i in known else "novel"
                    assert v.status in (target, "uncertain")
                    assert len(v.evidence) <= budget
                    if budget == 4 or mode == "resume":
                        assert v.status == target
                    counts[target + "_queries"] += len(v.evidence)
                    counts[v.status] += 1
                    counts["q" + str(len(v.evidence))] += 1
                yield {
                    "seed": seed,
                    "size": size,
                    "budget": budget,
                    "mode": mode,
                    "bytes": model.nbytes(),
                    **counts,
                }
        assert model.nbytes() <= 14336
        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [row for seed in range(2101, 2109) for row in run(seed)]
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
