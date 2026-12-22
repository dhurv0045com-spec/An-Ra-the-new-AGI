"""Matched CPU comparisons on all 256 rules with reproducible source responses."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from consolidate import ElasticMemory
from neural_memory import encoder
from robust_novelty import RobustNoveltyMemory


def run(seed):
    torch.manual_seed(seed)
    cues = torch.randn(205, 16)
    order = random.Random(seed).sample(range(256), 205)
    model = RobustNoveltyMemory(ElasticMemory(encoder(), threshold=0.99999))
    rules = [[(c >> s) & 3 for s in (6, 4, 2, 0)] for c in range(256)]
    for j, c in enumerate(order):
        assert model.bank.observe(cues[j], rules[c].__getitem__)[0] == "grow"
        size = j + 1
        if size not in (48, 205):
            continue
        known = model.known_codes()
        assert known == set(order[:size])
        before = {k: v.clone() for k, v in model.state_dict().items()}
        views = cues[torch.arange(256) % size]
        old = model.predict(views)
        # Closest opposite membership, with some rules differing at just one state.
        opposite = [
            min(
                (d for d in range(256) if (d in known) != (i in known)),
                key=lambda d, i=i: sum(a != b for a, b in zip(rules[i], rules[d])),
            )
            for i in range(256)
        ]
        for case in ("clean", "noise", "liar", "mixed", "split", "collusion"):
            for mode in ("single", "vote", "robust", "strict"):
                yield trial(model, views, known, rules, opposite, seed, case, mode)
                assert torch.equal(model.predict(views), old)
                assert all(
                    torch.equal(before[k], v) for k, v in model.state_dict().items()
                )
                assert model.nbytes() <= 14336


def trial(model, views, known, rules, opposite, seed, case, mode):
    calls = Counter()

    def ask(i, src, s):
        key = (i, src, s)
        visit = calls[key]
        calls[key] += 1
        y = rules[i][s]
        alt = rules[opposite[i]][s]
        if case == "split":
            if src == 4:
                return None
            return alt if src < 2 else y
        if (case in ("liar", "mixed") and src == 0) or (
            case == "collusion" and src < 4
        ):
            return alt
        if case in ("noise", "mixed"):
            rng = random.Random(f"{seed}/{i}/{src}/{s}/{visit}")
            if rng.random() < 0.10:
                return (y + rng.randrange(1, 4)) % 4
        return y

    if mode in ("robust", "strict"):
        budget = 128 if mode == "strict" else 64
        results = model.robust_screen(
            views, ask, faults=4 if mode == "strict" else 1, budget=budget
        )
        assert sum(r.queries for r in results) == sum(calls.values())
        assert max(r.queries for r in results) <= budget
    else:

        def probe(i, s):
            if mode == "single":
                return ask(i, 0, s)
            answers = Counter(ask(i, src, s) for src in range(5))
            answers.pop(None, None)
            return answers.most_common(1)[0][0]

        results = model.screen(views, probe)
    cnt = Counter()
    for i, r in enumerate(results):
        expected = "familiar" if i in known else "novel"
        if r.status == "uncertain":
            cnt["uncertain"] += 1
        elif r.status == expected:
            cnt["correct"] += 1
        else:
            cnt["false_" + r.status] += 1
    return {
        "seed": seed,
        "size": len(known),
        "case": case,
        "mode": mode,
        "bytes": model.nbytes(),
        "queries": sum(calls.values()),
        **cnt,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [row for seed in (2201, 2202, 2203, 2204) for row in run(seed)]
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
