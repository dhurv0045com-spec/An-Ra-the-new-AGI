"""Paired source scheduling experiment. Verified feedback is disjoint from screening."""

import json
import random
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
from consolidate import ElasticMemory
from neural_memory import encoder
from source_trust import SourceTrustMemory


def report(seed, case, t, source, y, calibrate, visit=0):
    rng = random.Random(f"{seed}/{calibrate}/{t}/{source}/{visit}")
    if case == "independent":
        return (y + rng.randrange(1, 4)) % 4 if rng.random() < 0.1 else y
    if case == "poor":
        if source == 0:
            return (y + 1) % 4
        if source == 1:
            return None
        return y
    copies = 3 if case == "trio" else 4
    # A copied false report is stable across retries on an affected question.
    if source < copies and t % 5 == 0 and not (calibrate and case == "stealth"):
        return (y + 1) % 4
    return y


def run(seed):
    torch.manual_seed(seed)
    cues = torch.randn(205, 16)
    order = random.Random(seed).sample(range(256), 205)
    model = SourceTrustMemory(ElasticMemory(encoder(), threshold=0.99999))
    rules = [[(code >> s) & 3 for s in (6, 4, 2, 0)] for code in range(256)]
    for i, code in enumerate(order):
        status, _, _ = model.bank.observe(cues[i], rules[code].__getitem__)
        assert status == "grow"
    views = cues[torch.arange(256) % 205]
    old = model.predict(views)
    assert model.known_codes() == set(order)
    for case in ("independent", "poor", "trio", "quartet", "stealth", "refreshed"):
        m = deepcopy(model)
        rounds = 64 if case == "refreshed" else 32
        for t in range(rounds):
            y = (t + seed) % 4
            phase = "stealth" if case == "refreshed" and t < 32 else case
            m.feedback(y, [report(seed, phase, t, s, y, True) for s in range(5)])
        scores, edges, reps = m.profile()
        assert torch.equal(old, m.predict(views))
        assert all(
            torch.equal(v, m.bank.state_dict()[k])
            for k, v in model.bank.state_dict().items()
        )
        for mode in ("fixed", "rank", "adaptive", "monitored"):
            yield evaluate(
                m, views, rules, seed, case, mode, scores, edges, reps, rounds
            )
            assert torch.equal(old, m.predict(views)) and m.nbytes() <= 14336


def evaluate(m, views, rules, seed, case, mode, scores, edges, reps, rounds):
    calls = Counter()

    def ask(i, src, state):
        key = (i, src, state)
        calls[key] += 1
        return report(
            seed, case, i * 4 + state, src, rules[i][state], False, calls[key]
        )

    trusted = 0
    if mode == "monitored":
        results, trusted = m.monitored_screen(views, ask, lambda i, s: rules[i][s])
    elif mode == "adaptive":
        results = m.adaptive_screen(views, ask)
    else:
        ids = (
            list(range(5))
            if mode == "fixed"
            else sorted(
                [i for i, s in enumerate(scores) if s >= 0.70],
                key=scores.__getitem__,
                reverse=True,
            )
        )
        results = m.robust_screen(
            views, lambda i, j, s: ask(i, ids[j], s), sources=len(ids)
        )
    cnt = Counter()
    known = m.known_codes()
    for i, r in enumerate(results):
        correct = "familiar" if i in known else "novel"
        cnt[
            "uncertain"
            if r.status == "uncertain"
            else "correct"
            if r.status == correct
            else "false_" + r.status
        ] += 1
    assert sum(r.queries for r in results) == sum(calls.values())
    return {
        "seed": seed,
        "case": case,
        "mode": mode,
        "extra_verified": trusted,
        "final_edges": m.profile()[1],
        "scores": scores,
        "edges": edges,
        "representatives": reps,
        "bytes": m.nbytes(),
        "queries": sum(calls.values()),
        "feedback_calls": 0 if mode == "fixed" else rounds * 5,
        "trusted_labels": 0 if mode == "fixed" else rounds,
        **cnt,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [r for seed in range(2301, 2305) for r in run(seed)]
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
