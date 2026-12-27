"""Separate evidence-assisted transfer pilot. Never feed these responses to the byte model."""

import json
import random
import re
import sys
from pathlib import Path

from .agi_frontier_suite import make_alien_d_episode
from .xavier13_upgrade import fingerprint
from .xavier14 import Xavier14Agent
from .xavier14_train import evaluate, examples


def run(root, legacy):
    a = Xavier14Agent.load(root / "protected.pt", legacy, "cuda")
    old = fingerprint(a.legacy.network)
    initial = fingerprint(a.network)
    # Simulated instrument over the original task domain. Score unseen inputs separately.
    rng = random.Random(776)
    d = {}
    while len(d) < 11:
        p, y, _ = make_alien_d_episode(rng)
        d[int(re.search(r"q\((\d+)\)", p)[1])] = int(y)
    answers = []
    for noisy in (False, True):
        key = "noisy" if noisy else "clean"
        seen = []

        def measure(x, seen=seen, noisy=noisy):
            seen.append(x)
            return (d[x] + int(noisy and len(seen) == 2)) % 11

        experiment = a.learn_rule(key, 11, measure)
        unseen = set(d) - set(seen)
        answers.append(
            {
                "noise": noisy,
                "status": experiment["status"],
                "queries": len(seen),
                "unseen": len(unseen),
                "hits": sum(a.inquiry.predict(key, x) == d[x] for x in unseen),
            }
        )
    # New laws generated independently of the pilot stream.
    transfers = []
    for i, n in enumerate([11, 13, 17, 19] * 3):
        u, v, w = rng.randrange(1, n), rng.randrange(n), rng.randrange(n)
        gold = [(u * x * x + v * x + w) % n for x in range(n)]
        result = a.learn_rule(str(i), n, gold.__getitem__)
        unseen = set(range(n)) - {x for x, y in result["observations"]}
        transfers.append(
            [
                len(result["observations"]),
                len(unseen),
                sum(a.inquiry.predict(str(i), x) == gold[x] for x in unseen),
            ]
        )
    out = root / "agent14.pt"
    a.save(out)
    b = Xavier14Agent.load(out, device="cuda")
    assert a.inquiry.laws == b.inquiry.laws
    assert initial == fingerprint(b.network) and old == fingerprint(b.legacy.network)
    assert b.decide("x0=2; ops=mul7,sub5", ["9", "7"])["answer"] == "9"
    evidence = b.decide(
        "prior_A=.8; sensor_reliability=.9; query_fee_ratio=.5",
        ["ABSTAIN", "QUERY", "ANSWER:A", "ANSWER:B"],
    )
    assert evidence["source"] == "structured"
    checks = evaluate(b.network, examples("A", 56, 914001))
    assert (
        checks
        == json.loads((root / "pilot.json").read_text())["protected"][-1]["tests"]["A"]
    )
    report = {
        "alien": answers,
        "independent": [sum(x[j] for x in transfers) for j in range(3)],
        "rules": len(a.inquiry.laws),
        "stage_a_equal": True,
        "legacy_hash": old,
        "core_hash": initial,
        "evidence": evidence,
    }
    print(report, flush=True)
    (root / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
