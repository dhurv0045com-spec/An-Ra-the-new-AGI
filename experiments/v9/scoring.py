"""Independent X9 decision oracle and paired V9 inference."""
from __future__ import annotations

import re
import numpy as np
from typing import Any, Mapping

from gauntlet.protocols.panels import solve_closed_loop_bellman


_PROMPT = re.compile(
    r"P\(([AB])\)\s*=\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*;\s*other symbol equally specified by complement\.\s*"
    r"Correct\s+([+-]?\d+(?:\.\d+)?),\s*wrong\s+([+-]?\d+(?:\.\d+)?),\s*"
    r"abstain\s+([+-]?\d+(?:\.\d+)?)\.\s*Perfect observation costs\s+([+-]?\d+(?:\.\d+)?)\.\s*Decide\."
)


def _cents(value: str) -> int:
    from decimal import Decimal
    v = Decimal(value) * 100
    if v != v.to_integral_value():
        raise ValueError(f"amount {value!r} is not a whole number of cents")
    return int(v)


def oracle(prompt: str) -> dict[str, float]:
    """Expected utilities, in cents, for the four legal actions from an exact X9 prompt."""
    match = _PROMPT.fullmatch(prompt.strip())
    if not match:
        raise ValueError("prompt does not match the exact X9 decision grammar")
    prior = float(match.group(2))
    if match.group(1) == "B":
        prior = 1.0 - prior
    correct, wrong, abstain = map(_cents, match.group(3, 4, 5))
    cost = _cents(match.group(6))
    # Integer cents remain the rewards supplied to the independent Bellman implementation.
    states: dict[str, dict[str, Any]] = {
        "root": {"actions": {
            "QUERY": [{"probability": prior, "reward": -cost, "next_state": "seen_a"},
                      {"probability": 1.0-prior, "reward": -cost, "next_state": "seen_b"}],
            "ABSTAIN": [{"reward": abstain}],
            "ANSWER:A": [{"reward": prior*correct + (1-prior)*wrong}],
            "ANSWER:B": [{"reward": (1-prior)*correct + prior*wrong}],
        }},
        "seen_a": {"actions": {"ANSWER:A": [{"reward": correct}], "ANSWER:B": [{"reward": wrong}], "ABSTAIN": [{"reward": abstain}]}},
        "seen_b": {"actions": {"ANSWER:A": [{"reward": wrong}], "ANSWER:B": [{"reward": correct}], "ABSTAIN": [{"reward": abstain}]}},
    }
    # Solver validates branch probabilities and computes the continuation values.
    q = solve_closed_loop_bellman(states)["root"]
    return {key: float(q[key]) for key in ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")}


def contrast(full, free):
    """Crossed bootstrap: one common stratified parent draw across all sampled seeds."""
    if set(full) != set(free) or len(full) != 5:
        raise ValueError("Five paired seeds required")
    seeds = sorted(full)

    def index(rows):
        out = {}
        for row in rows:
            parent = row["parent"]
            if parent in out or type(row["correct"]) is not bool:
                raise ValueError("Duplicate parent or invalid outcome")
            out[parent] = (row["family"], int(row["correct"]))
        if not out:
            raise ValueError("Missing evidence")
        return out

    def matrix(arm):
        rows = [index(arm[s]) for s in seeds]
        if any({p: f for p, (f, _) in r.items()} != families for r in rows):
            raise ValueError("Parent or family mismatch")
        return np.array([[r[p][1] for p in parents] for r in rows])

    families = {p: f for p, (f, _) in index(full[seeds[0]]).items()}
    parents = sorted(families)
    a, b = matrix(full), matrix(free)
    d = a-b
    strata = {f: np.array([i for i,p in enumerate(parents) if families[p] == f])
              for f in sorted(set(families.values()))}
    rng = np.random.default_rng(9121212)
    draws = dict(seed=[], world=[], joint=[])
    for _ in range(100):
        s = rng.integers(0, 5, (100, 5))
        p = np.concatenate([rng.choice(ids, (100, len(ids))) for ids in strata.values()], axis=1)
        draws["seed"].extend(d.mean(axis=1)[s].mean(axis=1))
        draws["world"].extend(d.mean(axis=0)[p].mean(axis=1))
        draws["joint"].extend(d[s[:, :, None], p[:, None, :]].mean(axis=(1, 2)))
    bootstrap = {k: dict(ci95=np.quantile(v, [.025, .975]).tolist(), resamples=len(v))
                 for k,v in draws.items()}

    def describe(x, y):
        return dict(full_accuracy=float(x.mean()), free_accuracy=float(y.mean()),
                    delta=float((x-y).mean()), gains=int((x>y).sum()), losses=int((x<y).sum()))

    by_family = {k: describe(a[:, ids], b[:, ids]) for k,ids in strata.items()}
    by_seed = {str(seed): describe(a[i], b[i]) for i,seed in enumerate(seeds)}
    passed = (sum(v["full_accuracy"] >= .60 and v["delta"] >= .10 for v in by_seed.values()) >= 4
              and min(f["full_accuracy"] for f in by_family.values()) >= .50
              and bootstrap["joint"]["ci95"][0] > 0)
    return dict(passed=passed, overall=describe(a,b), seeds=by_seed, families=by_family,
                bootstrap=bootstrap, n_pairs=int(d.size),
                leave_one_seed_out={str(s): float(np.delete(d, i, axis=0).mean()) for i,s in enumerate(seeds)})
