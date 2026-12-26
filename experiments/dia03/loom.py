"""Loom. Public interface: a symbol alphabet, questions, and observed string answers.
No task imports. Finite state, deterministic, resettable membership experiments.
"""

import hashlib
import json
from collections import Counter


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def run(program, word, state=0):
    """Execute an induced procedure without its examples or a teacher."""
    for ch in word:
        state = program["next"][state][program["alphabet"].index(ch)]
    return program["out"][state]


def lesson(alphabet, hints=(), seed=0):
    if len(set(alphabet)) != len(alphabet) or not 2 <= len(alphabet) <= 8:
        raise ValueError("Use 2 to 8 distinct characters")
    return {
        "alphabet": alphabet,
        "basis": [""],
        "tests": [""] + list(hints),
        "seen": {},
        "seed": seed,
        "cursor": 0,
        "candidate": None,
        "queries": 0,
        "cost": 0,
        "refinements": 0,
        "checks": 0,
        "waiting": None,
    }


class Missing(Exception):
    pass


def construct(job):
    """Close an observation table. Rebuild from the persistent journal after restart."""

    def ask(w):
        if w not in job["seen"]:
            raise Missing(w)
        return job["seen"][w]

    alphabet = job["alphabet"]
    basis, tests = job["basis"], job["tests"]

    def row(p):
        return tuple(ask(p + t) for t in tests)

    keys = {row(p): i for i, p in enumerate(basis)}
    trans = []
    for p in basis:
        edges = []
        for char in alphabet:
            nxt = p + char
            signature = row(nxt)
            if signature not in keys:
                keys[signature] = len(basis)
                basis.append(nxt)
            edges.append(keys[signature])
        trans.append(edges)
    return {"alphabet": alphabet, "out": [ask(p) for p in basis], "next": trans}


def refine(job, program, bad):
    # Adjacent representatives disagree on some residual experiment.
    state = 0
    for i, ch in enumerate(bad):
        rep = job["basis"][state]
        state = program["next"][state][job["alphabet"].index(ch)]
        tail = bad[i + 1 :]
        a = rep + ch + tail
        b = job["basis"][state] + tail
        for q in (a, b):
            if q not in job["seen"]:
                raise Missing(q)
        if job["seen"][a] != job["seen"][b]:
            if tail in job["tests"]:
                raise RuntimeError("inconsistent evidence")
            job["tests"].append(tail)
            job["refinements"] += 1
            return
    raise RuntimeError("invalid counterexample")


def request(job):
    """Returns only an input for the teacher. No hidden-equivalence oracle."""
    if job["waiting"] is not None:
        return job["waiting"]
    import random

    try:
        while True:
            proposal = construct(job)
            bad = next(
                (w for w, y in job["seen"].items() if run(proposal, w) != y), None
            )
            if bad is not None:
                refine(job, proposal, bad)
                continue
            job["candidate"] = proposal
            # Same public exploration stream for all arms. No free counterexamples.
            for _ in range(1000):
                rng = random.Random(f"{job['seed']}/{job['cursor']}")
                job["cursor"] += 1
                probe = "".join(rng.choices(job["alphabet"], k=rng.randint(2, 12)))
                if probe not in job["seen"]:
                    job["checks"] += 1
                    raise Missing(probe)
            raise RuntimeError("probe pool exhausted")
    except Missing as q:
        job["waiting"] = q.args[0]
        return job["waiting"]


def teach(job, answer):
    w = job["waiting"]
    if w is None or not isinstance(answer, str) or len(answer) > 128:
        raise ValueError("one short string per pending question")
    job["seen"][w] = answer
    job["queries"] += 1
    job["cost"] += len(w)
    job["waiting"] = None


class Loom:
    """Compiled procedures live separately from a policy over informative probes."""

    def __init__(self):
        self.bank = []
        self.policy = Counter()
        self.journal = []
        self.live = None

    def start(self, alphabet, seed=0, policy="transfer"):
        if self.live is not None:
            raise ValueError("unfinished lesson")
        hints = []
        if policy == "fixed":
            hints = list(alphabet)
        elif policy in ("transfer", "scrambled"):
            for indexes, _ in self.policy.most_common():
                ix = [int(i) for i in indexes]
                if not ix or max(ix) >= len(alphabet):
                    continue
                delta = int(policy == "scrambled")
                s = "".join(alphabet[(i + delta) % len(alphabet)] for i in ix)
                if s not in hints:
                    hints.append(s)
                if len(hints) == 2:
                    break
        elif policy != "reset":
            raise ValueError(policy)
        self.live = lesson(alphabet, hints, seed)

    def commit(self):
        job = self.live
        p = job["candidate"]
        if not p or any(run(p, x) != v for x, v in job["seen"].items()):
            raise ValueError("insufficient or conflicting evidence")
        # Credit only questions which split states otherwise indistinguishable
        # by their immediate response. No withheld outcome is used.
        for suffix in job["tests"][1:]:
            gains = sum(
                p["out"][i] == p["out"][j] and run(p, suffix, i) != run(p, suffix, j)
                for i in range(len(p["out"]))
                for j in range(i)
            )
            if gains:
                idx = "".join(str(p["alphabet"].index(c)) for c in suffix)
                self.policy[idx] += gains / (1 + len(suffix))
        self.bank.append(p)
        self.journal.append(
            {
                "queries": job["queries"],
                "symbols": job["cost"],
                "evidence": digest(job["seen"]),
                "program": digest(p),
                "states": len(p["out"]),
                "refinements": job["refinements"],
            }
        )
        self.live = None

    def dump(self):
        return json.dumps(
            {
                "schema": 1,
                "bank": self.bank,
                "policy": list(self.policy.items()),
                "journal": self.journal,
                "live": self.live,
            },
            ensure_ascii=False,
        )

    @classmethod
    def restore(cls, text):
        d = json.loads(text)
        if d["schema"] != 1:
            raise ValueError("schema")
        obj = cls()
        obj.bank, obj.policy, obj.journal, obj.live = (
            d["bank"],
            Counter(dict(d["policy"])),
            d["journal"],
            d["live"],
        )
        return obj
