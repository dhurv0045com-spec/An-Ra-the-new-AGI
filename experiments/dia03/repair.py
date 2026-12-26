"""Follow-up. Replay original answers, switch description language, falsify shortcuts."""

import json
from itertools import product

from .extrapolate import holdout, labels
from .loom import Loom
from .reuse import execute, solve
from .workshop import teach_binary


def witness(rule, i):
    if rule is None:
        return "NO_PROGRAM"
    for k in range(11):
        for word in map("".join, product("uv", repeat=k)):
            if execute(rule, word) != int(labels(i, word)):
                return word
    return None


def replay(seed, active):
    m = Loom()

    def train(i):
        def teacher(word):
            records[word] = int(labels(i, word))
            return records[word]

        records = {}
        outcome = teach_binary(m, "uv", teacher, 64, seed + 100 * i, ask=active)
        return records, outcome

    for i in range(3):
        train(i)
    prior = Loom.restore(m.dump())
    samples, old = train(3)
    assert not set(samples).intersection(holdout(3, seed))
    rows = {}
    for budget in (8, 16, 32, 64):
        part = dict(list(samples.items())[:budget])
        rows[budget] = {}
        for name, bank, broad in [
            ("reuse", prior.bank, False),
            ("reuse_first", prior.bank, False),
            ("scratch_first", [], True),
            ("cold", [], False),
            ("scratch", [], True),
            ("irrelevant", prior.bank[1:], False),
        ]:
            program, work = solve(
                part, "uv", bank, broad, first_fit=name.endswith("_first")
            )
            rows[budget][name] = {
                "rule": program,
                "work": work,
                "witness": witness(program, 3),
            }
    restored = json.loads(json.dumps(rows[64]["reuse"]["rule"]))
    return {
        "seed": seed,
        "active": active,
        "original": witness(old["program"], 3),
        "original_rule": old["program"],
        "support": list(samples.items()),
        "rows": rows,
        "cold_witness": witness(restored, 3),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    rows = [replay(s, a) for s in range(71, 81) for a in (False, True)]
    for k in rows[0]["rows"]:
        for name in rows[0]["rows"][k]:
            cells = [r["rows"][k][name] for r in rows]
            print(
                k,
                name,
                sum(c["witness"] is None for c in cells),
                sum(c["work"] for c in cells) / len(cells),
            )
    Path(sys.argv[1]).write_text(json.dumps(rows))
