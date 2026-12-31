"""Fresh plugin pack with identifiers, examples and goals distinct from the development set."""

import json
import random
import tempfile
from pathlib import Path

from make_tools import build
from tool_registry import BASE, Registry
from tool_search import Search

NEW = [(46, 45), (45, 32), (43, 95), (64, 46), (95, None), (35, 43)]


def ref(seq, s):
    for i in seq:
        if i == 6:
            s = s.upper()
        elif i == 7:
            s = s.lower()
        elif i == 8:
            s = s.strip()
        elif i == 9:
            s = s[::-1]
        else:
            old, new = NEW[i]
            s = s.replace(chr(old), "" if new is None else chr(new))
    return s


def main():
    rng = random.Random(7301)
    src = ("aB.C+z@T_u-2#", "  Wo#rld -_@.q+ ", "ÉTÉ++ .@-_#  ", " b--a@U_+#.")
    check = (
        "a",
        "FOO@o",
        "_+-#",
        "Δ.#.",
        "  ",
        " 09X #",
        "s+S@.-",
        "Z#z",
        " #A.B_",
        "x#",
        "",
        "D-E",
    )
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build(root, {f"k{rng.getrandbits(28):x}": pair for pair in NEW})
        reg = Registry(root)
        assert sum(k.startswith("wasm.") for k in reg.tools) == len(NEW)
        seen = set()
        while len(records) < 60:
            seq = rng.sample(range(6), rng.choice([1, 2, 3]))
            seq.insert(rng.randrange(len(seq) + 1), rng.choice([6, 7, 9]))
            if len(seq) < 5 and rng.random() < 0.6:
                seq.insert(rng.randrange(len(seq) + 1), 8)
            goal = tuple(ref(seq, s) for s in src)
            if goal in seen:
                continue
            seen.add(goal)
            truth = tuple(ref(seq, s) for s in check)
            rec = {"target": seq}
            for mode in ("neural", "distance", "hybrid"):
                engine = Search(reg, mode=mode)
                try:
                    path = engine.solve(src, goal)
                    outcome = "correct" if reg.apply(path, check) == truth else "wrong"
                except ValueError:
                    path = None
                    outcome = "abstain"
                rec[mode] = dict(outcome=outcome, path=path, probes=engine.probes)
            records.append(rec)
        summary = {}
        for mode in ("neural", "distance", "hybrid"):
            summary[mode] = {
                k: sum(r[mode]["outcome"] == k for r in records)
                for k in ("correct", "wrong", "abstain")
            }
            summary[mode]["probes"] = sum(r[mode]["probes"] for r in records)
    print(summary)
    (BASE / "discovery_transfer.json").write_text(
        json.dumps(dict(summary=summary, trials=records), indent=2)
    )


if __name__ == "__main__":
    main()
