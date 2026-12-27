"""Post hoc judge only. Could the learner have observed the late switch?"""

import argparse
import json
from pathlib import Path

from experiments.dia03.active_study import require, world
from experiments.dia14_15_study import BLOCKS
from tools.verify_dia14_15 import validate


def contrast(record):
    seed, name = record["seed"], record["block"]
    require(name in ("switch", "switch_repeat", "to_rare"), "late switch only")
    validate(record, name, seed)
    case = world("rare" if name == "to_rare" else "recurring", seed)
    old, new = case.orders[-1], case.inactive
    if name == "to_rare":
        old, new = new, old

    def answer(word, order):
        return "".join(word[i] for i in order)

    word, reply = record["transcript"][-1]
    previous = answer(word, old)
    current = answer(word, new)
    # The initial two replies are identical by construction. Re-score the
    # actual third guesses with and without the switch, never buying new ones.
    same = all(reply[g] == str(int(g == previous)) for g in reply)
    category = (
        ("same_output" if previous == current else "both_miss")
        if same
        else "different_reply"
    )
    changed = sum(answer(x, old) != answer(x, new) for x in record["queries"])
    return category, changed


def study(root):
    out = {}
    for name in ("switch", "switch_repeat", "to_rare"):
        groups = {}
        for s in range(BLOCKS[name], BLOCKS[name] + 64):
            record = json.loads((root / f"history-{s}.json").read_bytes())
            category, changed = contrast(record)
            g = groups.setdefault(
                category,
                {
                    "histories": 0,
                    "changed_answers": 0,
                    "correct": {"all": 0, "filter": 0, "last": 0},
                },
            )
            g["histories"] += 1
            g["changed_answers"] += changed
            for arm in g["correct"]:
                g["correct"][arm] += record["arms"][arm]["correct"]
        out[name] = groups
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(study(parser.parse_args().folder), indent=2))
