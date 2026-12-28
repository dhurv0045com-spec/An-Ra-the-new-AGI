"""Let the DIA-34 learner request binary observations from an external teacher."""

import argparse
import json
from pathlib import Path

from experiments.dia34 import acquire, committee, bits
from tools.discover_dia33 import discover


def session(examples, answer, budget=12, pool=None):
    examples = list(examples)
    original = discover(examples)
    mask = bits(x for x, _ in examples)
    labels = bits(x for x, y in examples if y)
    candidates = list(original["unseen_predictions"] if pool is None else pool)
    if any(
        type(x) is not int or x not in original["unseen_predictions"]
        for x in candidates
    ):
        raise ValueError("pool must contain only unseen eight-bit inputs")
    _, rules = committee(mask, labels)
    history = acquire("adaptive", rules, candidates, answer, budget)
    updated = discover(examples + [(h["x"], h["y"]) for h in history])
    return dict(
        initial=original["expression"],
        queries=history,
        final=updated["expression"],
        mistakes=updated["mistakes"],
        observations=updated["observations"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", type=Path)
    parser.add_argument("--budget", type=int, default=12)
    args = parser.parse_args()

    def ask(x):
        while True:
            reply = input(f"Output at {x} ({x:08b}) [0/1]? ").strip()
            if reply in ("0", "1"):
                return int(reply)

    print(
        json.dumps(
            session(json.loads(args.examples.read_text()), ask, args.budget), indent=2
        )
    )
