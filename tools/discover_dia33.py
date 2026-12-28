"""Infer a read-once Boolean expression from public input/label pairs."""

import argparse
import json
from pathlib import Path

from experiments.dia33 import search, execute
from experiments.dia33b import reverse


def explain(program):
    stack = []
    for token in program:
        if token.isdigit():
            stack.append("x" + token)
        else:
            right = stack.pop()
            stack.append(f"({stack.pop()} {token} {right})")
    return stack[0]


def discover(examples):
    mask = labels = 0
    for x, y in examples:
        if (
            type(x) is not int
            or not 0 <= x <= 255
            or type(y) is not int
            or y not in (0, 1)
        ):
            raise ValueError("expected [integer 0..255, integer 0 or 1]")
        if mask >> x & 1:
            raise ValueError("duplicate input")
        mask |= 1 << x
        labels |= y << x
    if not mask:
        raise ValueError("no observations")
    forward, _, n = search(mask, labels)
    (program, _, table), extra = reverse(mask, labels, forward)
    return dict(
        expression=explain(program),
        postfix=program,
        observations=mask.bit_count(),
        mistakes=((table ^ labels) & mask).bit_count(),
        proposals=n + extra,
        unseen_predictions={
            x: execute(program, x) for x in range(256) if not mask >> x & 1
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "observations",
        type=Path,
        help="JSON list of [x,y] pairs. x0 is the least significant bit.",
    )
    args = p.parse_args()
    print(json.dumps(discover(json.loads(args.observations.read_text())), indent=2))
