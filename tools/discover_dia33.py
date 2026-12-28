"""Infer a read-once Boolean expression from public input/label pairs."""

import argparse
import json
from pathlib import Path

from experiments import dia35, dia36
from experiments.dia33 import search, execute
from experiments.dia33b import reverse


REFITS = dia35.ARMS + dia36.ARMS[:3]


def explain(program):
    stack = []
    for token in program:
        if token.isdigit():
            stack.append("x" + token)
        else:
            right = stack.pop()
            stack.append(f"({stack.pop()} {token} {right})")
    return stack[0]


def discover(examples, *, refit="current"):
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
    extra_fields = {}
    if refit == "current":
        forward, _, n = search(mask, labels)
        (program, _, table), extra = reverse(mask, labels, forward)
        proposals = n + extra
    elif refit in dia36.ARMS[:3]:
        (program, used, table), proposals, _ = dia36.search(mask, labels, refit)
        extra_fields = dict(refit=refit, inputs=[i for i in range(8) if used >> i & 1])
    else:
        _, (program, _, table), counts, _, _ = dia35.search(mask, labels, refit)
        proposals = counts[-1]
    return dict(
        **extra_fields,
        expression=explain(program),
        postfix=program,
        observations=mask.bit_count(),
        mistakes=((table ^ labels) & mask).bit_count(),
        proposals=proposals,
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
    p.add_argument("--refit", choices=REFITS, default="current")
    args = p.parse_args()
    print(
        json.dumps(
            discover(json.loads(args.observations.read_text()), refit=args.refit),
            indent=2,
        )
    )
