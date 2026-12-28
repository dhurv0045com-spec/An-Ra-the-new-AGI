"""DIA-37 interview from 24 initial examples or a saved 32-example prefix."""

import argparse
import json
from pathlib import Path
import random

from experiments import dia34
from tools.discover_dia33 import explain
from tools.query_dia34b import save
from tools.query_dia37 import interview as complete


def interview(examples, answer, *, pool=None, seed=37, checkpoint=None):
    examples = [list(pair) for pair in examples]
    if len(examples) not in (24, 32) or any(
        type(x) is not int or not 0 <= x < 256 or type(y) is not int or y not in (0, 1)
        for x, y in examples
    ):
        raise ValueError("expected 24 initial examples or 32 including eight answers")
    seen = {x for x, _ in examples}
    if len(seen) != len(examples):
        raise ValueError("duplicate example")
    if pool is None:
        available = [x for x in range(256) if x not in seen]
        pool = random.Random(seed).sample(available, 160 - len(examples))
    pool = list(pool)
    needed = 36 - len(examples)
    if (
        len(pool) < needed
        or len(set(pool)) != len(pool)
        or any(type(x) is not int or x in seen or not 0 <= x < 256 for x in pool)
    ):
        raise ValueError("expected distinct unseen inputs")
    identity = dict(version="DIA37-1", examples=examples, pool=pool)
    old = []
    if checkpoint is not None and checkpoint.exists():
        data = json.loads(checkpoint.read_bytes())
        if data.get("identity") != identity:
            raise ValueError("different interview")
        old = data["answers"]
        if not isinstance(old, list) or len(old) > needed:
            raise ValueError("invalid transcript")
    replies = []

    def ask(x):
        i = len(replies)
        if i < len(old):
            if old[i]["x"] != x:
                raise ValueError("question drift")
            y = old[i]["y"]
        else:
            y = answer(x)
        if type(y) is not int or y not in (0, 1):
            raise ValueError("answer must be a binary integer")
        replies.append(dict(x=x, y=y))
        if checkpoint is not None and i >= len(old):
            save(checkpoint, dict(identity=identity, answers=replies))
        return y

    prefix = examples + [[x, ask(x)] for x in pool[: needed - 4]]
    mask = dia34.bits(x for x, _ in prefix)
    labels = dia34.bits(x for x, y in prefix if y)
    purchased = dia34.bits(x for x, _ in prefix[24:])
    _, result, _ = complete(mask, labels, purchased, pool[needed - 4 :], ask)
    (expr, used, table), n, _ = result
    return dict(
        expression=explain(expr),
        postfix=expr,
        inputs=[i for i in range(8) if used >> i & 1],
        observations=36,
        mistakes=sum((table >> x & 1) != y for x, y in examples)
        + sum((table >> q["x"] & 1) != q["y"] for q in replies),
        questions=replies,
        proposals=n,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument(
        "--pool", type=Path, help="Ordered JSON list of permitted question inputs"
    )
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    def ask_user(x):
        while True:
            reply = input(f"Output at {x} ({x:08b}) [0/1]? ").strip()
            if reply in ("0", "1"):
                return int(reply)

    result = interview(
        json.loads(args.examples.read_bytes()),
        ask_user,
        pool=json.loads(args.pool.read_bytes()) if args.pool else None,
        seed=args.seed,
        checkpoint=args.checkpoint,
    )
    print(json.dumps(result, indent=2))
