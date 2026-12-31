"""Run one frozen DIA-70 model on public examples. No task identifiers required."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from experiments.nova.engine import examples, binary, induce
from tools.train_prism import restore
from tools.prism_boundary import choose
from tools.study_nova import draw


@torch.no_grad()
def predict(model, request, auto=False):
    x, y = examples(request["examples"], request["labels"])
    q = binary(request["queries"], 2)
    if x.shape[1] != q.shape[1] or len(x) > 128 or x.shape[1] > 16:
        raise ValueError("Use matching widths up to 16 and at most 128 observations.")
    start = choose(x, y)[0] if auto else 0
    x, y = x[start:], y[start:]
    a, b, c = [torch.as_tensor(v, dtype=torch.float32)[None] for v in (x, y, q)]
    z = model(a, b)
    p = model.predict(a, b, c, z)[0]
    program = induce(x, y, model)
    return dict(
        ignored_prefix=start,
        used=len(y),
        ranked_columns=z[0].argsort(descending=True).tolist(),
        probability_one=p.tolist(),
        direct=(p >= 0.5).int().tolist(),
        program=program.source(),
        program_answers=(program.run(q) >= 0.5).astype(int).tolist(),
    )


def demo():
    rng = np.random.default_rng(707)
    used = set()
    x = draw(rng, 16, 48, used)
    q = draw(rng, 16, 16, used)

    def teacher(rows):
        return (rows[:, [1, 6, 9, 13]].sum(1) % 2).tolist()

    return dict(examples=x.tolist(), labels=teacher(x), queries=q.tolist()), teacher(q)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument(
        "--input",
        type=Path,
        help="JSON with examples, labels and queries. Omit to run a clean demo.",
    )
    p.add_argument(
        "--auto",
        action="store_true",
        help="Infer one boundary for a time-ordered 96 by 16 history.",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.input:
        request = json.loads(args.input.read_text(encoding="utf-8-sig"))
        gold = None
    else:
        request, gold = demo()
    result = predict(restore(args.fit), request, args.auto)
    if gold is not None:
        result["demo_correct_of_16"] = {
            k: sum(i == j for i, j in zip(result[k], gold, strict=True))
            for k in ("direct", "program_answers")
        }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
