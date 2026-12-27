"""Independent challenge with deep programs and shuffled, renamed graph edges."""

import itertools
import json
import random
import sys
from pathlib import Path

from .xavier14_neural import Neural14


def run(root):
    m = Neural14.load(root / "neural.pt", "cuda")
    rng = random.Random(8812)
    rows = {}
    for depth in (3, 8, 12):
        exact = graph = 0
        for _ in range(64):
            start = rng.randrange(64)
            y = start
            ops = []
            for _ in range(depth):
                k = rng.randint(1, 16)
                options = [("mod", k, y % k), ("sub", k, y - k), ("add", k, y + k)]
                j = rng.randint(1, 4)
                options.append(("mul", j, y * j))
                name, k, y = rng.choice([op for op in options if 0 <= op[2] < 128])
                ops.append(name + str(k))
            logits, _n = m.infer({"ops": ",".join(ops), "x0": start}, 0, 32)
            exact += int(int(logits.argmax()) == y)
            nodes = rng.sample(range(1000), depth + 3)
            edges = [f"node{i}->node{j}" for i, j in itertools.pairwise(nodes)]
            rng.shuffle(edges)
            pred, _ = m.infer(
                {"start": f"node{nodes[0]}", "edges": "|".join(edges), "hops": depth},
                0,
                32,
            )
            graph += int(max(pred, key=pred.get) == f"node{nodes[depth]}")
        rows[str(depth)] = {"n": 64, "program": exact, "graph": graph}
    print(rows, flush=True)
    (root / "challenge.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
